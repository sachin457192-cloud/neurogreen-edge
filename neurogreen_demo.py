"""
NeuroGreen Edge - software prototype (simulation of the event-driven, energy-aware pipeline)
Team NeuroGrid Innovations | 2026CSAE102 Technology and Sustainability

PURE PYTHON VERSION: uses only the standard library (random, math). No numpy needed.

What this is
  A runnable software model of the NeuroGreen Edge pipeline:
    1. Delta (event) encoder   - turns raw sensor readings into sparse events
    2. LIF spiking neuron      - leaky integrate-and-fire; decides WHEN to wake the AI
    3. Tiered inference        - light model on spikes, heavy model only when confirmed
    4. Edge-first transmission - only confirmed events go to the cloud
    5. Renewable-aware scheduler - defers non-urgent compute to high-solar hours
  It is compared with a conventional baseline that polls & infers on every tick.

IMPORTANT (honest limitations)
  * Sensor data is SYNTHETIC (generated here with a fixed random seed).
  * Energy figures are in RELATIVE ENERGY UNITS (REU) using ASSUMED per-operation
    costs (see COST). They are NOT measurements from neuromorphic hardware.
  * Real hardware (e.g. Intel Loihi / BrainChip Akida / SpiNNaker) would replace COST.
  * Python's random module differs from numpy's generator, so exact numbers differ
    from the numpy version of this script. Re-report the numbers this script prints.
"""
import math
import random

SEED = 2026
rng = random.Random(SEED)

# ---------- assumed relative energy costs (REU per operation) ----------
COST = dict(
    dense_infer=100.0,   # conventional model inference on one room-tick (CPU/GPU class)
    light_infer=10.0,    # lightweight model run after a spike
    heavy_infer=100.0,   # heavy model, only when light model is unsure/confirms
    snn_step=0.5,        # neuron update when an event arrives
    idle_tick=0.05,      # sleeping sensor/neuron per tick
    tx_msg=50.0,         # sending one message to the cloud
)

N_ROOMS = 12
DAYS = 7
TICKS = DAYS * 24 * 60            # 1-minute resolution
ANOM_PER_WEEK = 24


# ---------------------------------------------------------------- data
def synth_building():
    """Returns occ[room][tick], power[room][tick], anomalies, clean[room][tick]."""
    nominal_idle = [rng.uniform(0.15, 0.35) for _ in range(N_ROOMS)]   # kW
    nominal_occ = [rng.uniform(0.9, 1.6) for _ in range(N_ROOMS)]      # kW
    occ, power = [], []
    for r in range(N_ROOMS):
        state = [0] * TICKS
        # occupied in blocks during working hours on weekdays
        for d in range(DAYS):
            if d % 7 >= 5 and rng.random() < 0.8:
                continue
            n_blocks = rng.randrange(1, 4)
            for _ in range(n_blocks):
                start = d * 1440 + int(rng.uniform(8, 16) * 60)
                dur = int(rng.uniform(40, 150))
                for t in range(start, min(start + dur, TICKS)):
                    state[t] = 1
        occ.append(state)
        idle, busy = nominal_idle[r], nominal_occ[r]
        power.append([idle + (busy - idle) * state[t] + rng.gauss(0, 0.012)
                      for t in range(TICKS)])
    clean = [row[:] for row in power]   # fault-free copy, used only for calibration
    # inject anomalies (equipment faults: +55..90% for 8..25 min)
    anomalies = []
    for _ in range(ANOM_PER_WEEK):
        r = rng.randrange(0, N_ROOMS)
        s = rng.randrange(60, TICKS - 60)
        d = rng.randrange(8, 26)
        if any(a[0] == r and abs(a[1] - s) < 90 for a in anomalies):
            continue
        factor = rng.uniform(1.55, 1.9)
        for t in range(s, s + d):
            power[r][t] *= factor
        anomalies.append((r, s, s + d))
    return occ, power, sorted(anomalies, key=lambda a: a[1]), clean


# ---------------------------------------------------------------- detectors
class Expected:
    """Online expected-power estimate per (room, occupancy state); updated only on normal data."""
    def __init__(self):
        self.mu = [[None, None] for _ in range(N_ROOMS)]

    def get(self, r, s):
        return self.mu[r][s]

    def update(self, r, s, x):
        m = self.mu[r][s]
        self.mu[r][s] = x if m is None else 0.98 * m + 0.02 * x


def warm_start(exp, occ, clean, ticks=2 * 1440):
    """Commissioning period: learn expected power per occupancy state from fault-free data."""
    for r in range(N_ROOMS):
        for s_ in (0, 1):
            vals = [clean[r][t] for t in range(ticks) if occ[r][t] == s_]
            if vals:
                exp.mu[r][s_] = sum(vals) / len(vals)
        # state never seen in calibration window: fall back to idle level scaled
        if exp.mu[r][1] is None:
            exp.mu[r][1] = exp.mu[r][0] * 4.0


def score_detection(flags, anomalies):
    """flags: dict room -> sorted list of flagged ticks"""
    det, lat = 0, []
    covered = [bytearray(TICKS) for _ in range(N_ROOMS)]
    for r, s, e in anomalies:
        for t in range(s, min(e + 15, TICKS)):
            covered[r][t] = 1
        hit = [t for t in flags[r] if s <= t < e + 15]
        if hit:
            det += 1
            lat.append(hit[0] - s)
    # false alarm episodes: flagged ticks outside any anomaly window, grouped (gap > 20 ticks)
    fa = 0
    for r in range(N_ROOMS):
        last = -999
        for t in flags[r]:
            if not covered[r][t]:
                if t - last > 20:
                    fa += 1
                last = t
    return dict(detected=det, total=len(anomalies),
                recall=det / max(1, len(anomalies)),
                mean_latency_min=(sum(lat) / len(lat)) if lat else None,
                false_alarm_episodes=fa)


# ---- baseline: poll + dense inference every tick, every room, stream everything to cloud
def run_baseline(occ, power, anomalies, clean):
    exp = Expected()
    warm_start(exp, occ, clean)
    flags = {r: [] for r in range(N_ROOMS)}
    energy = 0.0
    msgs = 0
    consec = [0] * N_ROOMS
    for t in range(TICKS):
        for r in range(N_ROOMS):
            s = occ[r][t]
            x = power[r][t]
            energy += COST['dense_infer']
            msgs += 1
            energy += COST['tx_msg'] * 0.2   # batched upload, assumed 0.2 of a full msg per reading
            m = exp.get(r, s)
            if x > 1.35 * m:
                consec[r] += 1
                if consec[r] >= 3:
                    flags[r].append(t)
            else:
                consec[r] = 0
                exp.update(r, s, x)
    return dict(energy=energy, msgs=msgs, detection=score_detection(flags, anomalies),
                inferences=TICKS * N_ROOMS)


# ---- NeuroGreen Edge: delta encoder -> LIF neuron -> tiered inference -> edge-first tx
def run_neurogreen(occ, power, anomalies, clean, theta=0.30, leak=0.85,
                   delta_thr=0.06, heartbeat=30):
    exp = Expected()
    warm_start(exp, occ, clean)
    flags = {r: [] for r in range(N_ROOMS)}
    energy = 0.0
    last_ref = [power[r][0] for r in range(N_ROOMS)]
    v = [0.0] * N_ROOMS                   # membrane potentials
    watch = [0] * N_ROOMS                 # ticks left in watch window after a spike
    prev_occ = [occ[r][0] for r in range(N_ROOMS)]
    consec = [0] * N_ROOMS
    events = spikes = light = heavy = msgs = 0
    for t in range(TICKS):
        for r in range(N_ROOMS):
            s = occ[r][t]
            x = power[r][t]
            v[r] *= leak
            d = x - last_ref[r]
            if abs(d) > delta_thr * max(last_ref[r], 0.1):    # event (delta) encoder
                events += 1
                last_ref[r] = x
                v[r] += abs(d) / max(exp.get(r, s), 0.1)
                energy += COST['snn_step']
            else:
                energy += COST['idle_tick']
            if s != prev_occ[r]:                              # occupancy change is itself an event
                events += 1
                v[r] += 0.2
                prev_occ[r] = s
                energy += COST['snn_step']
            fire = v[r] > theta                               # LIF neuron threshold
            if fire:
                spikes += 1
                v[r] = 0.0
                watch[r] = 6
            hb = (t % heartbeat == r % heartbeat)             # slow safety-net check
            if fire or watch[r] > 0 or hb:
                watch[r] = max(0, watch[r] - 1)
                energy += COST['light_infer']
                light += 1
                m = exp.get(r, s)
                if x > 1.2 * m:
                    watch[r] = max(watch[r], 3)
                if x > 1.35 * m:
                    consec[r] += 1
                    # confirm with heavy model only once
                    if consec[r] == 3:
                        energy += COST['heavy_infer']
                        heavy += 1
                        energy += COST['tx_msg']              # edge-first: only confirmed events go to cloud
                        msgs += 1
                    if consec[r] >= 3:
                        flags[r].append(t)
                else:
                    consec[r] = 0
                    exp.update(r, s, x)
            # anomaly persists while power stays high, keep watching
            elif consec[r] > 0 or x > 1.2 * exp.get(r, s):
                watch[r] = 3          # hysteresis: keep a light watch while power stays elevated
    return dict(energy=energy, msgs=msgs, detection=score_detection(flags, anomalies),
                inferences=light + heavy, events=events, spikes=spikes,
                light=light, heavy=heavy)


# ---------------------------------------------------------------- renewable-aware scheduler
def solar_profile(days):
    out = [[0.0] * 24 for _ in range(days)]
    for d in range(days):
        cloud = rng.uniform(0.45, 1.0)
        for h in range(24):
            if 6 <= h <= 18:
                out[d][h] = max(0.0, math.sin(math.pi * (h - 6) / 12)) * cloud
    return out


def _mean(seq):
    return sum(seq) / len(seq)


def run_scheduler(days=30, jobs_per_day=8):
    solar = solar_profile(days)
    flat = [x for day in solar for x in day]
    base_cov, green_cov, e_total = 0.0, 0.0, 0.0
    delays = []
    for d in range(days):
        for _ in range(jobs_per_day):
            arr = d * 24 + rng.randrange(0, 24)
            dur = rng.randrange(1, 3)                  # hours
            deadline = rng.randrange(8, 13)            # must finish within 8-12 h (non-urgent)
            kwh = 0.4 * dur                            # edge server draw 0.4 kW
            e_total += kwh
            end = min(len(flat) - dur, arr + deadline - dur)
            # baseline: run immediately
            base_cov += kwh * _mean(flat[arr:arr + dur])
            # green: choose best start in [arr, end]
            best = max(range(arr, end + 1), key=lambda s: _mean(flat[s:s + dur]))
            green_cov += kwh * _mean(flat[best:best + dur])
            delays.append(best - arr)
    return dict(total_kwh=e_total,
                solar_share_baseline=base_cov / e_total,
                solar_share_green=green_cov / e_total,
                grid_kwh_baseline=e_total - base_cov,
                grid_kwh_green=e_total - green_cov,
                mean_delay_h=_mean(delays), max_delay_h=max(delays),
                days=days, jobs=days * jobs_per_day)


# ---------------------------------------------------------------- run the demo
if __name__ == "__main__":
    print("NeuroGreen Edge - demo run (simulation, generated data, seed 2026, pure Python)")
    print("Building: 12 rooms, 7 days, 1 reading per minute, up to 24 injected faults\n")
    occ, power, anomalies, clean = synth_building()
    base = run_baseline(occ, power, anomalies, clean)
    ng = run_neurogreen(occ, power, anomalies, clean)
    sched = run_scheduler()

    def fmt_lat(x):
        return "n/a" if x is None else f"{x:.1f}"

    def row(name, a, b):
        print(f"{name:<28}{a:>16}{b:>18}")

    total = base['detection']['total']
    row("", "Normal system", "NeuroGreen Edge")
    print("-" * 62)
    row("Faults found", f"{base['detection']['detected']} / {total}", f"{ng['detection']['detected']} / {total}")
    row("Avg time to detect (min)", fmt_lat(base['detection']['mean_latency_min']), fmt_lat(ng['detection']['mean_latency_min']))
    row("False alarms", base['detection']['false_alarm_episodes'], ng['detection']['false_alarm_episodes'])
    row("AI checks run", f"{base['inferences']:,}", f"{ng['inferences']:,}")
    row("Messages to cloud", f"{base['msgs']:,}", f"{ng['msgs']:,}")
    row("Relative energy (million)", f"{base['energy']/1e6:.2f}", f"{ng['energy']/1e6:.2f}")
    print("-" * 62)
    print(f"Energy saving (assumed costs): {100*(1-ng['energy']/base['energy']):.1f}%")
    print(f"AI checks avoided            : {100*(1-ng['inferences']/base['inferences']):.1f}%\n")
    print("Solar-aware scheduler (30 days, 240 delayable jobs)")
    print(f"Solar share of job energy : {sched['solar_share_baseline']*100:.0f}% -> {sched['solar_share_green']*100:.0f}%")
    print(f"Grid electricity (kWh)    : {sched['grid_kwh_baseline']:.1f} -> {sched['grid_kwh_green']:.1f}")
    print(f"Average delay (hours)     : {sched['mean_delay_h']:.1f}")
    print("\nNote: energy is in relative units from assumed costs - not measured.")
