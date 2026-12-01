"""Regenerates report figures from neurogreen_demo.py (pure-Python simulation).
Only the plotting needs matplotlib; the simulation itself needs nothing.
Run: python make_figs.py   (put neurogreen_demo.py in the same folder)"""
import os, subprocess, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import neurogreen_demo as n

OUT = "figs"; os.makedirs(OUT, exist_ok=True)
NAVY, GREEN, RED = "#0F2A3F", "#1B7F5C", "#E9A8A0"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 11})

occ, power, an, clean = n.synth_building()
base = n.run_baseline(occ, power, an, clean)
ng = n.run_neurogreen(occ, power, an, clean)
sched = n.run_scheduler()

def save(fig, name):
    fig.tight_layout(); fig.savefig(f"{OUT}/{name}", dpi=200); plt.close(fig)

# energy bars
fig, ax = plt.subplots(figsize=(6, 3.6))
b = ax.bar(["Normal system", "NeuroGreen Edge"], [base["energy"]/1e6, ng["energy"]/1e6], color=[NAVY, GREEN], width=0.5)
for r, v in zip(b, [base["energy"]/1e6, ng["energy"]/1e6]):
    ax.text(r.get_x()+r.get_width()/2, v+0.2, f"{v:.2f} M", ha="center")
ax.set_ylabel("Relative energy units (millions)"); ax.set_title("Relative energy, 7 days (assumed costs)")
save(fig, "energy.png")

# saving vs assumed cost
fig, ax = plt.subplots(figsize=(6, 3.6)); xs, ys = [], []
for dc in (100, 30, 10, 3):
    n.COST["dense_infer"] = dc
    bb = n.run_baseline(occ, power, an, clean); n.COST["dense_infer"] = 100
    xs.append(str(dc)); ys.append(100*(1-ng["energy"]/bb["energy"]))
r = ax.bar(xs, ys, color=GREEN, width=0.5)
for rr, v in zip(r, ys): ax.text(rr.get_x()+rr.get_width()/2, v+1, f"{v:.0f}%", ha="center")
ax.set_ylim(0, 110); ax.set_xlabel("Assumed cost of one normal AI check (units)"); ax.set_ylabel("Energy saving (%)")
ax.set_title("Saving under cheaper assumptions"); save(fig, "saving.png")

# threshold trade-off
ths = (0.15, 0.3, 0.5, 0.8); sv, rc = [], []
for t in ths:
    g = n.run_neurogreen(occ, power, an, clean, theta=t)
    sv.append(100*(1-g["energy"]/base["energy"])); rc.append(100*g["detection"]["recall"])
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.plot(ths, sv, "o-", color=GREEN, label="Energy saving (%)")
ax.plot(ths, rc, "s--", color=NAVY, label="Fault recall (%)")
ax.set_ylim(80, 101); ax.set_xlabel("LIF firing threshold \u03b8"); ax.set_title("Threshold trade-off")
ax.legend(loc="lower right", frameon=False); save(fig, "threshold.png")

# scheduler grid kWh
fig, ax = plt.subplots(figsize=(6, 3.6))
vals = [sched["grid_kwh_baseline"], sched["grid_kwh_green"]]
r = ax.bar(["Run immediately", "Solar-aware"], vals, color=[NAVY, GREEN], width=0.5)
for rr, v in zip(r, vals): ax.text(rr.get_x()+rr.get_width()/2, v+1.5, f"{v:.1f}", ha="center")
ax.set_ylabel("Grid electricity (kWh, 30 days)"); ax.set_title("Grid electricity with and without scheduler")
save(fig, "grid.png")

# one faulty room: raw power + events
room, s, e = next(a for a in an if a[1] > 120)
lo, hi = s-60, s+120
last = power[room][lo]; ev = []
for t in range(lo+1, hi):
    if abs(power[room][t]-last) > 0.06*max(last, 0.1): ev.append(t); last = power[room][t]
fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 4), sharex=True, gridspec_kw={"height_ratios": [1, 1]})
a1.plot(range(lo, hi), power[room][lo:hi], color=NAVY, lw=1); a1.axvspan(s, e, color=RED, alpha=0.5)
a1.set_ylabel("Power (kW)"); a1.set_title(f"Room {room}: injected fault (shaded) and sparse events")
a2.vlines(ev, 0, 1, color=GREEN, lw=2); a2.set_yticks([]); a2.set_ylabel("Events"); a2.set_xlabel("Minute")
save(fig, "events.png")

# program-output capture (rendered from the real output of the script)
txt = subprocess.run([sys.executable, "neurogreen_demo.py"], capture_output=True, text=True).stdout.rstrip().split("\n")
h = 0.19*len(txt)+0.7
fig = plt.figure(figsize=(9.5, h), facecolor="#1E1E1E"); fig.text(0.02, 1-0.35/h, "PS C:\\Users\\welcome\\Downloads> python neurogreen_demo.py", color="#CCCCCC", family="monospace", fontsize=9, va="center")
for i, line in enumerate(txt):
    fig.text(0.02, 1-(0.6+0.19*i)/h, line, color="#E6E6E6", family="monospace", fontsize=9, va="center")
fig.savefig(f"{OUT}/terminal.png", dpi=200, facecolor=fig.get_facecolor()); plt.close(fig)
print("done")
