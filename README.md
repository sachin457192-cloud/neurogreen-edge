# NeuroGreen Edge

Event-driven, energy-aware AI for sustainable buildings.
Mini-project for 2026CSAE102 Technology and Sustainability, Bennett University.
Team NeuroGrid Innovations: Prathivi Singh Chauhan, Sarvagya Mishra, Sachin Sharma, Rachit Kumar Singh.

## Problem
Smart buildings process every sensor reading all the time, even when nothing changes. This wastes electricity, data and cloud computing.

## Idea
Wake the AI only when something changes, send only confirmed faults to the cloud, and delay non-urgent jobs to sunny hours.

Pipeline: delta (event) encoder -> LIF spiking neuron -> light check -> heavy check -> edge-first transmission, plus a solar-aware scheduler.

## Run
python neurogreen_demo.py

Pure Python (standard library only), so nothing needs installing.
make_figs.py redraws the report figures and needs matplotlib.

## Results (seed 2026, 12 rooms, 7 days, 24 injected faults)
- Both systems found 24 of 24 faults in about 2.0 min
- NeuroGreen Edge ran 38,479 AI checks vs 120,960 (68.2% fewer)
- 24 cloud messages vs 120,960
- About 97% less relative energy under assumed costs
- Solar share of delayable jobs: 25% -> 51%

## Limitations
Simulation on generated data. Energy is in relative units from assumed costs, not measured. It has not run on real neuromorphic hardware.

## SDGs
SDG 7 (main), SDG 9, SDG 11
