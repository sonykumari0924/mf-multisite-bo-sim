# Multi-Fidelity & Multi-Site Bayesian Optimization Simulator

A modular Python benchmark comparing **Single-Site High-Fidelity Bayesian Optimization (BO)** against a **Cost-Aware, Multi-Fidelity, Multi-Site BO** framework for thin-film perovskite solar cell discovery.

Designed to prototype core algorithmic components for distributed Self-Driving Laboratories (SDLs): cross-site calibration transfer, mixed-fidelity resource allocation, provenance logging, and closed-loop anomaly escalation.

![Convergence Comparison](convergence_comparison.png)

## Problem Formulation

* **Process Space ($x \in [0, 1]^2$):** Two normalized fabrication parameters (e.g., annealing temperature and precursor ratio) over a bimodal efficiency landscape (True Global Optimum: **25.22%**).
* **Multi-Fidelity Measurements ($s$):**
  * **Low Fidelity ($s = 0.2$, Cost = 1.0):** Fast, noisy layer-level characterization ($\sigma = 0.50$) with process-dependent systematic bias.
  * **High Fidelity ($s = 1.0$, Cost = 5.0):** Slow, high-accuracy full-device fabrication ($\sigma = 0.15$).
* **Multi-Site Variability ($l$):**
  * **Lab A — Jülich ($l = 0$):** Reference site (offset = `0.0%`).
  * **Lab B — Erlangen ($l = 1$):** Systematic calibration/humidity offset (`-1.5%`).
* **Cost-Aware Decision Rule:** Uses `SingleTaskGP` with `Standardize(m=1)` and `LogExpectedImprovement` normalized by unit cost, with site- and fidelity-adjusted reference thresholds so Lab B is actively utilized despite its systematic offset.

## Key Benchmark Results (10 Seeds, Budget = 60.0 Cost Units)

| Metric | Baseline (Single-Site HF BO) | Proposed (MF Multi-Site BO) |
| :--- | :---: | :---: |
| **Final Efficiency (Mean ± 1 Std)** | 23.40% ± 3.44% | **25.19% ± 0.03%** |
| **Avg. High-Fidelity Evaluations** | 12.0 | **4.2 (65.0% fewer)** |
| **Learned Site Offset (Erlangen vs. Jülich)** | N/A | -0.68% ± 0.16% (True: -1.50%) |
| **3-Sigma Escalations Flagged** | Logged in `provenance_log.csv` | 76 / 452 total steps |

## Repository Structure

```text
mf-multisite-bo-sim/
├── simulator.py               # Virtual Jülich/Erlangen labs, fidelity costs, 3-sigma escalation
├── optimizers.py              # Baseline Single-Site BO vs. Cost-Aware MF Multi-Site BO
├── benchmark.py               # 10-seed runner, CSV provenance logger, convergence plotter
├── provenance_log.csv         # Step-by-step experimental provenance & escalation log
├── convergence_comparison.png # 10-seed Mean ± 1 Std convergence plot
├── requirements.txt           # Core dependencies
└── README.md