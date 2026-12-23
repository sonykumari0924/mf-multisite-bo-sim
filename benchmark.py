"""
benchmark.py
Runs a 10-seed budget-matched benchmark comparing Baseline Single-Site BO
against Cost-Aware Multi-Fidelity Multi-Site BO (HITEC Project 3).

Outputs:
- provenance_log.csv: Full WP1/WP4 experimental provenance & 3-sigma escalation log
- convergence_comparison.png: Mean +/- 1 std convergence curves across 10 seeds
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from simulator import get_true_optimum
from optimizers import run_baseline_bo, run_mf_multisite_bo


def align_to_budget_grid(cost_hist: list, eff_hist: list, budget_grid: np.ndarray) -> np.ndarray:
    """Forward-fills best efficiency onto a common cumulative budget grid."""
    costs = np.array(cost_hist)
    effs = np.array(eff_hist)
    aligned = np.zeros_like(budget_grid, dtype=float)
    for i, b in enumerate(budget_grid):
        idx = np.searchsorted(costs, b, side="right") - 1
        idx = max(0, min(idx, len(effs) - 1))
        aligned[i] = effs[idx]
    return aligned


def main(num_seeds: int = 10, total_budget: float = 60.0):
    seeds = list(range(num_seeds))
    budget_grid = np.arange(15.0, total_budget + 1.0, 1.0)
    true_opt = get_true_optimum()

    base_curves, mf_curves = [], []
    base_hf_counts, mf_hf_counts = [], []
    learned_offsets = []
    all_provenance = []

    print(f"Running {num_seeds}-seed benchmark (Budget = {total_budget} cost units)...")
    for s in seeds:
        print(f"  Seed {s + 1}/{num_seeds}...", end="\r")
        res_base = run_baseline_bo(total_budget=total_budget, seed=s)
        res_mf = run_mf_multisite_bo(total_budget=total_budget, seed=s)

        base_curves.append(align_to_budget_grid(res_base["cost"], res_base["best_true"], budget_grid))
        mf_curves.append(align_to_budget_grid(res_mf["cost"], res_mf["best_true"], budget_grid))

        base_hf_counts.append(res_base["hf_evals"])
        mf_hf_counts.append(res_mf["hf_evals"])
        learned_offsets.append(res_mf["learned_offset"])

        all_provenance.extend(res_base["provenance"])
        all_provenance.extend(res_mf["provenance"])

    print("Benchmark complete!                ")

    # 1. Save WP1/WP4 Provenance Log
    df_prov = pd.DataFrame(all_provenance)
    df_prov.to_csv("provenance_log.csv", index=False)

    # 2. Compute Summary Statistics
    base_arr = np.vstack(base_curves)
    mf_arr = np.vstack(mf_curves)

    base_mean, base_std = base_arr.mean(axis=0), base_arr.std(axis=0)
    mf_mean, mf_std = mf_arr.mean(axis=0), mf_arr.std(axis=0)

    hf_reduction_pct = (1.0 - np.mean(mf_hf_counts) / np.mean(base_hf_counts)) * 100.0
    total_escalations = int(df_prov["escalate_to_scientist"].sum())

    print("\n================ BENCHMARK SUMMARY ================")
    print(f"True Global Optimum:              {true_opt:.2f}%")
    print(f"Baseline Final Efficiency:        {base_mean[-1]:.2f}% +/- {base_std[-1]:.2f}%")
    print(f"MF-MultiSite Final Efficiency:    {mf_mean[-1]:.2f}% +/- {mf_std[-1]:.2f}%")
    print(f"Avg High-Fidelity Evals (Base):   {np.mean(base_hf_counts):.1f}")
    print(f"Avg High-Fidelity Evals (MF):     {np.mean(mf_hf_counts):.1f} ({hf_reduction_pct:.1f}% fewer)")
    print(f"Learned Erlangen Offset:          {np.mean(learned_offsets):.2f}% +/- {np.std(learned_offsets):.2f}% (True: -1.50%)")
    print(f"WP4 3-Sigma Escalations Flagged:  {total_escalations} / {len(df_prov)} steps")
    print("Saved: provenance_log.csv & convergence_comparison.png")
    print("===================================================\n")

    # 3. Plot Mean +/- Std Convergence Curves
    plt.figure(figsize=(8.5, 5.2))

    plt.plot(budget_grid, base_mean, color="#1f77b4", linewidth=2, label="Baseline: Single-Site High-Fidelity BO")
    plt.fill_between(budget_grid, base_mean - base_std, base_mean + base_std, color="#1f77b4", alpha=0.18)

    plt.plot(budget_grid, mf_mean, color="#ff7f0e", linewidth=2, label="Proposed: Multi-Fidelity Multi-Site BO")
    plt.fill_between(budget_grid, mf_mean - mf_std, mf_mean + mf_std, color="#ff7f0e", alpha=0.18)

    plt.axhline(true_opt, color="gray", linestyle="--", linewidth=1.5, label=f"True Global Optimum ({true_opt:.2f}%)")

    plt.xlabel("Cumulative Experimental Budget (Cost Units)", fontsize=11)
    plt.ylabel("Best True Solar Cell Efficiency Found (%)", fontsize=11)
    plt.title(f"Single-Site vs. Multi-Fidelity Multi-Site BO ({num_seeds} Seeds, Mean ± 1 Std)", fontsize=12)
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("convergence_comparison.png", dpi=200)
    plt.show()


if __name__ == "__main__":
    main(num_seeds=10, total_budget=60.0)