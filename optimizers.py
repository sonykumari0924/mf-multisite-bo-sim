"""
optimizers.py
Compares Baseline Single-Site High-Fidelity BO against
Cost-Aware Multi-Fidelity Multi-Site BO for HITEC Project 3.

Features:
- Numerically stable LogExpectedImprovement + Standardized SingleTaskGP
- Site-adjusted reference best_f so Lab B (Erlangen) is actively leveraged despite -1.5% offset
- Explicit extraction of the GP's learned Jülich vs. Erlangen systematic offset (WP3)
- Step-by-step provenance logging + 3-sigma anomaly escalation flags (WP1 & WP4)
"""

import torch
import numpy as np
from botorch.models import SingleTaskGP
from botorch.models.transforms.outcome import Standardize
from botorch.fit import fit_gpytorch_mll
from botorch.acquisition import LogExpectedImprovement
from botorch.optim import optimize_acqf
from gpytorch.mlls import ExactMarginalLogLikelihood

from simulator import (
    DTYPE,
    SITE_NAMES,
    FIDELITY_CONFIG,
    true_efficiency,
    run_experiment,
    check_escalation,
)


def estimate_site_offset(gp: SingleTaskGP, grid_size: int = 20) -> float:
    """
    WP3: Estimates the systematic offset (Erlangen - Juelich) learned by the GP
    across the 2D process space at low fidelity (s=0.2).
    """
    g = torch.linspace(0.0, 1.0, grid_size, dtype=DTYPE)
    g1, g2 = torch.meshgrid(g, g, indexing="ij")
    xy = torch.stack([g1.reshape(-1), g2.reshape(-1)], dim=-1)
    n = xy.shape[0]

    x_juelich = torch.cat([xy, torch.full((n, 1), 0.2, dtype=DTYPE), torch.zeros(n, 1, dtype=DTYPE)], dim=1)
    x_erlangen = torch.cat([xy, torch.full((n, 1), 0.2, dtype=DTYPE), torch.ones(n, 1, dtype=DTYPE)], dim=1)

    with torch.no_grad():
        mean_j = gp.posterior(x_juelich).mean
        mean_e = gp.posterior(x_erlangen).mean
    return (mean_e - mean_j).mean().item()


def run_baseline_bo(total_budget: float = 60.0, seed: int = 42) -> dict:
    """Baseline: Single-Site (Jülich), High-Fidelity (Full Device) BO."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_X = torch.rand(3, 2, dtype=DTYPE)
    train_Y, _ = run_experiment(train_X, fidelity=1.0, site=0)

    spent = 3 * FIDELITY_CONFIG[1.0]["cost"]
    best_true_history = [true_efficiency(train_X).max().item()]
    cost_history = [spent]
    provenance = []

    bounds = torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=DTYPE)
    step = 0

    while spent + 5.0 <= total_budget:
        step += 1
        gp = SingleTaskGP(train_X, train_Y, outcome_transform=Standardize(m=1))
        mll = ExactMarginalLogLikelihood(gp.likelihood, gp)
        fit_gpytorch_mll(mll)

        acq = LogExpectedImprovement(gp, best_f=train_Y.max())
        candidate, _ = optimize_acqf(acq, bounds=bounds, q=1, num_restarts=5, raw_samples=20)

        with torch.no_grad():
            post = gp.posterior(candidate)
            pred_mean = post.mean.item()
            pred_std = post.variance.sqrt().item()

        new_Y, cost = run_experiment(candidate, fidelity=1.0, site=0)
        obs_val = new_Y.item()
        escalate, z_score = check_escalation(obs_val, pred_mean, pred_std)

        train_X = torch.cat([train_X, candidate], dim=0)
        train_Y = torch.cat([train_Y, new_Y], dim=0)
        spent += cost

        best_true = true_efficiency(train_X).max().item()
        best_true_history.append(best_true)
        cost_history.append(spent)

        provenance.append({
            "seed": seed,
            "optimizer": "Baseline_SingleSite_BO",
            "step": step,
            "site": SITE_NAMES[0],
            "fidelity": FIDELITY_CONFIG[1.0]["name"],
            "x1": round(candidate[0, 0].item(), 4),
            "x2": round(candidate[0, 1].item(), 4),
            "cost": cost,
            "cumulative_cost": spent,
            "pred_mean": round(pred_mean, 3),
            "pred_std": round(pred_std, 3),
            "observed_y": round(obs_val, 3),
            "z_score": round(z_score, 2),
            "escalate_to_scientist": escalate,
            "best_true_eff": round(best_true, 3),
        })

    return {
        "cost": cost_history,
        "best_true": best_true_history,
        "provenance": provenance,
        "hf_evals": 3 + step,
    }


def run_mf_multisite_bo(total_budget: float = 60.0, seed: int = 42) -> dict:
    """Proposed: Cost-Aware Multi-Fidelity, Multi-Site BO (Jülich + Erlangen)."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Initial design: 2 high-fidelity (Jülich) + 5 low-fidelity (Jülich & Erlangen) = cost 15.0
    init_x_hf = torch.rand(2, 2, dtype=DTYPE)
    init_y_hf, _ = run_experiment(init_x_hf, fidelity=1.0, site=0)
    X_hf = torch.cat([init_x_hf, torch.ones(2, 1, dtype=DTYPE), torch.zeros(2, 1, dtype=DTYPE)], dim=1)

    init_x_lf = torch.rand(5, 2, dtype=DTYPE)
    sites_lf = torch.tensor([0, 1, 0, 1, 1], dtype=DTYPE).unsqueeze(-1)
    init_y_lf = torch.cat(
        [run_experiment(init_x_lf[i : i + 1], fidelity=0.2, site=int(sites_lf[i]))[0] for i in range(5)],
        dim=0,
    )
    X_lf = torch.cat([init_x_lf, torch.full((5, 1), 0.2, dtype=DTYPE), sites_lf], dim=1)

    train_X = torch.cat([X_hf, X_lf], dim=0)
    train_Y = torch.cat([init_y_hf, init_y_lf], dim=0)

    spent = (2 * 5.0) + (5 * 1.0)
    best_true_history = [true_efficiency(train_X[:, :2]).max().item()]
    cost_history = [spent]
    provenance = []
    hf_evals = 2
    site_counts = {0: 4, 1: 3}

    full_bounds = torch.tensor([[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]], dtype=DTYPE)
    options = [(1.0, 0, 5.0), (0.2, 0, 1.0), (0.2, 1, 1.0)]
    step = 0
    gp = None

    while spent + 1.0 <= total_budget:
        step += 1
        gp = SingleTaskGP(train_X, train_Y, outcome_transform=Standardize(m=1))
        mll = ExactMarginalLogLikelihood(gp.likelihood, gp)
        fit_gpytorch_mll(mll)

        best_score = -1.0
        best_choice = None

        for fid, site, cost in options:
            if spent + cost > total_budget:
                continue

            # Site- and fidelity-adjusted best_f so Erlangen isn't penalized for its -1.5% offset
            with torch.no_grad():
                eval_pts = torch.cat([
                    train_X[:, :2],
                    torch.full((train_X.shape[0], 1), fid, dtype=DTYPE),
                    torch.full((train_X.shape[0], 1), float(site), dtype=DTYPE),
                ], dim=1)
                local_best_f = gp.posterior(eval_pts).mean.max()

            fixed_features = {2: fid, 3: float(site)}
            acq = LogExpectedImprovement(gp, best_f=local_best_f)
            cand, log_acq_val = optimize_acqf(
                acq,
                bounds=full_bounds,
                q=1,
                num_restarts=5,
                raw_samples=20,
                fixed_features=fixed_features,
            )
            score = torch.exp(log_acq_val).item() / cost

            if score > best_score:
                best_score = score
                best_choice = (cand, fid, site, cost)

        if best_choice is None:
            break

        cand, fid, site, cost = best_choice
        with torch.no_grad():
            post = gp.posterior(cand)
            pred_mean = post.mean.item()
            pred_std = post.variance.sqrt().item()

        new_Y, _ = run_experiment(cand[:, :2], fidelity=fid, site=site)
        obs_val = new_Y.item()
        escalate, z_score = check_escalation(obs_val, pred_mean, pred_std)

        train_X = torch.cat([train_X, cand], dim=0)
        train_Y = torch.cat([train_Y, new_Y], dim=0)
        spent += cost
        site_counts[site] += 1
        if fid == 1.0:
            hf_evals += 1

        best_true = true_efficiency(train_X[:, :2]).max().item()
        best_true_history.append(best_true)
        cost_history.append(spent)

        provenance.append({
            "seed": seed,
            "optimizer": "MF_MultiSite_BO",
            "step": step,
            "site": SITE_NAMES[site],
            "fidelity": FIDELITY_CONFIG[fid]["name"],
            "x1": round(cand[0, 0].item(), 4),
            "x2": round(cand[0, 1].item(), 4),
            "cost": cost,
            "cumulative_cost": spent,
            "pred_mean": round(pred_mean, 3),
            "pred_std": round(pred_std, 3),
            "observed_y": round(obs_val, 3),
            "z_score": round(z_score, 2),
            "escalate_to_scientist": escalate,
            "best_true_eff": round(best_true, 3),
        })

    learned_offset = estimate_site_offset(gp) if gp is not None else float("nan")

    return {
        "cost": cost_history,
        "best_true": best_true_history,
        "provenance": provenance,
        "hf_evals": hf_evals,
        "site_counts": site_counts,
        "learned_offset": learned_offset,
    }


if __name__ == "__main__":
    # Quick single-seed sanity check
    res = run_mf_multisite_bo(total_budget=60.0, seed=42)
    print(f"Best True Efficiency: {res['best_true'][-1]:.2f}%")
    print(f"High-Fidelity Evals:  {res['hf_evals']}")
    print(f"Site Usage (Juelich/Erlangen): {res['site_counts'][0]} / {res['site_counts'][1]}")
    print(f"Learned Erlangen Offset: {res['learned_offset']:.2f}% (True: -1.50%)") 