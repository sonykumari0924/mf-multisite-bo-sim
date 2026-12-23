"""
simulator.py
Virtual Perovskite Solar Cell Laboratory Simulator for HITEC Project 3.

Models:
- Process space: 2D normalized inputs x in [0, 1]^2 (e.g., annealing temp, precursor ratio)
- Multi-fidelity measurements:
    * Low fidelity (s=0.2, cost=1.0): Fast, noisy layer-level characterization with slight bias
    * High fidelity (s=1.0, cost=5.0): Slow, high-accuracy full-device fabrication
- Multi-site variability:
    * Lab A / Jülich (site=0): Reference lab (offset = 0.0%)
    * Lab B / Erlangen (site=1): Systematic calibration/humidity offset (-1.5%)
- WP4 Escalation Rule: Flags measurements deviating >3 sigma from surrogate prediction.
"""

import torch

DTYPE = torch.double

SITE_NAMES = {0: "Juelich", 1: "Erlangen"}
SITE_OFFSETS = {0: 0.0, 1: -1.5}

FIDELITY_CONFIG = {
    1.0: {"name": "full_device", "cost": 5.0, "noise_std": 0.15},
    0.2: {"name": "layer_level", "cost": 1.0, "noise_std": 0.50},
}


def true_efficiency(x: torch.Tensor) -> torch.Tensor:
    """
    Ground-truth full-device solar cell efficiency (%) for 2D inputs x in [0, 1]^2.
    """
    x1, x2 = x[..., 0], x[..., 1]
    peak1 = 24.0 * torch.exp(-((x1 - 0.65) ** 2 + (x2 - 0.35) ** 2) / 0.08)
    peak2 = 16.0 * torch.exp(-((x1 - 0.25) ** 2 + (x2 - 0.75) ** 2) / 0.12)
    return peak1 + peak2


def get_true_optimum(grid_size: int = 200) -> float:
    """Computes the exact global maximum efficiency on a dense 2D grid."""
    g = torch.linspace(0.0, 1.0, grid_size, dtype=DTYPE)
    g1, g2 = torch.meshgrid(g, g, indexing="ij")
    grid = torch.stack([g1.reshape(-1), g2.reshape(-1)], dim=-1)
    return true_efficiency(grid).max().item()


def run_experiment(
    x: torch.Tensor,
    fidelity: float = 1.0,
    site: int = 0,
) -> tuple[torch.Tensor, float]:
    """
    Simulates a laboratory fabrication/characterization experiment.
    Returns (observed_efficiency_tensor, cost).
    """
    cfg = FIDELITY_CONFIG[fidelity]
    base_val = true_efficiency(x)

    # Low-fidelity layer test has a slight systematic process-dependent bias
    fidelity_bias = 0.0 if fidelity == 1.0 else -1.2 * (x[..., 0] - 0.5)
    site_offset = SITE_OFFSETS[site]

    noise = torch.randn_like(base_val) * cfg["noise_std"]
    observed = base_val + fidelity_bias + site_offset + noise
    return observed.unsqueeze(-1), cfg["cost"]


def check_escalation(
    observed_y: float,
    pred_mean: float,
    pred_std: float,
    sigma_threshold: float = 3.0,
) -> tuple[bool, float]:
    """
    WP4 Closed-Loop Escalation Rule:
    Returns (should_escalate, z_score) if |observed - pred_mean| > 3 * pred_std.
    """
    if pred_std <= 1e-6:
        return False, 0.0
    z_score = abs(observed_y - pred_mean) / pred_std
    return bool(z_score > sigma_threshold), float(z_score)


if __name__ == "__main__":
    # Quick standalone sanity test
    opt = get_true_optimum()
    test_x = torch.tensor([[0.65, 0.35]], dtype=DTYPE)
    y_juelich, c_hf = run_experiment(test_x, fidelity=1.0, site=0)
    y_erlangen, c_lf = run_experiment(test_x, fidelity=0.2, site=1)

    print(f"True Global Optimum: {opt:.2f}%")
    print(f"Juelich (Full Device, cost={c_hf}): {y_juelich.item():.2f}%")
    print(f"Erlangen (Layer Test, cost={c_lf}): {y_erlangen.item():.2f}%")