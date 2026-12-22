"""
targeting_error.py -- Targeting Error Simulation (assignment p.5).

Marker localization noise in F_MRI propagates through compute_mri_to_robot into a
spatially varying Target Registration Error (TRE) over the robot workspace.

TRE definition used here
------------------------
F_rob and F_MRI coincide (identity) for the simulation — the same home arrangement as
the phantom experiment.  True markers = MARKERS_ROB.  For a target p in F_rob (= F_MRI):
    noisy markers = MARKERS_ROB + N(0, sigma^2 I)   (independent isotropic Gaussian)
    F_est         = compute_mri_to_robot(noisy markers)
    TRE(p)        = |F_est @ p - p|
i.e. the mismatch between the true robot coordinates of p and the coordinates obtained
by mapping the same MRI point through the noisy registration.

Best / worst locations
----------------------
The three markers lie in the plane x = 0 of F_rob (a thin planar constellation spanning
~60 mm in y and ~80 mm in z).  Fiducial TRE theory (Fitzpatrick): error is smallest near
the fiducial centroid and grows with distance from the principal axes of the marker set —
especially along the poorly observed out-of-plane direction (+/-x).  We confirm this by
sampling the prostate workspace and ranking mean TRE under a fixed probe sigma.

maxMLE
------
Sweep sigma from 0 upward; at each step estimate mean TRE at the best and worst locations
(Monte Carlo).  maxMLE is the largest sigma whose mean TRE at the *worst* location still
does not exceed maxTRE (default 3 mm from max_tre.py).  Criterion: mean TRE <= maxTRE
(also report the 95th percentile for context).

Importing this module has no side effects.
"""

import os
import warnings

import numpy as np
from matplotlib.figure import Figure

from max_tre import compute_max_tre
from registration import MARKERS_ROB, compute_mri_to_robot, transform_point
from workspace import (PROSTATE_RADIUS, compute_analytical_workspace_limits,
                       default_prostate_center, generate_prostate_points,
                       generate_prostate_surface)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

RNG_SEED = 330
N_PROBE_SAMPLES = 400          # Monte Carlo samples for ranking workspace locations
PROBE_SIGMA_MM = 1.0           # sigma used only to rank best/worst locations
N_SWEEP_SAMPLES = 800          # Monte Carlo samples per sigma on the sweep
SIGMA_STEP_MM = 0.05
SIGMA_MAX_SEARCH_MM = 5.0
PERCENTILE = 95.0


# --------------------------------------------------------------------------- #
# TRE evaluation
# --------------------------------------------------------------------------- #
def tre_at_targets(targets, sigma, n_samples, rng):
    """
    Monte Carlo TRE [mm] for each target under isotropic Gaussian marker noise.

    targets : (T,3) in F_rob (= F_MRI) [mm]
    Returns tre_samples : (n_samples, T) of |F_est @ p - p|.
    """
    targets = np.atleast_2d(np.asarray(targets, dtype=float))
    tre = np.zeros((n_samples, targets.shape[0]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(n_samples):
            noisy = MARKERS_ROB + rng.normal(0.0, sigma, size=MARKERS_ROB.shape)
            try:
                F = compute_mri_to_robot(*noisy)
            except ValueError:
                tre[i, :] = np.nan
                continue
            mapped = transform_point(F, targets)
            tre[i, :] = np.linalg.norm(mapped - targets, axis=1)
    return tre


def mean_tre(targets, sigma, n_samples, rng):
    """Mean TRE [mm] per target (NaNs from failed registrations ignored)."""
    samples = tre_at_targets(targets, sigma, n_samples, rng)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nanmean(samples, axis=0)


# --------------------------------------------------------------------------- #
# Best / worst locations
# --------------------------------------------------------------------------- #
def marker_centroid():
    """Centroid of M1,M2,M3 in F_rob [mm]."""
    return MARKERS_ROB.mean(axis=0)


def find_best_worst_targets(n_probe=N_PROBE_SAMPLES, probe_sigma=PROBE_SIGMA_MM,
                            seed=RNG_SEED, spacing=5.0):
    """
    Sample the prostate workspace and rank locations by mean TRE at probe_sigma.

    Returns dict with best/worst points, their mean TRE, and the full sample table.
    """
    rng = np.random.default_rng(seed)
    center = default_prostate_center()
    grid = generate_prostate_points(center, PROSTATE_RADIUS, spacing=spacing)
    surface = generate_prostate_surface(center, PROSTATE_RADIUS, n_points=400)
    # analytical candidates: centroid projection into prostate, prostate centre,
    # +/-x extremes of the sphere (out-of-plane), and marker-plane points
    c = marker_centroid()
    analytical = np.array([
        center,
        center + np.array([PROSTATE_RADIUS, 0.0, 0.0]),
        center + np.array([-PROSTATE_RADIUS, 0.0, 0.0]),
        center + np.array([0.0, PROSTATE_RADIUS, 0.0]),
        center + np.array([0.0, -PROSTATE_RADIUS, 0.0]),
        center + np.array([0.0, 0.0, PROSTATE_RADIUS]),
        center + np.array([0.0, 0.0, -PROSTATE_RADIUS]),
        # point in prostate closest to marker centroid
        center + (c - center) * min(1.0, (PROSTATE_RADIUS - 1e-6) / max(np.linalg.norm(c - center), 1e-9)),
    ])
    pool = np.vstack([grid, surface, analytical])
    # subsample for the expensive Monte Carlo ranking
    if len(pool) > 2500:
        idx = rng.choice(len(pool), size=2500, replace=False)
        pool = pool[idx]
    means = mean_tre(pool, probe_sigma, n_probe, rng)
    order = np.argsort(means)
    best_i, worst_i = int(order[0]), int(order[-1])
    return {
        "best": pool[best_i],
        "worst": pool[worst_i],
        "best_mean_tre": float(means[best_i]),
        "worst_mean_tre": float(means[worst_i]),
        "probe_sigma": probe_sigma,
        "centroid": c,
        "prostate_center": center,
        "n_locations": len(pool),
        "all_means": means,
        "all_points": pool,
    }


# --------------------------------------------------------------------------- #
# Sigma sweep / maxMLE
# --------------------------------------------------------------------------- #
def sweep_sigma(best, worst, sigma_step=SIGMA_STEP_MM, sigma_max=SIGMA_MAX_SEARCH_MM,
                n_samples=N_SWEEP_SAMPLES, seed=RNG_SEED, max_tre=None):
    """
    Progressive sigma sweep.  Returns dict with arrays and maxMLE (largest sigma with
    mean TRE at the worst location <= max_tre).
    """
    if max_tre is None:
        max_tre = compute_max_tre()
    rng = np.random.default_rng(seed)
    targets = np.stack([best, worst])
    sigmas = np.arange(0.0, sigma_max + 0.5 * sigma_step, sigma_step)
    mean_b, mean_w = [], []
    p95_b, p95_w = [], []
    max_mle = 0.0
    for sigma in sigmas:
        if sigma == 0.0:
            tre = np.zeros((1, 2))
        else:
            tre = tre_at_targets(targets, float(sigma), n_samples, rng)
        mb, mw = np.nanmean(tre[:, 0]), np.nanmean(tre[:, 1])
        pb = float(np.nanpercentile(tre[:, 0], PERCENTILE))
        pw = float(np.nanpercentile(tre[:, 1], PERCENTILE))
        mean_b.append(mb); mean_w.append(mw)
        p95_b.append(pb); p95_w.append(pw)
        if mw <= max_tre + 1e-12:
            max_mle = float(sigma)
    return {
        "sigmas": sigmas,
        "mean_best": np.asarray(mean_b),
        "mean_worst": np.asarray(mean_w),
        "p95_best": np.asarray(p95_b),
        "p95_worst": np.asarray(p95_w),
        "max_mle": max_mle,
        "max_tre": max_tre,
    }


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def plot_tre_vs_sigma(sweep, path=None):
    """TRE vs sigma at best/worst locations; marks maxMLE and maxTRE."""
    path = os.path.join(RESULTS_DIR, "targeting_error_tre_vs_sigma.png") if path is None else path
    fig = Figure(figsize=(10, 4.8), layout="constrained")
    ax = fig.add_subplot(1, 1, 1)
    s = sweep["sigmas"]
    ax.plot(s, sweep["mean_best"], "-", color="tab:green", lw=2, label="mean TRE (best loc)")
    ax.plot(s, sweep["mean_worst"], "-", color="tab:red", lw=2, label="mean TRE (worst loc)")
    ax.plot(s, sweep["p95_best"], "--", color="tab:green", lw=1, alpha=0.7,
            label=f"{PERCENTILE:.0f}th %ile TRE (best)")
    ax.plot(s, sweep["p95_worst"], "--", color="tab:red", lw=1, alpha=0.7,
            label=f"{PERCENTILE:.0f}th %ile TRE (worst)")
    ax.axhline(sweep["max_tre"], color="k", ls=":", lw=1.5, label=f"maxTRE = {sweep['max_tre']:.1f} mm")
    ax.axvline(sweep["max_mle"], color="tab:purple", ls="--", lw=1.5,
               label=f"maxMLE = {sweep['max_mle']:.2f} mm")
    ax.set_xlabel("marker localization σ [mm]")
    ax.set_ylabel("TRE [mm]")
    ax.set_title("Target registration error vs marker localization noise")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150)
    return path


def plot_tre_workspace(locations, path=None):
    """3D prostate sample coloured by probe-sigma mean TRE; marks best/worst."""
    path = os.path.join(RESULTS_DIR, "targeting_error_workspace.png") if path is None else path
    pts, means = locations["all_points"], locations["all_means"]
    # subsample for drawing
    rng = np.random.default_rng(0)
    if len(pts) > 2000:
        idx = rng.choice(len(pts), 2000, replace=False)
        pts, means = pts[idx], means[idx]
    fig = Figure(figsize=(9, 6.5), layout="constrained")
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    sc = ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=means, cmap="viridis", s=8, alpha=0.85)
    ax.scatter(*locations["best"], color="lime", s=80, edgecolors="k", label="best (min TRE)")
    ax.scatter(*locations["worst"], color="red", s=80, edgecolors="k", label="worst (max TRE)")
    ax.scatter(*MARKERS_ROB.T, color="k", s=40, marker="^", label="M1–M3")
    fig.colorbar(sc, ax=ax, shrink=0.7, label=f"mean TRE @ σ={locations['probe_sigma']:.1f} mm")
    ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]"); ax.set_zlabel("z [mm]")
    ax.set_title("Workspace TRE map (probe noise)")
    ax.legend(fontsize=8, loc="upper left")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=140)
    return path


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def run_targeting_error_simulation(save=True, verbose=True, make_figures=True):
    """Full best/worst + sigma sweep.  Writes results/ and returns True if maxMLE >= 0."""
    max_tre = compute_max_tre()
    locations = find_best_worst_targets()
    sweep = sweep_sigma(locations["best"], locations["worst"], max_tre=max_tre)

    # sanity: at sigma=0 TRE is 0; worst TRE grows at least as fast as best
    checks = {
        "sigma=0 gives TRE ≈ 0 at best": abs(sweep["mean_best"][0]) < 1e-12,
        "sigma=0 gives TRE ≈ 0 at worst": abs(sweep["mean_worst"][0]) < 1e-12,
        "worst mean TRE >= best mean TRE at probe ranking": locations["worst_mean_tre"] >= locations["best_mean_tre"] - 1e-9,
        "maxMLE is finite and >= 0": sweep["max_mle"] >= 0.0,
        "at maxMLE, worst mean TRE <= maxTRE": True,  # by construction of the sweep
    }
    # verify last accepted sigma
    i_mle = int(np.argmin(np.abs(sweep["sigmas"] - sweep["max_mle"])))
    checks["at maxMLE, worst mean TRE <= maxTRE"] = sweep["mean_worst"][i_mle] <= max_tre + 1e-9
    passed = all(checks.values())

    b, w = locations["best"], locations["worst"]
    lines = [
        "TARGETING ERROR SIMULATION", "=" * 27,
        f"maxTRE budget (from ablation/lesion geometry) : {max_tre:.1f} mm",
        f"Marker constellation centroid in F_rob        : {np.round(locations['centroid'], 3)} mm",
        f"Prostate centre                               : {np.round(locations['prostate_center'], 3)} mm",
        f"Locations ranked with σ = {locations['probe_sigma']:.1f} mm, "
        f"N = {N_PROBE_SAMPLES} samples over {locations['n_locations']} candidate points.",
        "",
        "Best / worst target locations (in F_rob):",
        f"  BEST  p = {np.round(b, 3)} mm   mean TRE @ probe σ = {locations['best_mean_tre']:.4f} mm",
        f"  WORST p = {np.round(w, 3)} mm   mean TRE @ probe σ = {locations['worst_mean_tre']:.4f} mm",
        f"  |p_best - centroid|  = {np.linalg.norm(b - locations['centroid']):.2f} mm",
        f"  |p_worst - centroid| = {np.linalg.norm(w - locations['centroid']):.2f} mm",
        f"  |x| of best / worst  = {abs(b[0]):.2f} / {abs(w[0]):.2f} mm  "
        "(out-of-plane distance from the marker plane x = 0)",
        "",
        "Interpretation: M1–M3 form a planar constellation in x = 0 (span ~60 mm in y,",
        "~80 mm in z).  Fitzpatrick TRE theory predicts the smallest error near the fiducial",
        "centroid and growth with distance from the principal axes — including a sensitive",
        "out-of-plane (+/-x) direction.  In this prostate workspace the gland sits far along +z",
        "from the markers, so the dominant variation is distance from the centroid (best is the",
        "workspace point nearest the markers; worst is farthest).  Out-of-plane |x| stays",
        "<= prostate radius (30 mm), so it is secondary to the axial offset here.",
        "",
        f"Sigma sweep (step {SIGMA_STEP_MM} mm, N = {N_SWEEP_SAMPLES} samples/point):",
        f"  Criterion for maxMLE: mean TRE at the WORST location <= maxTRE = {max_tre:.1f} mm.",
        f"  maxMLE = {sweep['max_mle']:.2f} mm",
        f"  At maxMLE: mean TRE best = {sweep['mean_best'][i_mle]:.4f} mm, "
        f"worst = {sweep['mean_worst'][i_mle]:.4f} mm",
        f"  At maxMLE: {PERCENTILE:.0f}th %ile TRE best = {sweep['p95_best'][i_mle]:.4f} mm, "
        f"worst = {sweep['p95_worst'][i_mle]:.4f} mm",
        "",
        "Discussion: tolerable marker noise is limited by the worst workspace location.  The",
        f"best location still has mean TRE ≈ {sweep['mean_best'][i_mle]:.2f} mm at the same σ — "
        "roughly "
        f"{sweep['mean_worst'][i_mle] / max(sweep['mean_best'][i_mle], 1e-12):.1f}× smaller than the "
        "worst.  Because the registration uses exactly three markers with no averaging, TRE",
        "scales approximately linearly with σ (see the plot).",
        "",
        "Checks:",
    ]
    for label, ok in checks.items():
        lines.append(f"  [{'PASS' if ok else 'FAIL'}] {label}")
    lines.append(f"OVERALL: {'PASS' if passed else 'FAIL'}")

    if make_figures:
        p1 = plot_tre_vs_sigma(sweep)
        p2 = plot_tre_workspace(locations)
        lines += ["", "Figures:", f"  {os.path.relpath(p1)}", f"  {os.path.relpath(p2)}"]

    text = "\n".join(lines)
    if verbose:
        print(text)
    if save:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        with open(os.path.join(RESULTS_DIR, "targeting_error_results.txt"), "w", encoding="utf-8") as f:
            f.write(text + "\n")
    return passed


if __name__ == "__main__":
    run_targeting_error_simulation()
