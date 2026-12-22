"""
max_tre.py -- Maximum Targeting Error (assignment section "MAXIMUM TARGETING ERROR", p.3).

A GreenLight laser vaporizes a sphere of diameter 12 mm (radius R_abl = 6 mm) about the
needle tip.  A lesion of diameter 6 mm (radius R_les = 3 mm) must be fully covered by the
ablation sphere even when the tip misses the lesion centre by up to maxTRE.

Geometry (concentric worst case): the ablation sphere must contain the lesion sphere, so
    R_abl >= R_les + maxTRE
    maxTRE = R_abl - R_les = 6 - 3 = 3 mm.

Importing this module has no side effects.
"""

import os

import numpy as np
from matplotlib.figure import Figure

ABLATION_DIAMETER_MM = 12.0
LESION_DIAMETER_MM = 6.0
ABLATION_RADIUS_MM = ABLATION_DIAMETER_MM / 2.0   # 6 mm
LESION_RADIUS_MM = LESION_DIAMETER_MM / 2.0       # 3 mm

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def compute_max_tre(ablation_diameter=ABLATION_DIAMETER_MM, lesion_diameter=LESION_DIAMETER_MM):
    """
    Maximum permissible targeting error [mm] so a spherical ablation of the given diameter
    still fully covers a spherical lesion of the given diameter.

    maxTRE = R_ablation - R_lesion.  Raises ValueError if the ablation is too small.
    """
    r_abl = float(ablation_diameter) / 2.0
    r_les = float(lesion_diameter) / 2.0
    if r_abl < r_les:
        raise ValueError(f"Ablation radius {r_abl} mm < lesion radius {r_les} mm.")
    return r_abl - r_les


def plot_max_tre_geometry(path=None):
    """2D sketch of ablation vs lesion spheres with the maxTRE budget; saves results/max_tre.png."""
    path = os.path.join(RESULTS_DIR, "max_tre.png") if path is None else path
    max_tre = compute_max_tre()
    fig = Figure(figsize=(7.5, 5.2), layout="constrained")
    ax = fig.add_subplot(1, 1, 1)
    # lesion centred at origin; tip displaced by maxTRE along +x (worst-case offset)
    tip = np.array([max_tre, 0.0])
    lesion = np.array([0.0, 0.0])
    t = np.linspace(0, 2 * np.pi, 400)
    ax.plot(lesion[0] + LESION_RADIUS_MM * np.cos(t), lesion[1] + LESION_RADIUS_MM * np.sin(t),
            color="tab:red", lw=2, label=f"lesion  Ø {LESION_DIAMETER_MM:.0f} mm")
    ax.plot(tip[0] + ABLATION_RADIUS_MM * np.cos(t), tip[1] + ABLATION_RADIUS_MM * np.sin(t),
            color="tab:blue", lw=2, label=f"ablation  Ø {ABLATION_DIAMETER_MM:.0f} mm")
    ax.plot(lesion[0], lesion[1], "o", color="tab:red", ms=7)
    ax.plot(tip[0], tip[1], "o", color="tab:blue", ms=7)
    ax.annotate("", xy=tip, xytext=lesion,
                arrowprops=dict(arrowstyle="<->", color="k", lw=1.4))
    ax.text(max_tre / 2, 1.2, f"maxTRE = {max_tre:.1f} mm", ha="center", fontsize=10)
    ax.set_aspect("equal")
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    ax.set_title("Maximum targeting error for full lesion coverage")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_xlim(-8, 12)
    ax.set_ylim(-8, 8)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150)
    return path


def run_max_tre_analysis(save=True, verbose=True, make_figures=True):
    """Compute maxTRE, write results/max_tre_results.txt (+ figure).  Returns True on success."""
    max_tre = compute_max_tre()
    checks = {
        "ablation diameter is 12 mm": abs(ABLATION_DIAMETER_MM - 12.0) < 1e-15,
        "lesion diameter is 6 mm": abs(LESION_DIAMETER_MM - 6.0) < 1e-15,
        "maxTRE = R_abl - R_les = 3 mm": abs(max_tre - 3.0) < 1e-15,
    }
    passed = all(checks.values())
    lines = [
        "MAXIMUM TARGETING ERROR", "=" * 24,
        f"Ablation sphere diameter : {ABLATION_DIAMETER_MM:.1f} mm  (radius R_abl = {ABLATION_RADIUS_MM:.1f} mm)",
        f"Lesion sphere diameter   : {LESION_DIAMETER_MM:.1f} mm  (radius R_les = {LESION_RADIUS_MM:.1f} mm)",
        "",
        "For the ablation sphere (centre = needle tip) to contain the entire lesion sphere",
        "(centre = intended target) under a tip offset e, we need R_abl >= R_les + |e|.",
        "The largest tolerable |e| is therefore",
        f"    maxTRE = R_abl - R_les = {ABLATION_RADIUS_MM:.1f} - {LESION_RADIUS_MM:.1f} = {max_tre:.1f} mm.",
        "",
        "Assumption: both volumes are spheres; the worst-case miss is a pure translation of the",
        "tip away from the lesion centre (orientation of the needle does not change the spherical",
        "ablation volume).",
        "",
        f"RESULT: maxTRE = {max_tre:.1f} mm",
        "",
        "Checks:",
    ]
    for label, ok in checks.items():
        lines.append(f"  [{'PASS' if ok else 'FAIL'}] {label}")
    lines.append(f"OVERALL: {'PASS' if passed else 'FAIL'}")

    if make_figures:
        fig_path = plot_max_tre_geometry()
        lines += ["", f"Figure: {os.path.relpath(fig_path)}"]

    text = "\n".join(lines)
    if verbose:
        print(text)
    if save:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        with open(os.path.join(RESULTS_DIR, "max_tre_results.txt"), "w", encoding="utf-8") as f:
            f.write(text + "\n")
    return passed


if __name__ == "__main__":
    run_max_tre_analysis()
