"""
phantom_workflow.py -- Phantom targeting workflow (assignment "TARGETING PHANTOM TEST", p.5-6).

Setup: Sun Nuclear Model 053L prostate phantom; F_rob and F_MRI coincide at the ideal home
configuration.  Three lesion targets in F_rob (= F_MRI) [mm]:
    T1 = (-10, -50, 55),  T2 = (10, -60, 55),  T3 = (10, -55, 40).

For each target:
  1. inverse kinematics -> (d, theta, s)
  2. predict M1,M2,M3 in MRI after the joints move
  3. visualize home + inserted configurations

Marker-motion model (documented choice)
---------------------------------------
The assignment states M1–M3 are "fixed in F_rob", yet also asks for their positions "after
the robot joints have moved".  We treat F_rob as the fixed mount frame used by kinematics.py
(tip = FK(d,theta,s) in that frame) and model the physical markers as mounted on the
translation/rotation carriage: they follow
    F_MRI_from_carriage = F_translation(d) @ F_rotation(theta)
    markers_MRI         = F_MRI_from_carriage @ MARKERS_ROB
Insertion s moves only the needle (and M4), not M1–M3.  When (d,theta) = (0,0) the predicted
markers equal MARKERS_ROB, recovering the "fixed in F_rob" home reading.

Verification narrative (what a real experiment would do next): acquire a frequency-encoded
marker scan, confirm M1–M3 match the prediction within localization tolerance, insert the
needle to s, then acquire a cross-sectional image to confirm the tip reached the lesion.

Importing this module has no side effects.
"""

import os

import numpy as np
from matplotlib.figure import Figure

from kinematics import (F_rotation, F_translation, SHAFT_RADIUS, check_joint_limits,
                        forward_kinematics, inverse_kinematics, needle_axis)
from registration import MARKERS_ROB, transform_point
from workspace import (PROSTATE_RADIUS, RECTUM_WALL_THICKNESS, compute_analytical_workspace_limits,
                       default_prostate_center)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

TARGETS = {
    "T1": np.array([-10.0, -50.0, 55.0]),
    "T2": np.array([10.0, -60.0, 55.0]),
    "T3": np.array([10.0, -55.0, 40.0]),
}


# --------------------------------------------------------------------------- #
# Predictions
# --------------------------------------------------------------------------- #
def predict_markers_after_motion(d, theta):
    """
    Predicted M1,M2,M3 in F_MRI [mm] after translation d [mm] and rotation theta [deg],
    with F_MRI = F_rob at home.  Returns (3,3) rows.
    """
    F_MRI_from_carriage = F_translation(d) @ F_rotation(theta)
    return transform_point(F_MRI_from_carriage, MARKERS_ROB)


def plan_target(name, p_rob, limits=None):
    """
    Inverse-kinematics plan for one target.  Returns dict with joints, FK check, markers,
    axis, and joint-limit status.
    """
    limits = compute_analytical_workspace_limits() if limits is None else limits
    joints = inverse_kinematics(p_rob)
    d, theta, s = joints
    tip = forward_kinematics(d, theta, s)
    markers = predict_markers_after_motion(d, theta)
    origin, direction = needle_axis(d, theta)
    ok, violations = check_joint_limits(joints, limits)
    return {
        "name": name,
        "target": np.asarray(p_rob, dtype=float),
        "joints": joints,
        "tip": tip,
        "fk_error_mm": float(np.linalg.norm(tip - p_rob)),
        "markers_MRI": markers,
        "needle_origin": origin,
        "needle_direction": direction,
        "within_limits": ok,
        "limit_violations": violations,
    }


def plan_all_targets():
    """Plans for T1,T2,T3.  Returns list of plan dicts."""
    limits = compute_analytical_workspace_limits()
    return [plan_target(name, p, limits) for name, p in TARGETS.items()]


# --------------------------------------------------------------------------- #
# Visualization helpers
# --------------------------------------------------------------------------- #
def _sphere_mesh(center, radius, n_u=20, n_v=12):
    u = np.linspace(0, 2 * np.pi, n_u)
    v = np.linspace(0, np.pi, n_v)
    x = center[0] + radius * np.outer(np.cos(u), np.sin(v))
    y = center[1] + radius * np.outer(np.sin(u), np.sin(v))
    z = center[2] + radius * np.outer(np.ones_like(u), np.cos(v))
    return x, y, z


def _draw_shaft(ax, z_min, z_max, radius=SHAFT_RADIUS, color="0.6", alpha=0.25):
    z = np.linspace(z_min, z_max, 12)
    theta = np.linspace(0, 2 * np.pi, 24)
    theta_g, z_g = np.meshgrid(theta, z)
    x = radius * np.cos(theta_g)
    y = radius * np.sin(theta_g)
    ax.plot_surface(x, y, z_g, color=color, alpha=alpha, linewidth=0, antialiased=True)


def _draw_scene(ax, plan=None, title=""):
    """Home scene, or a single inserted-needle plan if `plan` is given."""
    center = default_prostate_center()
    # prostate
    xs, ys, zs = _sphere_mesh(center, PROSTATE_RADIUS)
    ax.plot_surface(xs, ys, zs, color="tab:pink", alpha=0.25, linewidth=0)
    # rectal wall hint (cylinder of radius shaft+wall)
    _draw_shaft(ax, -20, 100, radius=SHAFT_RADIUS, color="0.55", alpha=0.15)
    _draw_shaft(ax, -20, 100, radius=SHAFT_RADIUS + RECTUM_WALL_THICKNESS, color="wheat", alpha=0.12)

    if plan is None:
        d = theta = s = 0.0
        tip = np.zeros(3)
        markers = MARKERS_ROB.copy()
        origin, direction = needle_axis(0.0, 0.0)
        targets = list(TARGETS.values())
        ax.set_title(title or "Home configuration")
    else:
        d, theta, s = plan["joints"]
        tip = plan["tip"]
        markers = plan["markers_MRI"]
        origin, direction = plan["needle_origin"], plan["needle_direction"]
        targets = [plan["target"]]
        ax.set_title(title or f"{plan['name']}  d={d:.1f} mm, θ={theta:.1f}°, s={s:.1f} mm")

    # needle
    needle_end = origin + max(s, 1.0) * direction
    ax.plot([origin[0], needle_end[0]], [origin[1], needle_end[1]], [origin[2], needle_end[2]],
            color="tab:blue", lw=2.5, label="needle")
    ax.scatter(*tip, color="tab:blue", s=40, label="tip")
    # markers
    ax.scatter(markers[:, 0], markers[:, 1], markers[:, 2], color="k", s=35, marker="^", label="M1–M3")
    for i, m in enumerate(markers):
        ax.text(m[0], m[1], m[2], f"  M{i+1}", fontsize=7)
    # targets
    tarr = np.asarray(targets)
    ax.scatter(tarr[:, 0], tarr[:, 1], tarr[:, 2], color="tab:red", s=50, marker="*", label="target(s)")
    for name, p in TARGETS.items():
        if plan is None or name == plan["name"]:
            ax.text(p[0], p[1], p[2], f"  {name}", fontsize=8, color="tab:red")

    ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]"); ax.set_zlabel("z [mm]")
    ax.legend(fontsize=7, loc="upper left")
    ax.view_init(elev=18, azim=-60)
    # comparable aspect
    all_pts = np.vstack([markers, tarr, tip.reshape(1, 3), center.reshape(1, 3)])
    spans = np.ptp(all_pts, axis=0)
    ax.set_box_aspect(np.maximum(spans, 20.0))


def plot_phantom_configurations(plans, path=None):
    """2x2 figure: home + three targeted insertions."""
    path = os.path.join(RESULTS_DIR, "phantom_workflow_3d.png") if path is None else path
    fig = Figure(figsize=(12, 10), layout="constrained")
    ax0 = fig.add_subplot(2, 2, 1, projection="3d")
    _draw_scene(ax0, None, "Home (d=θ=s=0)")
    for i, plan in enumerate(plans):
        ax = fig.add_subplot(2, 2, i + 2, projection="3d")
        _draw_scene(ax, plan)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=140)
    return path


def plot_phantom_overlay(plans, path=None):
    """Single 3D view with all three needle configurations overlaid."""
    path = os.path.join(RESULTS_DIR, "phantom_workflow_overlay.png") if path is None else path
    fig = Figure(figsize=(8.5, 7), layout="constrained")
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    center = default_prostate_center()
    xs, ys, zs = _sphere_mesh(center, PROSTATE_RADIUS)
    ax.plot_surface(xs, ys, zs, color="tab:pink", alpha=0.2, linewidth=0)
    _draw_shaft(ax, -20, 100, radius=SHAFT_RADIUS, color="0.55", alpha=0.12)
    colors = ("tab:blue", "tab:orange", "tab:green")
    for plan, color in zip(plans, colors):
        d, theta, s = plan["joints"]
        origin, direction = plan["needle_origin"], plan["needle_direction"]
        end = origin + s * direction
        ax.plot([origin[0], end[0]], [origin[1], end[1]], [origin[2], end[2]],
                color=color, lw=2.2, label=f"{plan['name']} needle")
        ax.scatter(*plan["target"], color=color, s=60, marker="*")
        ax.scatter(plan["markers_MRI"][:, 0], plan["markers_MRI"][:, 1], plan["markers_MRI"][:, 2],
                   color=color, s=25, marker="^", alpha=0.8)
    ax.scatter(*MARKERS_ROB.T, color="k", s=40, marker="o", label="M1–M3 at home")
    ax.set_xlabel("x [mm]"); ax.set_ylabel("y [mm]"); ax.set_zlabel("z [mm]")
    ax.set_title("All three targeting configurations")
    ax.legend(fontsize=8, loc="upper left")
    ax.view_init(elev=18, azim=-60)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=140)
    return path


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def run_phantom_workflow(save=True, verbose=True, make_figures=True):
    """Plan T1–T3, write results/phantom_workflow_results.txt and figures.  Returns True if all OK."""
    plans = plan_all_targets()
    checks = {}
    for plan in plans:
        name = plan["name"]
        checks[f"{name}: FK(IK(target)) error < 1e-9 mm"] = plan["fk_error_mm"] < 1e-9
        checks[f"{name}: joints within workspace limits"] = plan["within_limits"]
        checks[f"{name}: predicted markers are finite"] = np.all(np.isfinite(plan["markers_MRI"]))

    lines = [
        "PHANTOM TARGETING WORKFLOW", "=" * 27,
        "Frames coincide at home: F_rob = F_MRI.",
        "Marker model: M1–M3 ride the translation/rotation carriage;",
        "  markers_MRI = F_translation(d) @ F_rotation(theta) @ MARKERS_ROB  (insertion ignored).",
        "",
    ]
    for plan in plans:
        d, theta, s = plan["joints"]
        m = plan["markers_MRI"]
        lines += [
            f"{plan['name']}  target = {np.round(plan['target'], 3)} mm",
            f"  IK joints : d = {d:.4f} mm,  theta = {theta:.4f} deg,  s = {s:.4f} mm",
            f"  FK tip    : {np.round(plan['tip'], 6)} mm   (|FK - target| = {plan['fk_error_mm']:.3e} mm)",
            f"  within workspace limits : {plan['within_limits']}"
            + (f"  violations={plan['limit_violations']}" if plan["limit_violations"] else ""),
            "  predicted markers in MRI after motion [mm]:",
            f"    M1 {np.round(m[0], 4)}",
            f"    M2 {np.round(m[1], 4)}",
            f"    M3 {np.round(m[2], 4)}",
            "",
        ]

    lines += [
        "Verification narrative:",
        "  1. At home, frequency-encode M1–M3; they should match MARKERS_ROB (Case-1 style).",
        "  2. Command (d, theta) for the chosen target; re-acquire markers and compare to the",
        "     predicted carriage positions above (tolerance ≈ marker localization uncertainty).",
        "  3. Insert to s; acquire a prostate cross-section and confirm the needle tip reaches",
        "     the lesion (within maxTRE = 3 mm for a 6 mm lesion / 12 mm ablation).",
        "  4. The 3D figures show home and the three inserted configurations for visual inspection.",
        "",
        "Checks:",
    ]
    passed = all(checks.values())
    for label, ok in checks.items():
        lines.append(f"  [{'PASS' if ok else 'FAIL'}] {label}")
    lines.append(f"OVERALL: {'PASS' if passed else 'FAIL'}")

    if make_figures:
        p1 = plot_phantom_configurations(plans)
        p2 = plot_phantom_overlay(plans)
        lines += ["", "Figures:", f"  {os.path.relpath(p1)}", f"  {os.path.relpath(p2)}"]

    text = "\n".join(lines)
    if verbose:
        print(text)
    if save:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        with open(os.path.join(RESULTS_DIR, "phantom_workflow_results.txt"), "w", encoding="utf-8") as f:
            f.write(text + "\n")
    return passed


if __name__ == "__main__":
    run_phantom_workflow()
