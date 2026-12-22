"""
workspace.py -- Part 2: workspace analysis (required joint ranges to reach the largest prostate).

Model (assignment p.2): spherical prostate of radius R = 30 mm, uniform rectal wall of 10 mm,
needle angle alpha = 45 deg.  Robot shaft diameter 30 mm (from the end-effector diagram).

Frames: everything is in the robot frame F_rob at home (d = theta = s = 0).

Prostate position (ASSUMPTIONS, see REPORT_NOTES.md):
    * The prostate is adjacent to the outer rectal wall (surface touching the wall), so the
      centre lies at distance  rho_c = shaft radius + wall + R = 15 + 10 + 30 = 55 mm
      from the shaft axis, straight "below" the robot (-y):  centre x = 0, y = -55.
      (The phantom targets of the assignment have y ~ -55, which supports this.)
    * The axial (z) position of the centre is not given.  The default puts it on the home
      needle line (theta = 0, d = 0):  z_c = rho_c / tan(alpha) = 55 mm.  The required
      translation TRAVEL does not depend on z_c; the limits simply shift with z_c.

Closed-form joint ranges (derivation in REPORT_NOTES.md).  With IK  s = rho/sin(a),
theta = atan2(x, -y), d = z - rho/tan(a)  and rho = hypot(x, y):
    insertion   s     in [ (rho_c - R)/sin(a) ,  (rho_c + R)/sin(a) ]
    rotation    theta in  theta_c +/- asin(R / rho_c)          (tangent lines from the axis)
    translation d     in  z_c - rho_c/tan(a)  +/-  R / sin(a)

Importing this module has no side effects (no printing, no files, no figures).
"""

import os

import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Arc, Circle, Rectangle

from kinematics import (JOINT_NAMES, NEEDLE_ANGLE_DEG, SHAFT_RADIUS, check_joint_limits,
                        forward_kinematics, inverse_kinematics, needle_axis, wrap_angle_deg)

# --------------------------------------------------------------------------- #
# Assignment constants (mm / deg)
# --------------------------------------------------------------------------- #
PROSTATE_RADIUS = 30.0
RECTUM_WALL_THICKNESS = 10.0
# distance from the shaft axis to the prostate centre: shaft radius + wall + prostate radius
PROSTATE_CENTER_DISTANCE = SHAFT_RADIUS + RECTUM_WALL_THICKNESS + PROSTATE_RADIUS

GRID_SPACING = 1.0           # mm, regular sampling grid
SURFACE_POINTS = 2000        # points on the prostate surface (Fibonacci lattice)
LIMIT_TOL = 1e-6             # tolerance for "inside the analytical limits" [mm or deg]
RECON_TOL_MM = 1e-6          # FK reconstruction tolerance [mm]
PLOT_POINTS = 3000           # sampled points drawn in the 3D figure
PLOT_SEED = 330

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #
def default_prostate_center(alpha=NEEDLE_ANGLE_DEG):
    """
    Assumed prostate centre in F_rob [mm]: (0, -(15 + 10 + 30), z_c) with z_c on the home needle line,
    z_c = rho_c / tan(alpha)  (= 55 mm for alpha = 45 deg).
    """
    return np.array([0.0, -PROSTATE_CENTER_DISTANCE, PROSTATE_CENTER_DISTANCE / np.tan(np.radians(alpha))])


def generate_prostate_points(center, radius, spacing=GRID_SPACING):
    """
    Regular 3D grid (spacing mm) of the cube around the sphere, keeping points with
    (x-cx)^2 + (y-cy)^2 + (z-cz)^2 <= R^2.  The grid is aligned to the centre.  Returns (N,3) mm.
    """
    center = np.asarray(center, dtype=float)
    n = int(np.floor(radius / spacing))
    offsets = np.arange(-n, n + 1) * spacing
    ox, oy, oz = np.meshgrid(offsets, offsets, offsets, indexing="ij")
    offs = np.column_stack([ox.ravel(), oy.ravel(), oz.ravel()])
    inside = np.sum(offs ** 2, axis=1) <= radius ** 2 * (1.0 + 1e-12)   # tiny slack keeps boundary points
    return center + offs[inside]


def generate_prostate_surface(center, radius, n_points=SURFACE_POINTS):
    """n_points quasi-uniform points ON the sphere surface (Fibonacci lattice).  Returns (N,3) mm."""
    center = np.asarray(center, dtype=float)
    k = np.arange(n_points) + 0.5
    polar = np.arccos(1.0 - 2.0 * k / n_points)
    azimuth = np.pi * (1.0 + 5.0 ** 0.5) * k
    unit = np.column_stack([np.sin(polar) * np.cos(azimuth), np.sin(polar) * np.sin(azimuth), np.cos(polar)])
    return center + radius * unit


# --------------------------------------------------------------------------- #
# Analytical limits
# --------------------------------------------------------------------------- #
def compute_analytical_workspace_limits(center=None, radius=PROSTATE_RADIUS, alpha=NEEDLE_ANGLE_DEG):
    """
    Closed-form joint ranges needed to reach every point of the sphere (center, radius).

    Inputs : center (3,) mm in F_rob (default: default_prostate_center), radius mm, alpha deg.
    Output : dict
        "d", "theta", "s" : (min, max) tuples  [mm, deg, mm]  <- usable with check_joint_limits
        "d_travel", "theta_range", "s_travel" : max - min     (range needed to cover the sphere)
        "d_stroke_from_home", "theta_stroke_from_home", "s_stroke_from_home" : extent of the interval
              swept by a joint that starts at its home value 0 (interval extended to include 0)
        "rho_center", "theta_center", "s_entry" (insertion at which the tip first touches the prostate)
    Requires the sphere not to contain the shaft axis (rho_c > R).
    """
    center = default_prostate_center(alpha) if center is None else np.asarray(center, dtype=float)
    cx, cy, cz = center
    rho_c = float(np.hypot(cx, cy))                       # centre distance from the shaft axis
    if rho_c <= radius:
        raise ValueError("Sphere contains the shaft axis: rotation range would be a full circle.")
    a = np.radians(alpha)

    # insertion: s = rho / sin(a), and rho ranges over [rho_c - R, rho_c + R]
    s_min, s_max = (rho_c - radius) / np.sin(a), (rho_c + radius) / np.sin(a)
    # rotation: theta = atan2(x, -y); the sphere projects to a disc of radius R at distance rho_c
    theta_c = float(np.degrees(np.arctan2(cx, -cy)))
    theta_half = float(np.degrees(np.arcsin(radius / rho_c)))
    # translation: d = z - rho/tan(a); extrema of a linear form + norm over the sphere -> +/- R / sin(a)
    d_center = cz - rho_c / np.tan(a)
    d_min, d_max = d_center - radius / np.sin(a), d_center + radius / np.sin(a)

    def stroke(lo, hi):
        return max(hi, 0.0) - min(lo, 0.0)

    return {
        "d": (float(d_min), float(d_max)),
        "theta": (theta_c - theta_half, theta_c + theta_half),
        "s": (float(s_min), float(s_max)),
        "d_travel": float(d_max - d_min),
        "theta_range": 2.0 * theta_half,
        "s_travel": float(s_max - s_min),
        "d_stroke_from_home": float(stroke(d_min, d_max)),
        "theta_stroke_from_home": float(stroke(theta_c - theta_half, theta_c + theta_half)),
        "s_stroke_from_home": float(stroke(s_min, s_max)),
        "rho_center": rho_c,
        "theta_center": theta_c,
        "s_entry": float(s_min),
    }


def compute_extremal_points(center=None, radius=PROSTATE_RADIUS, alpha=NEEDLE_ANGLE_DEG):
    """
    Points on the sphere surface where each joint attains its analytical extremum (F_rob, mm).
    Returns dict name -> (3,) array with keys s_min, s_max, theta_min, theta_max, d_min, d_max.
        s_min/s_max   : nearest / farthest point from the axis (in the plane z = z_c)
        theta_min/max : tangent points of the lines from the axis to the sphere (plane z = z_c)
        d_max / d_min : points of tangency with the planes z - rho/tan(a) = const, at
                        z = z_c +/- R sin(a), radial distance rho_c -/+ R cos(a)
    """
    center = default_prostate_center(alpha) if center is None else np.asarray(center, dtype=float)
    cx, cy, cz = center
    rho_c = float(np.hypot(cx, cy))
    a = np.radians(alpha)
    unit_c = np.array([cx, cy]) / rho_c                        # radial unit vector toward the centre

    def at(rho, z):
        return np.array([unit_c[0] * rho, unit_c[1] * rho, z])

    theta_c = np.arctan2(cx, -cy)
    delta = np.arcsin(radius / rho_c)
    tangent_len = np.sqrt(rho_c ** 2 - radius ** 2)

    def tangent(theta):
        return np.array([tangent_len * np.sin(theta), -tangent_len * np.cos(theta), cz])

    return {
        "s_min": at(rho_c - radius, cz),
        "s_max": at(rho_c + radius, cz),
        "theta_min": tangent(theta_c - delta),
        "theta_max": tangent(theta_c + delta),
        "d_max": at(rho_c - radius * np.cos(a), cz + radius * np.sin(a)),
        "d_min": at(rho_c + radius * np.cos(a), cz - radius * np.sin(a)),
    }


# --------------------------------------------------------------------------- #
# Numerical verification
# --------------------------------------------------------------------------- #
def _solve_joints(points, alpha=NEEDLE_ANGLE_DEG):
    """Inverse kinematics for every point -> (N,3) array of (d, theta, s) using kinematics.py."""
    return np.array([inverse_kinematics(p, alpha) for p in points])


def compute_numerical_workspace_limits(points, alpha=NEEDLE_ANGLE_DEG, joints=None):
    """
    Solve IK for each sampled point and report the observed joint min/max.

    theta is unwrapped around the mean direction of the points, so the +/-180 deg cut cannot
    split the range.  Returns dict with "d", "theta", "s" (min, max) and "joints" (N,3) array.
    """
    points = np.asarray(points, dtype=float)
    joints = _solve_joints(points, alpha) if joints is None else np.asarray(joints, dtype=float)
    theta_ref = np.degrees(np.arctan2(points[:, 0].mean(), -points[:, 1].mean()))
    theta = theta_ref + wrap_angle_deg(joints[:, 1] - theta_ref)
    unwrapped = joints.copy()
    unwrapped[:, 1] = theta
    return {"d": (float(unwrapped[:, 0].min()), float(unwrapped[:, 0].max())),
            "theta": (float(theta.min()), float(theta.max())),
            "s": (float(unwrapped[:, 2].min()), float(unwrapped[:, 2].max())),
            "joints": joints}


def verify_workspace_coverage(points, limits, joints=None, alpha=NEEDLE_ANGLE_DEG):
    """
    For each point: IK -> within `limits`? -> FK reconstructs the point?

    Returns dict: n_points, n_reachable, n_unreachable, coverage_percent, reachable_mask,
    reconstruction_errors (N,), max_reconstruction_error, mean_reconstruction_error,
    unreachable_points (M,3).  A point is reachable if it lies inside the limits (tolerance
    LIMIT_TOL) and FK reproduces it within RECON_TOL_MM.
    """
    points = np.asarray(points, dtype=float)
    joints = _solve_joints(points, alpha) if joints is None else np.asarray(joints, dtype=float)
    errors = np.empty(len(points))
    within = np.empty(len(points), dtype=bool)
    for i, (p, j) in enumerate(zip(points, joints)):
        errors[i] = np.linalg.norm(forward_kinematics(j[0], j[1], j[2], alpha) - p)
        within[i] = check_joint_limits(j, limits, tol=LIMIT_TOL)[0]
    reachable = within & (errors <= RECON_TOL_MM)
    n_reach = int(reachable.sum())
    return {"n_points": len(points), "n_reachable": n_reach, "n_unreachable": len(points) - n_reach,
            "coverage_percent": 100.0 * n_reach / len(points), "reachable_mask": reachable,
            "reconstruction_errors": errors, "max_reconstruction_error": float(errors.max()),
            "mean_reconstruction_error": float(errors.mean()), "unreachable_points": points[~reachable]}


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def _extremal_needles(extremes, alpha=NEEDLE_ANGLE_DEG):
    """For plotting: (label, exit point, tip, (d, theta, s)) for the d/s extremal configurations (theta = 0 plane)."""
    items = []
    for key in ("s_min", "s_max", "d_min", "d_max"):
        tip = extremes[key]
        d, theta, s = inverse_kinematics(tip, alpha)
        items.append((key, np.array([0.0, 0.0, d]), tip, (d, theta, s)))
    return items


def plot_workspace_cross_section(limits=None, center=None, path=None):
    """
    Two-panel figure saved to results/workspace_cross_section.png (returns the path):
      left : yz plane (x = 0, the needle plane at theta = 0): shaft, rectal wall, prostate,
             needle at the insertion and translation extrema, alpha, distances.
      right: plane z = z_c seen along z: shaft, wall, prostate and the tangent lines that
             set the rotation range.
    """
    center = default_prostate_center() if center is None else np.asarray(center, dtype=float)
    limits = compute_analytical_workspace_limits(center) if limits is None else limits
    extremes = compute_extremal_points(center)
    cx, cy, cz = center
    rho_c = limits["rho_center"]
    alpha = NEEDLE_ANGLE_DEG
    path = os.path.join(RESULTS_DIR, "workspace_cross_section.png") if path is None else path

    fig = Figure(figsize=(17, 8.2), layout="constrained")
    ax = fig.add_subplot(1, 2, 1)

    z_lo, z_hi = limits["d"][0] - 12.0, cz + PROSTATE_RADIUS + 38.0
    ax.add_patch(Rectangle((z_lo, -SHAFT_RADIUS), z_hi - z_lo, 2 * SHAFT_RADIUS, fc="#e8a0a0", ec="darkred",
                           label=f"Robot shaft (radius {SHAFT_RADIUS:.0f} mm)"))
    for sign in (-1, 1):
        ax.add_patch(Rectangle((z_lo, sign * SHAFT_RADIUS if sign > 0 else -SHAFT_RADIUS - RECTUM_WALL_THICKNESS),
                               z_hi - z_lo, RECTUM_WALL_THICKNESS, fc="#f5c542", ec="goldenrod", alpha=0.8,
                               label=f"Rectal wall ({RECTUM_WALL_THICKNESS:.0f} mm)" if sign < 0 else None))
    ax.add_patch(Circle((cz, cy), PROSTATE_RADIUS, fc="#cfe5fa", ec="steelblue", alpha=0.85,
                        label=f"Prostate sphere (R = {PROSTATE_RADIUS:.0f} mm)"))
    ax.plot(cz, cy, "k+", ms=10)

    colors = {"s_min": "tab:green", "s_max": "tab:purple", "d_min": "tab:blue", "d_max": "tab:orange"}
    names = {"s_min": "min insertion", "s_max": "max insertion", "d_min": "min translation", "d_max": "max translation"}
    for key, origin, tip, (d, _, s) in _extremal_needles(extremes):
        ax.plot([origin[2], tip[2]], [origin[1], tip[1]], "-", color=colors[key], lw=2,
                label=f"{names[key]}: d = {d:.1f} mm, s = {s:.1f} mm")
        ax.plot(tip[2], tip[1], "o", color=colors[key])
        ax.plot(origin[2], 0, "s", color=colors[key], ms=5)
    home_origin, home_dir = needle_axis(0.0, 0.0)
    ax.plot([0, 55 * home_dir[2] * 1.5], [0, 55 * home_dir[1] * 1.5], ":", color="gray", lw=1.5,
            label="Home needle line (d = 0, theta = 0)")

    # Frob axes
    ax.annotate("", xy=(30, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="->", lw=2))
    ax.annotate("", xy=(0, 28), xytext=(0, 0), arrowprops=dict(arrowstyle="->", lw=2))
    ax.text(31, 2, "z", fontsize=12, weight="bold")
    ax.text(2, 29, "y", fontsize=12, weight="bold")
    ax.text(-2, -6, "Ctr / F_rob", ha="right", fontsize=9)

    # alpha arc at the d_max exit
    d_max = limits["d"][1]
    ax.add_patch(Arc((d_max, 0), 30, 30, theta1=-alpha, theta2=0, color="k"))
    ax.text(d_max + 17, -7, "alpha = 45°", fontsize=9)

    # distance chain (vertical dimension line to the right of the prostate): 15 + 10 + 30 = rho_c
    xd = cz + PROSTATE_RADIUS + 14
    for y0, y1, label in [(0, -SHAFT_RADIUS, f"{SHAFT_RADIUS:.0f} mm\nshaft radius"),
                          (-SHAFT_RADIUS, -SHAFT_RADIUS - RECTUM_WALL_THICKNESS, f"{RECTUM_WALL_THICKNESS:.0f} mm wall"),
                          (-SHAFT_RADIUS - RECTUM_WALL_THICKNESS, cy, f"{PROSTATE_RADIUS:.0f} mm\nprostate radius")]:
        ax.annotate("", xy=(xd, y1), xytext=(xd, y0), arrowprops=dict(arrowstyle="<->", color="k"))
        ax.text(xd + 2, 0.5 * (y0 + y1), label, ha="left", va="center", fontsize=8.5)
    ax.annotate("", xy=(xd + 40, cy), xytext=(xd + 40, 0), arrowprops=dict(arrowstyle="<->", color="darkred", lw=1.5))
    ax.text(xd + 42, cy / 2, f"rho_c = {rho_c:.0f} mm\n(axis to prostate\ncentre)", ha="left", va="center",
            fontsize=8.5, color="darkred")

    ax.set_xlim(z_lo - 5, xd + 75)
    ax.set_ylim(cy - PROSTATE_RADIUS - 12, 40)
    ax.set_aspect("equal")
    ax.set_xlabel("z [mm] (shaft axis)")
    ax.set_ylabel("y [mm]")
    ax.set_title("Cross-section in the needle plane (x = 0, theta = 0)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=8, framealpha=0.95, ncol=2)
    ax.grid(alpha=0.25)

    # right panel: plane z = z_c, rotation range
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.add_patch(Circle((0, 0), SHAFT_RADIUS + RECTUM_WALL_THICKNESS, fc="#f5c542", ec="goldenrod", alpha=0.8,
                         label="Rectal wall (outer radius 25 mm)"))
    ax2.add_patch(Circle((0, 0), SHAFT_RADIUS, fc="#e8a0a0", ec="darkred", label="Robot shaft (radius 15 mm)"))
    ax2.add_patch(Circle((cx, cy), PROSTATE_RADIUS, fc="#cfe5fa", ec="steelblue", alpha=0.85,
                         label="Prostate section (R = 30 mm)"))
    th_lo, th_hi = limits["theta"]
    for key, th in (("theta_min", th_lo), ("theta_max", th_hi)):
        p = extremes[key]
        ax2.plot([0, p[0]], [0, p[1]], "-", color="tab:red", lw=2, label=f"needle plane at theta = {th:+.2f}°")
        ax2.plot(p[0], p[1], "o", color="tab:red")
    ax2.plot([0, 0], [0, cy], "--", color="gray", label="theta = 0")
    ax2.add_patch(Arc((0, 0), 70, 70, theta1=-90 + th_lo, theta2=-90 + th_hi, color="k", lw=1.5))
    ax2.text(0, -40, f"theta range = {limits['theta_range']:.2f}°", ha="center", fontsize=10)
    ax2.annotate("", xy=(cx - PROSTATE_RADIUS - 8, cy), xytext=(cx - PROSTATE_RADIUS - 8, 0),
                 arrowprops=dict(arrowstyle="<->", color="k"))
    ax2.text(cx - PROSTATE_RADIUS - 10, cy / 2, f"rho_c = {rho_c:.0f} mm", ha="right", va="center", fontsize=9)
    ax2.annotate("", xy=(30, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="->", lw=2))
    ax2.annotate("", xy=(0, 30), xytext=(0, 0), arrowprops=dict(arrowstyle="->", lw=2))
    ax2.text(31, 2, "x", fontsize=12, weight="bold")
    ax2.text(2, 31, "y", fontsize=12, weight="bold")
    ax2.set_xlim(-60, 60)
    ax2.set_ylim(cy - PROSTATE_RADIUS - 12, 45)
    ax2.set_aspect("equal")
    ax2.set_xlabel("x [mm]")
    ax2.set_ylabel("y [mm]")
    ax2.set_title("Section z = z_c seen along the shaft: rotation range\n(tangent lines; theta positive about +z)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=8, framealpha=0.95, ncol=2)
    ax2.grid(alpha=0.25)

    fig.suptitle("Workspace: spherical prostate (R = 30 mm), rectal wall 10 mm, needle angle 45°", fontsize=13)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150)
    return path


def plot_workspace_3d(points=None, reachable_mask=None, limits=None, center=None, path=None):
    """
    3D figure saved to results/workspace_3d.png (returns the path): shaft, rectal-wall cylinder, prostate
    sphere, sampled target points (green = reachable, red = unreachable), the F_rob axes, and the needle
    at the extremal joint configurations.  If `points` is None a coarse sample is generated and checked.
    """
    center = default_prostate_center() if center is None else np.asarray(center, dtype=float)
    limits = compute_analytical_workspace_limits(center) if limits is None else limits
    extremes = compute_extremal_points(center)
    path = os.path.join(RESULTS_DIR, "workspace_3d.png") if path is None else path
    if points is None:
        points = generate_prostate_points(center, PROSTATE_RADIUS, spacing=4.0)
    points = np.asarray(points, dtype=float)
    if reachable_mask is None:
        reachable_mask = verify_workspace_coverage(points, limits)["reachable_mask"]

    fig = Figure(figsize=(10, 8.5))
    ax = fig.add_subplot(111, projection="3d")
    cz = center[2]
    z0, z1 = -30.0, cz + PROSTATE_RADIUS + 20.0

    ang = np.linspace(0, 2 * np.pi, 60)
    zz = np.linspace(z0, z1, 2)
    A, Z = np.meshgrid(ang, zz)
    ax.plot_surface(SHAFT_RADIUS * np.cos(A), SHAFT_RADIUS * np.sin(A), Z, color="#e8a0a0", alpha=0.25, linewidth=0)
    outer = SHAFT_RADIUS + RECTUM_WALL_THICKNESS
    ax.plot_wireframe(outer * np.cos(A), outer * np.sin(A), Z, color="goldenrod", alpha=0.35, linewidth=0.6,
                      rstride=1, cstride=6)
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 36), np.linspace(0, np.pi, 18))
    ax.plot_wireframe(center[0] + PROSTATE_RADIUS * np.cos(u) * np.sin(v),
                      center[1] + PROSTATE_RADIUS * np.sin(u) * np.sin(v),
                      center[2] + PROSTATE_RADIUS * np.cos(v), color="steelblue", alpha=0.25, linewidth=0.5)

    ok = np.asarray(reachable_mask, dtype=bool)
    ax.scatter(*points[ok].T, s=3, c="tab:green", alpha=0.45, label=f"reachable sample points ({ok.sum()} shown)")
    if (~ok).any():
        ax.scatter(*points[~ok].T, s=10, c="red", label=f"UNREACHABLE points ({(~ok).sum()})")

    colors = {"s_min": "tab:green", "s_max": "tab:purple", "d_min": "tab:blue", "d_max": "tab:orange"}
    for key, origin, tip, (d, _, s) in _extremal_needles(extremes):
        ax.plot([origin[0], tip[0]], [origin[1], tip[1]], [origin[2], tip[2]], color=colors[key], lw=2,
                label=f"needle at {key}: d = {d:.1f}, s = {s:.1f} mm")
    for key in ("theta_min", "theta_max"):
        p = extremes[key]
        d, th, s = inverse_kinematics(p)
        ax.plot([0, p[0]], [0, p[1]], [d, p[2]], color="tab:red", lw=2, label=f"needle at {key}: theta = {th:+.1f}°")

    for vec, name, col in (((40, 0, 0), "x", "r"), ((0, 40, 0), "y", "g"), ((0, 0, 40), "z", "b")):
        ax.quiver(0, 0, 0, *vec, color=col, arrow_length_ratio=0.12, linewidth=2)
        ax.text(*(1.1 * np.array(vec)), name, color=col, fontsize=12, weight="bold")
    ax.text(0, 0, -6, "F_rob (Ctr)", fontsize=8)

    x_rng, y_rng, z_rng = (-45, 45), (center[1] - PROSTATE_RADIUS - 8, 30), (z0, z1)
    ax.set_xlim(*x_rng)
    ax.set_ylim(*y_rng)
    ax.set_zlim(*z_rng)
    ax.set_box_aspect((x_rng[1] - x_rng[0], y_rng[1] - y_rng[0], z_rng[1] - z_rng[0]))   # equal axis scaling
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    ax.set_zlabel("z [mm]")
    ax.set_title("Workspace: prostate sample points and extremal needle configurations (robot frame)")
    ax.legend(loc="upper left", fontsize=7)
    ax.view_init(elev=22, azim=-62)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150)
    return path


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def run_workspace_analysis(save=True, verbose=True, make_figures=True):
    """
    Analytical limits, numerical verification, figures and report.
    Prints and saves results/workspace_results.txt, writes workspace_cross_section.png and
    workspace_3d.png.  Returns True if all sampled points are reachable and the numerical
    limits agree with the analytical ones.
    """
    center = default_prostate_center()
    limits = compute_analytical_workspace_limits(center)
    extremes = compute_extremal_points(center)

    grid = generate_prostate_points(center, PROSTATE_RADIUS, GRID_SPACING)
    surface = generate_prostate_surface(center, PROSTATE_RADIUS)
    extremal = np.array(list(extremes.values()))
    all_points = np.vstack([grid, surface, extremal])

    joints = _solve_joints(all_points)
    numeric = compute_numerical_workspace_limits(all_points, joints=joints)
    numeric_grid_only = compute_numerical_workspace_limits(grid, joints=joints[:len(grid)])
    coverage = verify_workspace_coverage(all_points, limits, joints=joints)

    # extremal points must lie on the sphere and reproduce the analytical limits through IK
    on_sphere_err = max(abs(np.linalg.norm(p - center) - PROSTATE_RADIUS) for p in extremal)
    extreme_joint_err = max(
        abs(inverse_kinematics(extremes["d_min"])[0] - limits["d"][0]),
        abs(inverse_kinematics(extremes["d_max"])[0] - limits["d"][1]),
        abs(inverse_kinematics(extremes["s_min"])[2] - limits["s"][0]),
        abs(inverse_kinematics(extremes["s_max"])[2] - limits["s"][1]),
        abs(inverse_kinematics(extremes["theta_min"])[1] - limits["theta"][0]),
        abs(inverse_kinematics(extremes["theta_max"])[1] - limits["theta"][1]))

    def gap(name):
        return max(abs(numeric[name][0] - limits[name][0]), abs(numeric[name][1] - limits[name][1]))

    limits_agree = all(gap(n) < 1e-6 for n in JOINT_NAMES)
    all_reachable = coverage["n_unreachable"] == 0
    passed = limits_agree and all_reachable and on_sphere_err < 1e-9 and extreme_joint_err < 1e-9

    L, N, G = limits, numeric, numeric_grid_only
    lines = [
        "WORKSPACE ANALYSIS", "==================", "",
        f"Prostate radius:            {PROSTATE_RADIUS:.1f} mm",
        f"Rectum wall thickness:      {RECTUM_WALL_THICKNESS:.1f} mm",
        f"Needle angle:               {NEEDLE_ANGLE_DEG:.1f} deg",
        f"Prostate centre (F_rob):    ({center[0]:.3f}, {center[1]:.3f}, {center[2]:.3f}) mm  [ASSUMED, see README/REPORT_NOTES]",
        "Relevant robot dimensions:",
        f"    shaft diameter {2 * SHAFT_RADIUS:.1f} mm (radius {SHAFT_RADIUS:.1f}), needle exits at Ctr on the shaft axis, "
        f"tip at origin at home",
        f"    axis-to-prostate-centre distance rho_c = {SHAFT_RADIUS:.0f} + {RECTUM_WALL_THICKNESS:.0f} + "
        f"{PROSTATE_RADIUS:.0f} = {L['rho_center']:.3f} mm",
        f"    nearest prostate surface is {L['rho_center'] - PROSTATE_RADIUS:.1f} mm from the axis -> first contact at s = "
        f"{L['s_entry']:.4f} mm",
        "", "Analytical joint limits (required to reach every point of the sphere):",
        f"    Translation minimum:  {L['d'][0]:10.4f} mm",
        f"    Translation maximum:  {L['d'][1]:10.4f} mm",
        f"    Translation travel:   {L['d_travel']:10.4f} mm   (stage stroke incl. home position: {L['d_stroke_from_home']:.4f} mm)",
        "",
        f"    Rotation minimum:     {L['theta'][0]:10.4f} deg",
        f"    Rotation maximum:     {L['theta'][1]:10.4f} deg",
        f"    Rotation range:       {L['theta_range']:10.4f} deg   (extent incl. home position: {L['theta_stroke_from_home']:.4f} deg)",
        "",
        f"    Insertion minimum:    {L['s'][0]:10.4f} mm",
        f"    Insertion maximum:    {L['s'][1]:10.4f} mm",
        f"    Insertion travel:     {L['s_travel']:10.4f} mm   (total from home s = 0: {L['s_stroke_from_home']:.4f} mm)",
        "", "Numerical joint limits (grid + surface + analytic extremal points):",
        f"    Translation minimum:  {N['d'][0]:10.4f} mm",
        f"    Translation maximum:  {N['d'][1]:10.4f} mm",
        f"    Rotation minimum:     {N['theta'][0]:10.4f} deg",
        f"    Rotation maximum:     {N['theta'][1]:10.4f} deg",
        f"    Insertion minimum:    {N['s'][0]:10.4f} mm",
        f"    Insertion maximum:    {N['s'][1]:10.4f} mm",
        "", "Numerical limits from the 1 mm grid ONLY (grid does not hit the tangent points):",
        f"    d     [{G['d'][0]:.4f}, {G['d'][1]:.4f}] mm   (gap to analytical: {max(abs(G['d'][0] - L['d'][0]), abs(G['d'][1] - L['d'][1])):.4f} mm)",
        f"    theta [{G['theta'][0]:.4f}, {G['theta'][1]:.4f}] deg  (gap to analytical: {max(abs(G['theta'][0] - L['theta'][0]), abs(G['theta'][1] - L['theta'][1])):.4f} deg)",
        f"    s     [{G['s'][0]:.4f}, {G['s'][1]:.4f}] mm   (gap to analytical: {max(abs(G['s'][0] - L['s'][0]), abs(G['s'][1] - L['s'][1])):.4f} mm)",
        "", "Analytical vs numerical (all samples), maximum absolute difference of the limits:",
        f"    translation {gap('d'):.3e} mm,  rotation {gap('theta'):.3e} deg,  insertion {gap('s'):.3e} mm",
        f"    extremal points lie on the sphere to {on_sphere_err:.2e} mm; IK of the extremal points reproduces the limits to {extreme_joint_err:.2e}",
        "", f"Number of grid points ({GRID_SPACING:.1f} mm spacing):   {len(grid)}",
        f"Number of surface samples:               {len(surface)}",
        f"Number of analytic extremal points:      {len(extremal)}",
        f"Number of sampled prostate points:       {coverage['n_points']}",
        f"Number of reachable points:              {coverage['n_reachable']}",
        f"Number of unreachable points:            {coverage['n_unreachable']}",
        f"Sampled coverage percentage:             {coverage['coverage_percent']:.4f} %",
        f"Maximum reconstruction error:            {coverage['max_reconstruction_error']:.3e} mm",
        f"Mean reconstruction error:               {coverage['mean_reconstruction_error']:.3e} mm",
    ]
    if coverage["n_unreachable"]:
        lines.append("Unreachable points (first 10): " + str(coverage["unreachable_points"][:10].tolist()))
    lines += ["", "Extremal sphere points (F_rob, mm) -> joints (d mm, theta deg, s mm):"]
    for name, p in extremes.items():
        d, th, s = inverse_kinematics(p)
        lines.append(f"    {name:10s} ({p[0]:9.4f}, {p[1]:9.4f}, {p[2]:9.4f}) -> d = {d:9.4f}, theta = {th:9.4f}, s = {s:9.4f}")
    lines += ["", f"Limits agree with analysis: {limits_agree};  all samples reachable: {all_reachable}",
              f"OVERALL: {'PASS' if passed else 'FAIL'}"]

    if make_figures:
        rng = np.random.default_rng(PLOT_SEED)
        pick = rng.choice(len(all_points), size=min(PLOT_POINTS, len(all_points)), replace=False)
        plot_workspace_cross_section(limits, center)
        plot_workspace_3d(all_points[pick], coverage["reachable_mask"][pick], limits, center)
        lines += ["", "Figures: results/workspace_cross_section.png, results/workspace_3d.png"]

    text = "\n".join(lines)
    if verbose:
        print(text)
    if save:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        with open(os.path.join(RESULTS_DIR, "workspace_results.txt"), "w", encoding="utf-8") as f:
            f.write(text + "\n")
    return passed


if __name__ == "__main__":
    run_workspace_analysis()
