"""
calibration.py -- M4 needle calibration (assignment section "NEEDLE CALIBRATION", p.3-4).

NOTE FOR THE TEAM: this is a separate graded section (19 pts) of the assignment, placed after
"Maximum Targeting Error".  It depends only on registration.py and kinematics.py.  It is
included because the brief asked for the M4 calibration; hand it over / drop it if the split
of work differs.

Problem: the Nitinol needle bends progressively away from its straight trajectory.  With the
robot at home and F_rob = F_MRI, we move the joints, observe M1..M4 in MRI, and recover
    (1) the lateral deflection of the needle as a function of insertion depth, and
    (2) the angle between the needle's central trajectory line and the robot axis (z of F_rob).

Simulation ground truth (assumptions are isolated in the constants below):
    * the needle leaves Ctr at alpha = 45 deg, then deflects laterally by  delta(s) = 0.001 s^2 mm
      (s = insertion depth measured ALONG the needle axis, mm);
    * the bend is rigid in the needle, so it spins with the needle: its direction rotates by
      phi(s) = 360 s / 5 deg + BEND_PHASE_DEG about the needle axis (a progressively widening
      helical cone, as the assignment describes).  The initial bend phase is a hidden parameter,
      deliberately NOT equal to 0, and the estimator never uses it;
    * M4 is at the needle tip: p_M4 = F_rob_from_needle-frame applied to  Rz(phi) [delta, 0, 0] + [0, 0, s].

Calibration method (Calibration-1: constrained motion + line / circle / plane fits):
    Step 1  M1..M3 -> F_rob_from_MRI (registration.py).  M4 is mapped into F_rob BEFORE any fit.
    Step 2  Translation stage only (fixed s, theta = 0): M4 moves on a straight line parallel to
            the shaft axis -> fit_line gives the robot axis direction (slide 16).
    Step 3  Rotation stage only (fixed s, d = 0): M4 moves on a circle about the shaft axis ->
            fit_circle_3d gives axis direction (plane normal) and a point on the axis (slides 11-13).
    Step 4  Insertion only (d = theta = 0) in steps of exactly one pitch, 5 mm: the coupled spin
            is then a whole number of turns, so the bend direction is the same at every sample and
            M4 lies on a PLANAR PARABOLA  p(s) = p0 + c1 s + c2 s^2.  The deflection starts as s^2, so
            c1 is the unit vector of the straight central trajectory and c2 = 0.001 * (bend direction).
            A least-squares quadratic fit per coordinate gives p0, c1, c2.
    Step 5  angle = arccos(c1/|c1| . robot axis);  deflection(s_k) = distance of M4_k from the
            central line;  fit  deflection = k s^2.

Importing this module has no side effects.
"""

import os

import numpy as np
from matplotlib.figure import Figure

from kinematics import (NEEDLE_ANGLE_DEG, NEEDLE_PITCH, F_needle_inclination, F_rotation, F_translation,
                        compute_needle_spin, rotation_x, rotation_z)
from registration import (MARKERS_ROB, compute_mri_to_robot, construct_transform, normalize,
                          transform_point)

# --------------------------------------------------------------------------- #
# Simulation ground truth
# --------------------------------------------------------------------------- #
GT_ALPHA_DEG = 45.0          # true angle between the central needle line and the robot axis [deg]
DEFLECTION_COEFF = 0.001     # deflection = DEFLECTION_COEFF * depth^2  [mm, depth in mm]
BEND_PHASE_DEG = 30.0        # hidden initial bend direction about the needle axis [deg] (arbitrary)

# Calibration motion sequences
HOLD_INSERTION = 40.0                                   # mm, insertion held fixed in steps 2-3
TRANSLATION_STEPS = np.arange(-30.0, 30.1, 10.0)        # d [mm] for the translation calibration
ROTATION_STEPS = np.arange(-60.0, 60.1, 15.0)           # theta [deg] for the rotation calibration
INSERTION_STEPS = np.arange(0.0, 100.1, NEEDLE_PITCH)   # s [mm]: multiples of the pitch -> spin phase-locked
DENSE_INSERTION_STEPS = np.arange(0.0, 100.01, 0.25)    # s [mm]: for the helix illustration only
UNLOCKED_INSERTION_STEPS = np.arange(0.0, 100.1, 3.0)   # s [mm]: negative control (not multiples of the pitch)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


# --------------------------------------------------------------------------- #
# Simulated observations
# --------------------------------------------------------------------------- #
def true_deflection(depth):
    """Ground-truth lateral deflection [mm] for insertion depth [mm]: 0.001 * depth^2."""
    return DEFLECTION_COEFF * np.asarray(depth, dtype=float) ** 2


def simulate_M4_robot(d, theta, s):
    """
    Ground-truth M4 (needle tip) position in F_rob [mm] for joints (d [mm], theta [deg], s [mm]),
    including the bend that rotates with the coupled needle spin.
    """
    pose = F_translation(d) @ F_rotation(theta) @ F_needle_inclination(GT_ALPHA_DEG)   # needle frame
    phi = compute_needle_spin(s) + BEND_PHASE_DEG                                      # deg, accumulated
    local = rotation_z(phi) @ np.array([true_deflection(s), 0.0, 0.0]) + np.array([0.0, 0.0, s])
    return transform_point(pose, local)


def simulate_observation(d, theta, s, F_MRI_from_rob=None):
    """
    Simulated MRI observation for one robot configuration.

    Inputs : joints (d [mm], theta [deg], s [mm]); F_MRI_from_rob (4x4, default identity = the assignment's
             coincident home frames).
    Output : (markers_MRI (3,3) rows M1..M3, M4_MRI (3,)) in mm.  M1-M3 are fixed in F_rob (assignment p.2).
    """
    F_MRI_from_rob = np.eye(4) if F_MRI_from_rob is None else F_MRI_from_rob
    markers_MRI = transform_point(F_MRI_from_rob, MARKERS_ROB)
    M4_MRI = transform_point(F_MRI_from_rob, simulate_M4_robot(d, theta, s))
    return markers_MRI, M4_MRI


def transform_M4_to_robot(M1, M2, M3, M4):
    """Map an observed M4 (MRI frame) into F_rob using the registration of the same-frame markers M1-M3."""
    F_rob_from_MRI = compute_mri_to_robot(M1, M2, M3)
    return transform_point(F_rob_from_MRI, M4)


def observe_sequence(joint_list, F_MRI_from_rob=None):
    """For a list of (d, theta, s) configurations return the (N,3) array of M4 positions mapped into F_rob."""
    points = []
    for d, theta, s in joint_list:
        markers_MRI, M4_MRI = simulate_observation(d, theta, s, F_MRI_from_rob)
        points.append(transform_M4_to_robot(*markers_MRI, M4_MRI))
    return np.array(points)


# --------------------------------------------------------------------------- #
# Geometric fits
# --------------------------------------------------------------------------- #
def fit_line(points):
    """
    Total-least-squares 3D line through (N,3) points.  Returns (centroid, direction); the unit direction
    points from the first toward the last sample.
    """
    points = np.asarray(points, dtype=float)
    centroid = points.mean(axis=0)
    _, _, Vt = np.linalg.svd(points - centroid)         # first right-singular vector = line direction
    direction = Vt[0]
    if np.dot(direction, points[-1] - points[0]) < 0:
        direction = -direction
    return centroid, direction


def fit_plane(points):
    """Total-least-squares plane through (N,3) points.  Returns (centroid, unit normal)."""
    points = np.asarray(points, dtype=float)
    centroid = points.mean(axis=0)
    _, _, Vt = np.linalg.svd(points - centroid)
    return centroid, Vt[2]                              # smallest singular direction = plane normal


def fit_circle_3d(points):
    """
    Least-squares circle in 3D.  Fit the plane, express the points in a 2D basis of that plane,
    then solve the algebraic circle equation  x^2 + y^2 = 2 a x + 2 b y + c  (linear least squares).
    Returns (center (3,), radius, normal (3,)); the normal follows the right-hand rule of the
    sample order (first to last point).
    """
    points = np.asarray(points, dtype=float)
    centroid, normal = fit_plane(points)
    e1 = normalize(points[0] - centroid - np.dot(points[0] - centroid, normal) * normal)
    e2 = np.cross(normal, e1)
    xy = np.column_stack([(points - centroid) @ e1, (points - centroid) @ e2])
    A = np.column_stack([2 * xy[:, 0], 2 * xy[:, 1], np.ones(len(xy))])
    b = np.sum(xy ** 2, axis=1)
    (a, bb, c), *_ = np.linalg.lstsq(A, b, rcond=None)
    radius = float(np.sqrt(c + a ** 2 + bb ** 2))
    center = centroid + a * e1 + bb * e2
    # orient normal by the sense of rotation of consecutive samples
    sense = np.dot(normal, np.cross(points[0] - center, points[-1] - center))
    if sense < 0:
        normal = -normal
    return center, radius, normal


# --------------------------------------------------------------------------- #
# Calibration estimators
# --------------------------------------------------------------------------- #
def calibrate_translation_axis(M4_rob):
    """Translation-only motion: line fit.  Input (N,3) M4 in F_rob.  Returns (point, unit direction)."""
    return fit_line(M4_rob)


def calibrate_rotation_axis(M4_rob):
    """Rotation-only motion: circle fit.  Input (N,3) M4 in F_rob.  Returns (axis point, unit axis, radius)."""
    center, radius, normal = fit_circle_3d(M4_rob)
    return center, normal, radius


def calibrate_needle_axis(insertions, M4_rob):
    """
    Insertion-only motion sampled at multiples of the needle pitch (spin phase-locked):
    least-squares quadratic  p(s) = p0 + c1 s + c2 s^2  for each coordinate.

    Inputs : insertions (N,) [mm], M4_rob (N,3) [mm].  Returns dict:
        p0 (exit point on the central line), direction (unit c1 = central trajectory),
        c1, c2 (coefficient vectors), residual (max fit residual, mm).
    """
    s = np.asarray(insertions, dtype=float)
    A = np.column_stack([np.ones_like(s), s, s ** 2])
    coeffs, *_ = np.linalg.lstsq(A, np.asarray(M4_rob, dtype=float), rcond=None)    # (3,3): rows p0,c1,c2
    residual = float(np.max(np.linalg.norm(A @ coeffs - M4_rob, axis=1)))
    return {"p0": coeffs[0], "direction": normalize(coeffs[1]), "c1": coeffs[1], "c2": coeffs[2],
            "residual": residual}


def estimate_lateral_deflection(M4_rob, p0, direction):
    """Distance [mm] of each M4 point from the central line through p0 with unit `direction`."""
    rel = np.asarray(M4_rob, dtype=float) - p0
    along = rel @ direction
    lateral = rel - np.outer(along, direction)
    return np.linalg.norm(lateral, axis=1)


def fit_deflection_law(depths, deflections):
    """
    Least-squares fit of deflection = k depth^2 (one parameter) and of the general quadratic
    c0 + c1 depth + c2 depth^2.  Returns dict with k, general (c0, c1, c2).
    """
    depths = np.asarray(depths, dtype=float)
    deflections = np.asarray(deflections, dtype=float)
    k = float(np.sum(depths ** 2 * deflections) / np.sum(depths ** 4))
    general, *_ = np.linalg.lstsq(np.column_stack([np.ones_like(depths), depths, depths ** 2]), deflections, rcond=None)
    return {"k": k, "general": general}


def angle_between_deg(u, v):
    """Angle [deg] between two direction vectors (robust atan2 form)."""
    u, v = normalize(u), normalize(v)
    return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v)), np.dot(u, v))))


def run_calibration_experiment(F_MRI_from_rob=None):
    """
    Full calibration pipeline (steps 1-5 of the module docstring) for one robot pose in the scanner.
    Returns a dict with all intermediate data and estimates (no printing, no files).
    """
    # step 2: translation line
    seq_t = [(d, 0.0, HOLD_INSERTION) for d in TRANSLATION_STEPS]
    pts_t = observe_sequence(seq_t, F_MRI_from_rob)
    line_point, axis_from_translation = calibrate_translation_axis(pts_t)
    # step 3: rotation circle
    seq_r = [(0.0, th, HOLD_INSERTION) for th in ROTATION_STEPS]
    pts_r = observe_sequence(seq_r, F_MRI_from_rob)
    circle_center, axis_from_rotation, circle_radius = calibrate_rotation_axis(pts_r)
    # step 4: insertion at multiples of the pitch
    seq_i = [(0.0, 0.0, s) for s in INSERTION_STEPS]
    pts_i = observe_sequence(seq_i, F_MRI_from_rob)
    needle = calibrate_needle_axis(INSERTION_STEPS, pts_i)
    # step 5
    robot_axis = axis_from_translation
    angle = angle_between_deg(needle["direction"], robot_axis)
    angle_rot = angle_between_deg(needle["direction"], axis_from_rotation)
    deflection = estimate_lateral_deflection(pts_i, needle["p0"], needle["direction"])
    law = fit_deflection_law(INSERTION_STEPS, deflection)
    # negative control: ignore the spin coupling and sample every 3 mm
    seq_u = [(0.0, 0.0, s) for s in UNLOCKED_INSERTION_STEPS]
    pts_u = observe_sequence(seq_u, F_MRI_from_rob)
    needle_u = calibrate_needle_axis(UNLOCKED_INSERTION_STEPS, pts_u)
    return {"pts_translation": pts_t, "pts_rotation": pts_r, "pts_insertion": pts_i,
            "line_point": line_point, "axis_from_translation": axis_from_translation,
            "circle_center": circle_center, "axis_from_rotation": axis_from_rotation, "circle_radius": circle_radius,
            "needle": needle, "angle_deg": angle, "angle_from_rotation_axis_deg": angle_rot,
            "deflection": deflection, "law": law,
            "unlocked_angle_deg": angle_between_deg(needle_u["direction"], robot_axis),
            "unlocked_residual": needle_u["residual"]}


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def plot_calibration_results(result, path=None):
    """Deflection vs depth (estimate vs truth) and the residual; saves results/calibration_deflection.png."""
    path = os.path.join(RESULTS_DIR, "calibration_deflection.png") if path is None else path
    depth_fine = np.linspace(0.0, INSERTION_STEPS.max(), 200)
    fig = Figure(figsize=(12, 4.8), layout="constrained")
    ax = fig.add_subplot(1, 2, 1)
    ax.plot(depth_fine, true_deflection(depth_fine), "-", color="tab:blue", lw=2, label="ground truth 0.001 depth²")
    ax.plot(depth_fine, result["law"]["k"] * depth_fine ** 2, "--", color="tab:red", lw=1.5,
            label=f"fitted k depth², k = {result['law']['k']:.6f} mm⁻¹")
    ax.plot(INSERTION_STEPS, result["deflection"], "o", color="k", ms=5, label="estimated from M4 (5 mm steps)")
    ax.axvline(50.0, color="gray", ls=":", lw=1)
    ax.annotate("faulty-needle threshold\n2.5 mm at 50 mm depth", xy=(50, 2.5), xytext=(8, 7.0), fontsize=8,
                arrowprops=dict(arrowstyle="->", color="gray"))
    ax.set_xlabel("insertion depth along needle [mm]")
    ax.set_ylabel("lateral deflection from central line [mm]")
    ax.set_title("Needle deflection vs depth")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax2 = fig.add_subplot(1, 2, 2)
    residual = result["deflection"] - true_deflection(INSERTION_STEPS)
    ax2.plot(INSERTION_STEPS, residual, "o-", color="tab:green")
    ax2.set_xlabel("insertion depth along needle [mm]")
    ax2.set_ylabel("estimated - true deflection [mm]")
    ax2.set_title(f"Estimation residual (max |error| = {np.max(np.abs(residual)):.1e} mm)\n"
                  f"recovered angle = {result['angle_deg']:.6f}° (truth {GT_ALPHA_DEG:.1f}°)")
    ax2.grid(alpha=0.3)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150)
    return path


def plot_calibration_trajectory(result, path=None):
    """3D view in F_rob (yz plane side view + 3D) of the helical M4 path and the recovered central line."""
    path = os.path.join(RESULTS_DIR, "calibration_trajectory.png") if path is None else path
    dense = observe_sequence([(0.0, 0.0, s) for s in DENSE_INSERTION_STEPS])
    needle = result["needle"]
    s_line = np.array([0.0, INSERTION_STEPS.max()])
    central = needle["p0"] + np.outer(s_line, needle["direction"])
    ideal = np.array([[0.0, 0.0, 0.0], INSERTION_STEPS.max() * np.array([0.0, -np.sin(np.radians(GT_ALPHA_DEG)),
                                                                          np.cos(np.radians(GT_ALPHA_DEG))])])
    fig = Figure(figsize=(13, 5.8), layout="constrained")
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    ax.plot(*dense.T, color="tab:gray", lw=0.9, label="M4 path, every 0.25 mm (helical cone)")
    ax.plot(*result["pts_insertion"].T, "o", color="k", ms=4, label="M4 at 5 mm steps (phase-locked)")
    ax.plot(*central.T, "-", color="tab:red", lw=2, label="recovered central line")
    ax.plot(*ideal.T, "--", color="tab:blue", lw=1.5, label="true ideal line (45°)")
    ax.plot([0, 0], [0, 0], [-10, 80], "-", color="tab:green", lw=2, label="robot z axis")
    all_pts = np.vstack([dense, central])
    ranges = all_pts.max(axis=0) - all_pts.min(axis=0)
    ax.set_box_aspect(np.maximum(ranges, 5.0))
    ax.set_xticks([-10, 0, 10])
    ax.set_xlabel("x [mm]", labelpad=8)
    ax.set_ylabel("y [mm]")
    ax.set_zlabel("z [mm]")
    ax.set_title("M4 trajectory in the robot frame")
    ax.legend(fontsize=7, loc="upper left")
    ax.view_init(elev=20, azim=-55)

    ax2 = fig.add_subplot(1, 2, 2)
    # view along the central line: lateral offset (helix) in the plane perpendicular to it
    d_hat = needle["direction"]
    e1 = normalize(np.cross(d_hat, [1.0, 0.0, 0.0]))
    e2 = np.cross(d_hat, e1)
    rel = dense - needle["p0"]
    ax2.plot(rel @ e1, rel @ e2, "-", color="gray", lw=1)
    rel_s = result["pts_insertion"] - needle["p0"]
    ax2.plot(rel_s @ e1, rel_s @ e2, "o", color="k", ms=4)
    ax2.plot(0, 0, "r+", ms=14, label="central line")
    ax2.set_aspect("equal")
    ax2.set_xlabel("lateral offset e1 [mm]")
    ax2.set_ylabel("lateral offset e2 [mm]")
    ax2.set_title("Looking along the central line: spiral of the spinning bent needle")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150)
    return path


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def run_calibration_tests(save=True, verbose=True, make_figures=True):
    """
    Run the simulated needle calibration (coincident home frames, as in the assignment) and a second run
    with the robot in a general pose in the scanner.  Prints and saves results/calibration_results.txt and
    results/calibration_deflection.png, results/calibration_trajectory.png.  Returns True if all checks pass.
    """
    result = run_calibration_experiment()                       # F_MRI_from_rob = identity (assignment)
    pose = construct_transform(rotation_x(30.0) @ rotation_z(15.0), [5.0, -12.0, 20.0])
    result_pose = run_calibration_experiment(pose)              # pose independence check

    z_axis = np.array([0.0, 0.0, 1.0])
    k_true = DEFLECTION_COEFF
    checks = {}

    def check_run(tag, r):
        residual = r["deflection"] - true_deflection(INSERTION_STEPS)
        checks[f"{tag}: robot axis from translation line = +z (error < 1e-9 deg)"] = angle_between_deg(r["axis_from_translation"], z_axis) < 1e-9
        checks[f"{tag}: rotation axis from circle fit = +z (error < 1e-9 deg)"] = angle_between_deg(r["axis_from_rotation"], z_axis) < 1e-9
        checks[f"{tag}: rotation circle centre lies on the shaft axis (< 1e-9 mm)"] = np.linalg.norm(r["circle_center"][:2]) < 1e-9
        checks[f"{tag}: needle angle recovered (|error| < 1e-9 deg)"] = abs(r["angle_deg"] - GT_ALPHA_DEG) < 1e-9
        checks[f"{tag}: exit point p0 recovered at origin (< 1e-9 mm)"] = np.linalg.norm(r["needle"]["p0"]) < 1e-9
        checks[f"{tag}: deflection estimates match 0.001 depth^2 (max error < 1e-9 mm)"] = np.max(np.abs(residual)) < 1e-9
        checks[f"{tag}: fitted coefficient k = 0.001 (error < 1e-12)"] = abs(r["law"]["k"] - k_true) < 1e-12
        checks[f"{tag}: quadratic fit has no constant/linear term (< 1e-9)"] = np.max(np.abs(r["law"]["general"][:2])) < 1e-9

    check_run("identity pose", result)
    check_run("general pose ", result_pose)
    checks["negative control: sampling at 3 mm (spin not phase-locked) fails to recover 45 deg (error > 0.1 deg)"] = (
        abs(result["unlocked_angle_deg"] - GT_ALPHA_DEG) > 0.1)
    passed = all(checks.values())

    r = result
    residual = r["deflection"] - true_deflection(INSERTION_STEPS)
    lines = [
        "NEEDLE CALIBRATION (M4) - SIMULATION", "=" * 36,
        f"Ground truth: central needle angle {GT_ALPHA_DEG} deg, deflection = {DEFLECTION_COEFF} * depth^2 mm,",
        f"hidden bend phase {BEND_PHASE_DEG} deg (not used by the estimator), spin 360 deg / {NEEDLE_PITCH} mm.",
        "Robot at home in the scanner, F_rob = F_MRI (identity); M1-M3 fixed in F_rob.", "",
        "Motion sequence (all values in F_rob after registering with M1-M3):",
        f"  Step 2  translation only : s = {HOLD_INSERTION} mm, theta = 0, d = {TRANSLATION_STEPS[0]:.0f}..{TRANSLATION_STEPS[-1]:.0f} mm "
        f"({len(TRANSLATION_STEPS)} poses)",
        f"  Step 3  rotation only    : s = {HOLD_INSERTION} mm, d = 0, theta = {ROTATION_STEPS[0]:.0f}..{ROTATION_STEPS[-1]:.0f} deg "
        f"({len(ROTATION_STEPS)} poses)",
        f"  Step 4  insertion only   : d = theta = 0, s = 0..{INSERTION_STEPS[-1]:.0f} mm in {NEEDLE_PITCH} mm steps "
        f"({len(INSERTION_STEPS)} poses; each step = one full needle turn)", "",
        "Robot axis:",
        f"  from translation line fit : {np.round(r['axis_from_translation'], 12)}  (truth [0, 0, 1])",
        f"  from rotation circle fit  : {np.round(r['axis_from_rotation'], 12)}  (truth [0, 0, 1]), circle radius at s = {HOLD_INSERTION} mm: "
        f"{r['circle_radius']:.6f} mm, centre ({r['circle_center'][0]:.2e}, {r['circle_center'][1]:.2e}, {r['circle_center'][2]:.4f})", "",
        "Central needle trajectory (quadratic fit of M4 at pitch-multiples of insertion):",
        f"  exit point p0             : {np.round(r['needle']['p0'], 10)} mm",
        f"  central direction         : {np.round(r['needle']['direction'], 10)}  (truth [0, -sin45, cos45] = [0, -0.7071067812, 0.7071067812])",
        f"  quadratic term c2         : {np.round(r['needle']['c2'], 10)}  (|c2| = {np.linalg.norm(r['needle']['c2']):.10f}, truth 0.001)",
        f"  max fit residual          : {r['needle']['residual']:.3e} mm",
        f"  ESTIMATED ANGLE to robot axis : {r['angle_deg']:.10f} deg   (truth {GT_ALPHA_DEG:.1f} deg, error {r['angle_deg'] - GT_ALPHA_DEG:.2e} deg)",
        f"  (angle to rotation-fit axis   : {r['angle_from_rotation_axis_deg']:.10f} deg)", "",
        "Lateral deflection vs depth:",
        "  depth [mm]   estimated [mm]   true 0.001 d^2 [mm]   error [mm]"]
    for s, est, err in zip(INSERTION_STEPS, r["deflection"], residual):
        lines.append(f"  {s:9.1f}   {est:14.9f}   {true_deflection(s):18.9f}   {err:11.2e}")
    g = r["law"]["general"]
    lines += [f"  fitted  deflection = k depth^2 : k = {r['law']['k']:.12f}  (truth {k_true})",
              f"  general quadratic c0 + c1 d + c2 d^2 : c0 = {g[0]:.2e}, c1 = {g[1]:.2e}, c2 = {g[2]:.12f}",
              f"  deflection at 50 mm depth: {r['deflection'][list(INSERTION_STEPS).index(50.0)]:.6f} mm (assignment: 2.5 mm)",
              f"  max |estimated - true| deflection: {np.max(np.abs(residual)):.3e} mm", "",
              "Same experiment with the robot in a general pose in the scanner (rotation_x(30) @ rotation_z(15), t = (5, -12, 20)):",
              f"  angle {result_pose['angle_deg']:.10f} deg, k = {result_pose['law']['k']:.12f}, "
              f"max deflection error {np.max(np.abs(result_pose['deflection'] - true_deflection(INSERTION_STEPS))):.2e} mm", "",
              "Negative control (sampling every 3 mm, spin not phase-locked, same quadratic fit):",
              f"  recovered angle {r['unlocked_angle_deg']:.4f} deg (error {r['unlocked_angle_deg'] - GT_ALPHA_DEG:+.4f} deg), "
              f"fit residual {r['unlocked_residual']:.3f} mm -> the 5 mm phase-locked design is necessary.", "",
              "Checks:"]
    for label, ok in checks.items():
        lines.append(f"  [{'PASS' if ok else 'FAIL'}] {label}")
    lines.append(f"OVERALL: {'PASS' if passed else 'FAIL'}")

    if make_figures:
        plot_calibration_results(result)
        plot_calibration_trajectory(result)
        lines += ["", "Figures: results/calibration_deflection.png, results/calibration_trajectory.png"]

    text = "\n".join(lines)
    if verbose:
        print(text)
    if save:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        with open(os.path.join(RESULTS_DIR, "calibration_results.txt"), "w", encoding="utf-8") as f:
            f.write(text + "\n")
    return passed


if __name__ == "__main__":
    run_calibration_tests()
