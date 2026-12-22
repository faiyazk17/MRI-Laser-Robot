"""
kinematics.py -- Part 3: forward / inverse kinematics of the transrectal needle robot.

Geometry (assignment p.1-2 diagrams), all in the robot frame F_rob:
    * origin "Ctr" on the shaft axis; +z along the shaft, +y up, +x = y cross z.
    * Joint 1  d     : translation along +z                     [mm]
    * Joint 2  theta : rotation about +z (right-handed)         [deg]
    * Joint 3  s     : needle insertion along the needle axis   [mm]
    * Fixed needle inclination alpha = 45 deg between the needle and +z.
    * At home (d = theta = s = 0) the needle lies in the yz plane and points toward -y
      and +z:   needle direction  n_home = (0, -sin(alpha), cos(alpha)).
    * The needle exits at Ctr (the shaft axis point at z = d) and the needle tip is AT the
      origin at home (consistent with the assignment's M4 = (0, -depth, depth), which is 0
      at zero insertion).
    * Coupled needle spin phi = 360 deg * s / 5 mm about the needle's own axis.  It is not an
      independent DOF, and it does not move a tip that lies on the needle axis.

Forward kinematics as a chain of frames (apply right to left):

    F_rob_from_needle = F_translation(d) @ F_rotation(theta) @ F_needle_inclination(alpha)
                        @ F_insertion(s) @ F_needle_spin(phi(s))

    needle tip  p_rob = F_rob_from_needle @ [0, 0, 0, 1]^T
                      = ( s sin(alpha) sin(theta),  -s sin(alpha) cos(theta),  d + s cos(alpha) )

Inverse kinematics (closed form, joints are decoupled):
    rho   = sqrt(x^2 + y^2)          (distance of the target from the shaft axis)
    s     = rho / sin(alpha)
    theta = atan2(x, -y)
    d     = z - rho / tan(alpha)

Public interface:  joints are ordered (d [mm], theta [deg], s [mm]); points are in mm in F_rob;
angles in degrees.  Importing this module has no side effects.
"""

import os

import numpy as np

from registration import (TOL_MM, rotation_to_homogeneous, transform_point, transform_vector,
                          translation_matrix)

# --------------------------------------------------------------------------- #
# Robot constants (assignment)
# --------------------------------------------------------------------------- #
NEEDLE_ANGLE_DEG = 45.0     # alpha: fixed angle between needle and shaft (+z) axis [deg]
NEEDLE_PITCH = 5.0          # mm of insertion per 360 deg of needle spin
SHAFT_DIAMETER = 30.0       # mm  (assignment p.2: "Dia = 30 mm")
SHAFT_RADIUS = SHAFT_DIAMETER / 2.0

HOME_TRANSLATION = 0.0      # mm
HOME_ROTATION = 0.0         # deg
HOME_INSERTION = 0.0        # mm
HOME_JOINTS = (HOME_TRANSLATION, HOME_ROTATION, HOME_INSERTION)
JOINT_NAMES = ("d", "theta", "s")   # public joint order: (d mm, theta deg, s mm)

EPS_ON_AXIS = 1e-9          # mm: target closer than this to the shaft axis is "on-axis" (singular)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


# --------------------------------------------------------------------------- #
# Elementary rotations (degrees in, 3x3 out, right-handed)
# --------------------------------------------------------------------------- #
def rotation_x(angle_deg):
    """3x3 right-handed rotation about +x by angle_deg."""
    a = np.radians(angle_deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rotation_y(angle_deg):
    """3x3 right-handed rotation about +y by angle_deg."""
    a = np.radians(angle_deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rotation_z(angle_deg):
    """3x3 right-handed rotation about +z by angle_deg."""
    a = np.radians(angle_deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def wrap_angle_deg(angle_deg):
    """Wrap an angle (deg, scalar or array) into [-180, 180)."""
    return (np.asarray(angle_deg, dtype=float) + 180.0) % 360.0 - 180.0


# --------------------------------------------------------------------------- #
# Individual joint / link transforms
# --------------------------------------------------------------------------- #
def F_translation(d):
    """Joint 1: translation by d [mm] along the shaft (+z of F_rob)."""
    return translation_matrix([0.0, 0.0, d])


def F_rotation(theta):
    """Joint 2: rotation by theta [deg] about the shaft axis (+z of F_rob), right-handed."""
    return rotation_to_homogeneous(rotation_z(theta))


def F_needle_inclination(alpha=NEEDLE_ANGLE_DEG):
    """
    Fixed link: tilt the local z axis away from the shaft by alpha [deg] about +x.
    Rotating +z about +x by +alpha gives (0, -sin(alpha), cos(alpha)): needle toward -y, +z.
    """
    return rotation_to_homogeneous(rotation_x(alpha))


def F_insertion(s):
    """Joint 3: translation by s [mm] along the NEEDLE axis (local +z after inclination)."""
    return translation_matrix([0.0, 0.0, s])


def F_needle_spin(phi):
    """Coupled needle spin: rotation by phi [deg] about the needle's own axis (local +z)."""
    return rotation_to_homogeneous(rotation_z(phi))


def compute_needle_spin(s):
    """
    Accumulated needle spin in DEGREES for insertion s [mm]:  phi = 360 * s / 5.
    Not wrapped modulo 360 (the accumulated rotation is preserved).  Works on arrays.
    """
    phi = 360.0 * np.asarray(s, dtype=float) / NEEDLE_PITCH
    return float(phi) if phi.ndim == 0 else phi


# --------------------------------------------------------------------------- #
# Forward kinematics
# --------------------------------------------------------------------------- #
def needle_pose(d, theta, s, alpha=NEEDLE_ANGLE_DEG):
    """
    4x4 pose F_rob_from_needle of the needle-tip frame in the robot frame F_rob.

    Inputs : d [mm], theta [deg], s [mm], alpha [deg] (fixed, default 45).
    Output : F_rob_from_needle.  Its translation column is the needle-tip position;
             its z column is the needle axis; the x/y columns include the coupled spin.
    """
    phi = compute_needle_spin(s)
    return (F_translation(d) @ F_rotation(theta) @ F_needle_inclination(alpha)
            @ F_insertion(s) @ F_needle_spin(phi))


def forward_kinematics(d, theta, s, alpha=NEEDLE_ANGLE_DEG):
    """
    Needle-tip position in the ROBOT frame F_rob.

    Inputs : d [mm], theta [deg], s [mm] (>= 0 physically).
    Output : numpy array (3,) in mm.
    """
    return needle_pose(d, theta, s, alpha)[:3, 3]


def needle_tip(d, theta, s, alpha=NEEDLE_ANGLE_DEG):
    """Alias of forward_kinematics: needle-tip position (3,) in F_rob [mm]."""
    return forward_kinematics(d, theta, s, alpha)


def needle_axis(d, theta, alpha=NEEDLE_ANGLE_DEG):
    """
    Ideal (straight) needle line in F_rob for translation d [mm] and rotation theta [deg].

    Returns (origin, direction): origin = exit point (0, 0, d) on the shaft axis (the tip
    position at s = 0), direction = unit vector (0, -sin(alpha), cos(alpha)) rotated by theta
    about z.  Tip at insertion s = origin + s * direction.
    """
    pose = F_translation(d) @ F_rotation(theta) @ F_needle_inclination(alpha)
    origin = transform_point(pose, np.zeros(3))
    direction = transform_vector(pose, np.array([0.0, 0.0, 1.0]))
    return origin, direction


def compute_needle_trajectory(d, theta, s_values, alpha=NEEDLE_ANGLE_DEG):
    """Ideal tip positions (N,3) in F_rob [mm] for insertions s_values [mm] at fixed d, theta."""
    return np.array([forward_kinematics(d, theta, s, alpha) for s in np.atleast_1d(s_values)])


# --------------------------------------------------------------------------- #
# Inverse kinematics
# --------------------------------------------------------------------------- #
def inverse_kinematics(p_rob, alpha=NEEDLE_ANGLE_DEG):
    """
    Joint values that bring the needle tip to p_rob (closed form, no optimisation).

    Input  : p_rob = (x, y, z) in F_rob [mm].
    Output : (d [mm], theta [deg], s [mm]), theta in [-180, 180] from atan2.

    Derivation: the tip is p = (s sin(a) sin(th), -s sin(a) cos(th), d + s cos(a)), so
    rho = hypot(x, y) = s sin(a); the angular position about z gives th = atan2(x, -y); d = z - s cos(a).
    The solution has s >= 0 by construction; the alternative (theta + 180 deg, s < 0) would
    retract the needle behind home and is rejected.
    Singular case: a target ON the shaft axis (rho ~ 0) is only reachable with s = 0 and any
    theta; we return theta = 0, s = 0, d = z.  This inverse does NOT check joint limits
    (see check_joint_limits).  Raises ValueError for non-finite or mis-shaped input.
    """
    p = np.asarray(p_rob, dtype=float)
    if p.shape != (3,) or not np.all(np.isfinite(p)):
        raise ValueError(f"p_rob must be a finite 3-vector, got {p!r}.")
    x, y, z = p
    rho = float(np.hypot(x, y))
    alpha_rad = np.radians(alpha)
    if rho < EPS_ON_AXIS:                      # singular: needle direction undefined
        return float(z), 0.0, 0.0
    s = rho / np.sin(alpha_rad)
    theta = float(np.degrees(np.arctan2(x, -y)))
    d = float(z - rho / np.tan(alpha_rad))
    return d, theta, float(s)


def check_joint_limits(joints, limits, tol=1e-9):
    """
    Check joints = (d, theta, s) against limits = {"d": (min, max), "theta": (min, max), "s": (min, max)}.

    theta is compared on the circle (wrap-safe: the interval starts at limits["theta"][0]).
    Returns (ok: bool, violations: list[str]); this function never raises for out-of-range joints.
    """
    d, theta, s = (float(v) for v in joints)
    violations = []
    d_min, d_max = limits["d"]
    s_min, s_max = limits["s"]
    th_min, th_max = limits["theta"]
    if d < d_min - tol or d > d_max + tol:
        violations.append(f"d = {d:.4f} mm outside [{d_min:.4f}, {d_max:.4f}]")
    if s < s_min - tol or s > s_max + tol:
        violations.append(f"s = {s:.4f} mm outside [{s_min:.4f}, {s_max:.4f}]")
    theta_in_interval = th_min + (theta - th_min) % 360.0       # map into [th_min, th_min + 360)
    if theta_in_interval > th_max + tol:
        violations.append(f"theta = {theta:.4f} deg outside [{th_min:.4f}, {th_max:.4f}]")
    return len(violations) == 0, violations


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #
def _hand_cases():
    """
    Hand-computed ground truth (alpha = 45 deg, sin = cos = sqrt(2)/2), derived on paper from
    p = (rho sin(th), -rho cos(th), d + rho) with rho = s sin(alpha) = s / sqrt(2):
        A (pure translation, theta = 0): d = -10, rho = 50      -> p = (0, -50, 40)
        B (pure rotation,    d = 0)    : theta = 30, rho = 55   -> p = (27.5, -27.5 sqrt(3), 55)
        C (combined)                   : d = 5, theta = -30, rho = 55 -> p = (-27.5, -27.5 sqrt(3), 60)
    Expected insertion s = rho * sqrt(2).
    """
    r3 = np.sqrt(3.0)
    return [
        ("A: pure translation (theta = 0)", np.array([0.0, -50.0, 40.0]),
         (-10.0, 0.0, 50.0 * np.sqrt(2.0))),
        ("B: pure rotation (d = 0)", np.array([27.5, -27.5 * r3, 55.0]),
         (0.0, 30.0, 55.0 * np.sqrt(2.0))),
        ("C: combined translation + rotation", np.array([-27.5, -27.5 * r3, 60.0]),
         (5.0, -30.0, 55.0 * np.sqrt(2.0))),
    ]


def run_kinematics_tests(save=True, verbose=True):
    """
    Run all kinematics tests; print and save to results/kinematics_tests.txt.
    Returns True if every check passed.
    """
    lines = ["PART 3: ROBOT KINEMATICS - TESTS", "=" * 32,
             f"alpha = {NEEDLE_ANGLE_DEG} deg, pitch = {NEEDLE_PITCH} mm/rev, joints (d mm, theta deg, s mm)",
             f"Position tolerance {TOL_MM} mm", ""]
    results = []

    def record(label, ok, detail=""):
        results.append(bool(ok))
        lines.append(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f"  ({detail})" if detail else ""))

    # 1. Needle spin coupling ------------------------------------------------
    lines += ["1. Coupled needle spin  phi = 360 * s / 5", "-" * 41]
    for s_mm, phi_expected in [(0.0, 0.0), (2.5, 180.0), (5.0, 360.0), (10.0, 720.0), (20.0, 1440.0)]:
        phi = compute_needle_spin(s_mm)
        record(f"s = {s_mm:5.1f} mm -> {phi:7.1f} deg (expected {phi_expected:.1f})", abs(phi - phi_expected) < 1e-12)
    pose_spin = needle_pose(0.0, 0.0, 10.0)
    R_expected = rotation_x(NEEDLE_ANGLE_DEG) @ rotation_z(720.0)
    record("needle_pose rotation includes accumulated spin (720 deg at s = 10 mm)",
           np.allclose(pose_spin[:3, :3], R_expected, atol=1e-12))
    pose_a, pose_b = needle_pose(0, 20, 7.3), needle_pose(0, 20, 7.3 + 5.0)
    axis_shift_ok = np.allclose(pose_a[:3, 2], pose_b[:3, 2])
    record("spin about the needle axis leaves the needle axis (pose z-column) unchanged", axis_shift_ok)
    lines.append("")

    # 2. Home ---------------------------------------------------------------
    lines += ["2. Nominal home configuration (0, 0, 0)", "-" * 38]
    home_tip = forward_kinematics(*HOME_JOINTS)
    record("FK(home) = (0, 0, 0): needle tip at Ctr, the origin of F_rob", np.allclose(home_tip, 0.0, atol=TOL_MM),
           f"tip = {home_tip}")
    origin, direction = needle_axis(0.0, 0.0)
    expected_dir = np.array([0.0, -np.sin(np.radians(45)), np.cos(np.radians(45))])
    record("home needle axis = (0, -sin45, cos45) in the yz plane", np.allclose(direction, expected_dir, atol=1e-12),
           f"direction = {direction}")
    lines.append("")

    # 3. Hand-computed single-joint FK (independent closed form) --------------
    lines += ["3. Single-joint motions, hand-computed", "-" * 38]
    single = [
        ("translation only d = 25", (25.0, 0.0, 0.0), np.array([0.0, 0.0, 25.0])),
        ("rotation only theta = 90 (tip stays at origin when s = 0)", (0.0, 90.0, 0.0), np.zeros(3)),
        ("insertion only s = 40 sqrt(2)", (0.0, 0.0, 40.0 * np.sqrt(2.0)), np.array([0.0, -40.0, 40.0])),
        ("rotation + insertion theta = 90, s = 40 sqrt(2)", (0.0, 90.0, 40.0 * np.sqrt(2.0)), np.array([40.0, 0.0, 40.0])),
        ("rotation + insertion theta = 180, s = 40 sqrt(2)", (0.0, 180.0, 40.0 * np.sqrt(2.0)), np.array([0.0, 40.0, 40.0])),
        ("translation + insertion d = 10, s = 20 sqrt(2) (M4-style (0,-depth,depth))",
         (10.0, 0.0, 20.0 * np.sqrt(2.0)), np.array([0.0, -20.0, 30.0])),
    ]
    for label, joints, expected in single:
        tip = forward_kinematics(*joints)
        err = float(np.linalg.norm(tip - expected))
        record(f"{label}: FK = {np.round(tip, 6)}", err < TOL_MM, f"error {err:.2e} mm")
    lines.append("")

    # 4. Assignment ground-truth targets: IK then FK ---------------------------
    lines += ["4. Ground-truth targets (hand-computed): inverse then forward kinematics", "-" * 69]
    for name, target, joints_expected in _hand_cases():
        joints = inverse_kinematics(target)
        ik_error = float(np.max(np.abs(np.array(joints) - np.array(joints_expected))))
        tip = forward_kinematics(*joints)
        fk_error = float(np.linalg.norm(tip - target))
        lines.append(f"  Case {name}")
        lines.append(f"      target (mm)        : {np.round(target, 6)}")
        lines.append(f"      expected joints    : d = {joints_expected[0]:.6f} mm, theta = {joints_expected[1]:.6f} deg, "
                     f"s = {joints_expected[2]:.6f} mm")
        lines.append(f"      IK joints          : d = {joints[0]:.6f} mm, theta = {joints[1]:.6f} deg, s = {joints[2]:.6f} mm")
        lines.append(f"      FK(IK(target))     : {np.round(tip, 6)}")
        record("IK matches hand-computed joints", ik_error < 1e-9, f"max joint error {ik_error:.2e}")
        record("FK(IK(target)) reaches target", fk_error < TOL_MM, f"error {fk_error:.2e} mm")
    lines.append("")

    # 5. Round trips ----------------------------------------------------------
    lines += ["5. Round-trip consistency (fixed seed 330)", "-" * 42]
    rng = np.random.default_rng(330)
    n = 2000
    joint_samples = np.column_stack([rng.uniform(-100, 100, n), rng.uniform(-179.9, 179.9, n), rng.uniform(0.1, 150, n)])
    max_joint_err = 0.0
    for j in joint_samples:
        j_back = np.array(inverse_kinematics(forward_kinematics(*j)))
        diff = j_back - j
        diff[1] = wrap_angle_deg(diff[1])
        max_joint_err = max(max_joint_err, float(np.max(np.abs(diff))))
    record(f"joints -> FK -> IK recovers joints ({n} random configurations)", max_joint_err < 1e-8,
           f"max joint error {max_joint_err:.2e}")
    points = np.column_stack([rng.uniform(-60, 60, n), rng.uniform(-90, 90, n), rng.uniform(-50, 150, n)])
    max_pos_err = max(float(np.linalg.norm(forward_kinematics(*inverse_kinematics(p)) - p)) for p in points)
    record(f"point -> IK -> FK recovers point ({n} random points, incl. y > 0)", max_pos_err < TOL_MM,
           f"max error {max_pos_err:.2e} mm")
    lines.append("")

    # 6. Boundary / wrap / singular / invalid inputs --------------------------
    lines += ["6. Boundary, angle wrapping, singular and invalid cases", "-" * 56]
    for theta_deg in (-180.0, 179.0, 270.0, 540.0, -450.0):
        tip = forward_kinematics(3.0, theta_deg, 60.0)
        d_b, th_b, s_b = inverse_kinematics(tip)
        err = float(np.linalg.norm(forward_kinematics(d_b, th_b, s_b) - tip))
        record(f"theta = {theta_deg:7.1f} deg -> IK theta = {th_b:8.3f} deg (wrapped), FK error {err:.1e}",
               err < TOL_MM and -180.0 <= th_b <= 180.0)
    d_s, th_s, s_s = inverse_kinematics([0.0, 0.0, 25.0])
    record("on-axis target (0, 0, 25) is singular: returns d = 25, theta = 0, s = 0",
           (d_s, th_s, s_s) == (25.0, 0.0, 0.0))
    tip_above = forward_kinematics(*inverse_kinematics([0.0, 40.0, 10.0]))
    record("target above the shaft (y > 0) uses theta = 180 deg, never negative insertion",
           np.allclose(tip_above, [0.0, 40.0, 10.0]) and inverse_kinematics([0.0, 40.0, 10.0])[2] > 0)
    for bad in ([np.nan, 0, 0], [0, 0], [np.inf, 0, 0]):
        try:
            inverse_kinematics(bad)
            raised = False
        except ValueError:
            raised = True
        record(f"invalid IK input {bad} raises ValueError", raised)
    limits = {"d": (-10.0, 10.0), "theta": (-30.0, 30.0), "s": (20.0, 100.0)}
    record("check_joint_limits accepts an in-range configuration", check_joint_limits((0, 10, 50), limits)[0])
    record("check_joint_limits rejects d, theta and s violations", len(check_joint_limits((20, 40, 5), limits)[1]) == 3)
    wrap_limits = {"d": (-10.0, 10.0), "theta": (170.0, 190.0), "s": (0.0, 100.0)}
    record("check_joint_limits is wrap-safe (theta = -175 inside [170, 190])", check_joint_limits((0, -175, 10), wrap_limits)[0])
    lines.append("")

    all_ok = all(results)
    lines.append(f"CHECKS PASSED: {sum(results)} / {len(results)}")
    lines.append(f"OVERALL: {'PASS' if all_ok else 'FAIL'}")

    text = "\n".join(lines)
    if verbose:
        print(text)
    if save:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        with open(os.path.join(RESULTS_DIR, "kinematics_tests.txt"), "w", encoding="utf-8") as f:
            f.write(text + "\n")
    return all_ok


if __name__ == "__main__":
    run_kinematics_tests()
