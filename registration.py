"""
registration.py -- Part 1: MRI-to-Robot transformation (CISC/CMPE 330, A3).

Notation (Fichtinger lectures):  F_A_from_B maps coordinates expressed in frame B
into frame A:   p_A = F_A_from_B @ p_B.   Chain used here (MRI-Robotic-Prostate-Biopsy,
slide 10):

    F_rob_from_MRI = F_rob_from_mar @ F_mar_from_MRI
    p_rob          = F_rob_from_mar @ F_mar_from_MRI @ p_MRI

Frames
------
F_MRI : MRI scanner frame (mm).
F_rob : robot frame, origin at "Ctr" on the shaft axis, +z along the shaft,
        +y up, +x = y cross z (assignment p.2 diagram).
F_mar : marker frame built from M1, M2, M3 (right-handed, orthonormal).

Conventions: right-handed frames, 3x3 rotations, 4x4 homogeneous transforms,
column vectors, points have w = 1, directions have w = 0, units are mm,
p_dst = R @ p_src + t.  Basis vectors are the COLUMNS of R.

Importing this module has no side effects (no printing, no files).
"""

import os
import warnings

import numpy as np

# --------------------------------------------------------------------------- #
# Assignment geometry (assignment p.2, "Robot end-effector design"), in F_rob, mm
# --------------------------------------------------------------------------- #
M1_ROB = np.array([0.0, -60.0, -100.0])
M2_ROB = np.array([0.0, 0.0, -100.0])
M3_ROB = np.array([0.0, -10.0, -20.0])
MARKERS_ROB = np.array([M1_ROB, M2_ROB, M3_ROB])  # rows = M1, M2, M3

# --------------------------------------------------------------------------- #
# Numerical tolerances
# --------------------------------------------------------------------------- #
EPS_ZERO_LENGTH = 1e-9        # mm: below this a vector is "zero length"
MIN_SIN_COLLINEAR = 1e-3      # sin(angle between marker edges) below this => collinear
CONGRUENCY_TOL_MM = 2.0       # mm: warn if observed marker spacing differs from nominal
TOL_ORTHO = 1e-9              # |R^T R - I| tolerance
TOL_MATRIX = 1e-9             # matrix comparison tolerance
TOL_MM = 1e-9                 # position comparison tolerance (mm)
TOL_DEG = 1e-6                # rotation comparison tolerance (deg)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


# --------------------------------------------------------------------------- #
# Basic homogeneous-transform utilities
# --------------------------------------------------------------------------- #
def normalize(v):
    """Return v / |v|.  Input: 3-vector.  Raises ValueError for (near) zero vectors."""
    v = np.asarray(v, dtype=float)
    norm = np.linalg.norm(v)
    if norm < EPS_ZERO_LENGTH:
        raise ValueError("Cannot normalize a zero-length vector.")
    return v / norm


def translation_matrix(t):
    """4x4 pure translation by t (3-vector, mm)."""
    t = np.asarray(t, dtype=float).reshape(3)
    F = np.eye(4)
    F[:3, 3] = t
    return F


def rotation_to_homogeneous(R):
    """4x4 homogeneous transform with rotation R (3x3) and zero translation."""
    return construct_transform(R, np.zeros(3))


def construct_transform(R, t):
    """F = [[R, t], [0, 1]] from a 3x3 rotation R and a 3-vector t (mm)."""
    R = np.asarray(R, dtype=float)
    if R.shape != (3, 3):
        raise ValueError(f"R must be 3x3, got {R.shape}.")
    t = np.asarray(t, dtype=float).reshape(3)
    F = np.eye(4)
    F[:3, :3] = R
    F[:3, 3] = t
    return F


def _check_homogeneous_shape(F):
    F = np.asarray(F, dtype=float)
    if F.shape != (4, 4):
        raise ValueError(f"Transform must be 4x4, got {F.shape}.")
    return F


def invert_transform(F):
    """Inverse of a rigid transform:  [[R^T, -R^T t], [0, 1]]  (no general matrix inverse)."""
    F = _check_homogeneous_shape(F)
    R, t = F[:3, :3], F[:3, 3]
    return construct_transform(R.T, -R.T @ t)


def transform_point(F, p):
    """
    Apply F to point(s) using homogeneous coordinates with w = 1.

    p : (3,) or (N,3) array in the SOURCE frame.  Returns same shape in the DESTINATION frame.
    """
    F = _check_homogeneous_shape(F)
    p = np.asarray(p, dtype=float)
    P = np.atleast_2d(p)
    if P.shape[1] != 3:
        raise ValueError(f"Points must have 3 coordinates, got shape {p.shape}.")
    P_h = np.hstack([P, np.ones((P.shape[0], 1))])      # rows are [x y z 1]
    out = (F @ P_h.T).T[:, :3]                          # column-vector convention
    return out[0] if p.ndim == 1 else out


def transform_vector(F, v):
    """
    Apply F to direction vector(s) using homogeneous coordinates with w = 0
    (rotation only, translation ignored).  v : (3,) or (N,3).
    """
    F = _check_homogeneous_shape(F)
    v = np.asarray(v, dtype=float)
    V = np.atleast_2d(v)
    if V.shape[1] != 3:
        raise ValueError(f"Vectors must have 3 components, got shape {v.shape}.")
    V_h = np.hstack([V, np.zeros((V.shape[0], 1))])
    out = (F @ V_h.T).T[:, :3]
    return out[0] if v.ndim == 1 else out


def rotation_angle_deg(R):
    """Rotation angle (deg, 0..180) of a 3x3 rotation matrix (robust for small angles)."""
    skew_vec = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    sin_theta = 0.5 * np.linalg.norm(skew_vec)
    cos_theta = 0.5 * (np.trace(R) - 1.0)
    return float(np.degrees(np.arctan2(sin_theta, cos_theta)))


# --------------------------------------------------------------------------- #
# Three-marker frame
# --------------------------------------------------------------------------- #
def construct_marker_frame(M1, M2, M3):
    """
    Orthonormal marker frame F_ref_from_mar from three non-collinear markers.

    Inputs : M1, M2, M3 -- 3-vectors expressed in some reference frame "ref"
             (MRI -> returns F_MRI_from_mar ; robot -> returns F_rob_from_mar).
    Output : 4x4 F_ref_from_mar = [[R, O], [0, 1]],  R = [u v w] (columns).

    Construction (right-handed):
        O = M1
        u = normalize(M2 - M1)                  # x-axis of F_mar
        w = normalize(u cross (M3 - M1))        # z-axis, normal to marker plane
        v = w cross u                           # y-axis, completes the triad
    The marker frame is a deterministic function of the rigid marker triad, so
    applying the SAME construction to the nominal marker coordinates (F_rob) and
    to the observed marker coordinates (F_MRI) gives a consistent pair of frames.
    Raises ValueError for coincident or (nearly) collinear markers.
    """
    M1, M2, M3 = (np.asarray(m, dtype=float).reshape(3) for m in (M1, M2, M3))
    e12, e13 = M2 - M1, M3 - M1
    len12, len13 = np.linalg.norm(e12), np.linalg.norm(e13)
    if len12 < EPS_ZERO_LENGTH or len13 < EPS_ZERO_LENGTH or np.linalg.norm(M3 - M2) < EPS_ZERO_LENGTH:
        raise ValueError("Coincident markers: cannot construct a marker frame.")
    cross = np.cross(e12, e13)
    sin_angle = np.linalg.norm(cross) / (len12 * len13)
    if sin_angle < MIN_SIN_COLLINEAR:
        raise ValueError(f"Markers are collinear or nearly collinear (sin angle = {sin_angle:.2e}).")

    u = normalize(e12)
    w = normalize(np.cross(u, e13))
    v = np.cross(w, u)
    R = np.column_stack((u, v, w))      # basis vectors are the columns
    return construct_transform(R, M1)


def _marker_spacings(M):
    """Pairwise distances (|M1M2|, |M1M3|, |M2M3|) for a 3x3 array of markers (rows)."""
    return np.array([np.linalg.norm(M[0] - M[1]),
                     np.linalg.norm(M[0] - M[2]),
                     np.linalg.norm(M[1] - M[2])])


def compute_mri_to_robot(M1, M2, M3, markers_rob=None, return_intermediate=False):
    """
    Compute F_rob_from_MRI from the three markers observed in the MRI frame.

    Inputs :
        M1, M2, M3  : marker positions observed in F_MRI (mm), 3-vectors.
        markers_rob : optional 3x3 nominal marker coordinates in F_rob (rows M1..M3);
                      default = assignment geometry MARKERS_ROB.
    Output : 4x4 F_rob_from_MRI  (p_rob = F_rob_from_MRI @ p_MRI).
             If return_intermediate: (F_rob_from_MRI, F_rob_from_mar, F_mar_from_MRI).

    Math:   F_rob_from_MRI = F_rob_from_mar @ F_mar_from_MRI
            F_mar_from_MRI = inverse(F_MRI_from_mar)       (built from observed markers)
            F_rob_from_mar =  built from the known markers in F_rob.
    The markers M1-M3 are rigidly fixed in F_rob (assignment p.2), so the nominal
    marker coordinates are the known robot geometry.  A congruency check (lecture
    Arun-1, slide 9) warns if the observed marker spacing disagrees with the nominal
    spacing by more than CONGRUENCY_TOL_MM.
    """
    markers_rob = MARKERS_ROB if markers_rob is None else np.asarray(markers_rob, dtype=float)
    if markers_rob.shape != (3, 3):
        raise ValueError(f"markers_rob must be 3x3, got {markers_rob.shape}.")

    observed = np.array([np.asarray(m, dtype=float).reshape(3) for m in (M1, M2, M3)])
    F_MRI_from_mar = construct_marker_frame(*observed)   # raises first if degenerate

    spacing_error = np.abs(_marker_spacings(observed) - _marker_spacings(markers_rob))
    if spacing_error.max() > CONGRUENCY_TOL_MM:
        warnings.warn(f"Observed marker spacing differs from nominal by up to "
                      f"{spacing_error.max():.3f} mm (> {CONGRUENCY_TOL_MM} mm).")

    F_mar_from_MRI = invert_transform(F_MRI_from_mar)
    F_rob_from_mar = construct_marker_frame(*markers_rob)
    F_rob_from_MRI = F_rob_from_mar @ F_mar_from_MRI     # right-to-left: MRI -> mar -> rob
    if return_intermediate:
        return F_rob_from_MRI, F_rob_from_mar, F_mar_from_MRI
    return F_rob_from_MRI


def validate_transform(F, tol=TOL_ORTHO):
    """
    Check that F is a valid 4x4 rigid transform.

    Returns dict: determinant, orthogonality_error (max|R^T R - I|),
    inverse_error (max|F inv(F) - I|), bottom_row_error, is_valid (bool).
    Raises ValueError if F is not 4x4.
    """
    F = _check_homogeneous_shape(F)
    R = F[:3, :3]
    ortho_err = float(np.max(np.abs(R.T @ R - np.eye(3))))
    det = float(np.linalg.det(R))
    inv_err = float(np.max(np.abs(F @ invert_transform(F) - np.eye(4))))
    bottom_err = float(np.max(np.abs(F[3, :] - np.array([0.0, 0.0, 0.0, 1.0]))))
    is_valid = (ortho_err < tol) and (abs(det - 1.0) < tol) and (inv_err < tol) and (bottom_err < tol)
    return {"determinant": det, "orthogonality_error": ortho_err, "inverse_error": inv_err,
            "bottom_row_error": bottom_err, "is_valid": bool(is_valid)}


# --------------------------------------------------------------------------- #
# Ground-truth tests
# --------------------------------------------------------------------------- #
# Hand-computed (independent of this module) test data.  Each case gives
#   F_rob_from_MRI (expected), the MRI coordinates of M1,M2,M3 obtained on paper from
#   p_MRI = R^T (p_rob - t), and an extra point not used for registration.
_P_EXTRA_ROB = np.array([10.0, -55.0, 40.0])   # not a marker (= phantom target T3, in the workspace)

_TEST_CASES = [
    {
        "name": "Test 1 - pure translation",
        "purpose": "Checks translation and transformation direction: p_rob = p_MRI + t, so p_MRI = p_rob - t.",
        "F_expected": np.array([[1, 0, 0, 10],
                                [0, 1, 0, 20],
                                [0, 0, 1, 30],
                                [0, 0, 0, 1]], dtype=float),
        # p_MRI = p_rob - (10, 20, 30)
        "markers_MRI_by_hand": np.array([[-10.0, -80.0, -130.0],
                                         [-10.0, -20.0, -130.0],
                                         [-10.0, -30.0, -50.0]]),
        "extra_MRI_by_hand": np.array([0.0, -75.0, 10.0]),
    },
    {
        "name": "Test 2 - pure rotation (90 deg about z)",
        "purpose": "Checks the rotation block and axis/column convention: R takes x->y, y->-x, z->z; p_MRI = R^T p_rob.",
        "F_expected": np.array([[0, -1, 0, 0],
                                [1, 0, 0, 0],
                                [0, 0, 1, 0],
                                [0, 0, 0, 1]], dtype=float),
        # R^T (a, b, c) = (b, -a, c)
        "markers_MRI_by_hand": np.array([[-60.0, 0.0, -100.0],
                                         [0.0, 0.0, -100.0],
                                         [-10.0, 0.0, -20.0]]),
        "extra_MRI_by_hand": np.array([-55.0, -10.0, 40.0]),
    },
    {
        "name": "Test 3 - combined general rotation and translation",
        "purpose": ("Checks composition R,t together with a rotation that mixes all three axes "
                    "(120 deg about (1,1,1): x->y, y->z, z->x), so R^T (a,b,c) = (b,c,a)."),
        "F_expected": np.array([[0, 0, 1, -15],
                                [1, 0, 0, 25],
                                [0, 1, 0, 40],
                                [0, 0, 0, 1]], dtype=float),
        # p_MRI = R^T (p_rob - (-15, 25, 40));  R^T (a,b,c) = (b,c,a)
        "markers_MRI_by_hand": np.array([[-85.0, -140.0, 15.0],
                                         [-25.0, -140.0, 15.0],
                                         [-35.0, -60.0, 15.0]]),
        "extra_MRI_by_hand": np.array([-80.0, 0.0, 25.0]),
    },
]


def _matrix_text(M):
    return np.array2string(np.asarray(M), precision=6, suppress_small=True, floatmode="fixed",
                           max_line_width=120)


def _run_one_registration_test(case):
    """Run one ground-truth case; return (passed: bool, report_lines: list[str])."""
    F_expected = case["F_expected"]

    # --- observed MRI marker coordinates, generated WITHOUT the module under test ---
    F_MRI_from_rob = np.linalg.inv(F_expected)                       # plain numpy inverse
    markers_MRI = np.array([(F_MRI_from_rob @ np.append(m, 1.0))[:3] for m in MARKERS_ROB])
    extra_MRI = (F_MRI_from_rob @ np.append(_P_EXTRA_ROB, 1.0))[:3]
    hand_ok = (np.allclose(markers_MRI, case["markers_MRI_by_hand"], atol=1e-9) and
               np.allclose(extra_MRI, case["extra_MRI_by_hand"], atol=1e-9))

    # --- module under test ---
    F_computed = compute_mri_to_robot(*markers_MRI)
    diff = F_computed - F_expected
    props = validate_transform(F_computed)

    translation_error = float(np.linalg.norm(F_computed[:3, 3] - F_expected[:3, 3]))
    rotation_error_deg = rotation_angle_deg(F_computed[:3, :3] @ F_expected[:3, :3].T)
    markers_back = transform_point(F_computed, markers_MRI)
    marker_error = float(np.max(np.linalg.norm(markers_back - MARKERS_ROB, axis=1)))
    extra_back = transform_point(F_computed, extra_MRI)
    extra_error = float(np.linalg.norm(extra_back - _P_EXTRA_ROB))

    checks = {
        "hand-computed MRI markers match numpy ground truth": hand_ok,
        "np.allclose(F_computed, F_expected, atol=1e-9)": np.allclose(F_computed, F_expected, atol=TOL_MATRIX),
        "valid rigid transform (R^T R = I, det = +1, F inv(F) = I)": props["is_valid"],
        f"translation error < {TOL_MM} mm": translation_error < TOL_MM,
        f"rotation error < {TOL_DEG} deg": rotation_error_deg < TOL_DEG,
        f"marker position error < {TOL_MM} mm": marker_error < TOL_MM,
        f"independent test-point error < {TOL_MM} mm": extra_error < TOL_MM,
    }
    passed = all(checks.values())

    lines = [case["name"], "-" * len(case["name"]), "Purpose: " + case["purpose"], ""]
    lines.append("Nominal markers in F_rob (mm), rows M1, M2, M3:")
    lines.append(_matrix_text(MARKERS_ROB))
    lines.append("Input: observed MRI marker coordinates (mm), rows M1, M2, M3:")
    lines.append(_matrix_text(markers_MRI))
    lines.append("Expected F_rob_from_MRI:")
    lines.append(_matrix_text(F_expected))
    lines.append("Computed F_rob_from_MRI:")
    lines.append(_matrix_text(F_computed))
    lines.append("Difference (computed - expected):")
    lines.append(_matrix_text(diff))
    lines.append(f"Maximum absolute matrix error : {np.max(np.abs(diff)):.3e}")
    lines.append(f"Rotation determinant          : {props['determinant']:.12f}")
    lines.append(f"Orthogonality error max|R'R-I|: {props['orthogonality_error']:.3e}")
    lines.append(f"Inverse error max|F inv(F)-I| : {props['inverse_error']:.3e}")
    lines.append(f"Translation error             : {translation_error:.3e} mm")
    lines.append(f"Rotation error                : {rotation_error_deg:.3e} deg")
    lines.append(f"Max marker position error     : {marker_error:.3e} mm")
    lines.append(f"Independent test point p_rob  : {_P_EXTRA_ROB} -> observed p_MRI {extra_MRI}")
    lines.append(f"Independent test-point error  : {extra_error:.3e} mm")
    for label, ok in checks.items():
        lines.append(f"  [{'PASS' if ok else 'FAIL'}] {label}")
    lines.append(f"RESULT: {'PASS' if passed else 'FAIL'}")
    lines.append("")
    return passed, lines


def _run_robustness_checks():
    """Degenerate-input checks (coincident, collinear, wrong shape, bad matrices)."""
    checks = {}

    def raises(func, *args):
        try:
            func(*args)
        except ValueError:
            return True
        return False

    checks["coincident markers raise ValueError"] = raises(
        compute_mri_to_robot, [1, 2, 3], [1, 2, 3], [4, 5, 6])
    checks["collinear markers raise ValueError"] = raises(
        compute_mri_to_robot, [0, 0, 0], [1, 1, 1], [2, 2, 2])
    checks["nearly collinear markers raise ValueError"] = raises(
        compute_mri_to_robot, [0, 0, 0], [100, 0, 0], [200, 0.01, 0])
    checks["non-4x4 transform rejected by validate_transform"] = raises(validate_transform, np.eye(3))
    checks["non-3x3 rotation rejected by construct_transform"] = raises(construct_transform, np.eye(4), [0, 0, 0])
    checks["non-3-vector point rejected by transform_point"] = raises(transform_point, np.eye(4), [1, 2])
    reflection = np.diag([1.0, 1.0, -1.0, 1.0])
    checks["reflection (det = -1) flagged invalid"] = not validate_transform(reflection)["is_valid"]
    scaled = np.diag([2.0, 1.0, 1.0, 1.0])
    checks["non-orthogonal matrix flagged invalid"] = not validate_transform(scaled)["is_valid"]
    bad_bottom = np.eye(4)
    bad_bottom[3, 0] = 0.5
    checks["bad homogeneous bottom row flagged invalid"] = not validate_transform(bad_bottom)["is_valid"]
    # direction vectors ignore translation, points do not
    F = construct_transform(np.eye(3), [1, 2, 3])
    checks["transform_vector ignores translation (w = 0)"] = np.allclose(transform_vector(F, [1, 0, 0]), [1, 0, 0])
    checks["transform_point applies translation (w = 1)"] = np.allclose(transform_point(F, [1, 0, 0]), [2, 2, 3])
    # extra generality check (not one of the three hand-computed tests): arbitrary-angle rotation
    ax, az = np.radians(30.0), np.radians(15.0)
    Rx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]])
    Rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    F_general = construct_transform(Rz @ Rx, [7.0, -3.0, 12.0])            # F_rob_from_MRI, 30 deg about x then 15 about z
    markers_general = np.array([(np.linalg.inv(F_general) @ np.append(m, 1.0))[:3] for m in MARKERS_ROB])
    checks["non-axis-aligned rotation (Rz15 Rx30) + translation recovered (1e-9)"] = np.allclose(
        compute_mri_to_robot(*markers_general), F_general, atol=TOL_MATRIX)
    # congruency warning for inconsistent marker geometry
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        compute_mri_to_robot(M1_ROB, M2_ROB + [0, 10, 0], M3_ROB)
    checks["inconsistent marker spacing triggers warning"] = len(caught) > 0
    return checks


def run_registration_tests(save=True, verbose=True):
    """
    Run the three ground-truth tests + robustness checks.

    Prints a report and saves it to results/registration_tests.txt.
    Returns True if every test passed.
    """
    lines = ["PART 1: MRI-TO-ROBOT TRANSFORMATION - GROUND-TRUTH TESTS", "=" * 56,
             "Frame chain: F_rob_from_MRI = F_rob_from_mar @ F_mar_from_MRI",
             "Units: mm.  Tolerances: matrix 1e-9, position 1e-9 mm, rotation 1e-6 deg.", ""]
    all_passed = True
    summary = []
    for case in _TEST_CASES:
        passed, case_lines = _run_one_registration_test(case)
        lines.extend(case_lines)
        summary.append((case["name"], passed))
        all_passed &= passed

    lines += ["Robustness checks", "-----------------"]
    for label, ok in _run_robustness_checks().items():
        lines.append(f"  [{'PASS' if ok else 'FAIL'}] {label}")
        all_passed &= bool(ok)
    lines.append("")
    lines.append("SUMMARY")
    for name, passed in summary:
        lines.append(f"  {name}: {'PASS' if passed else 'FAIL'}")
    lines.append(f"OVERALL: {'PASS' if all_passed else 'FAIL'}")

    text = "\n".join(lines)
    if verbose:
        print(text)
    if save:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        with open(os.path.join(RESULTS_DIR, "registration_tests.txt"), "w", encoding="utf-8") as f:
            f.write(text + "\n")
    return all_passed


if __name__ == "__main__":
    run_registration_tests()
