"""
marker_localization.py -- MRI marker localization from frequency-encoded projections
(assignment section "MARKER LOCALIZATION", p.4-5).

Method
------
1. Peak detection on each of the X, Y, Z frequency-encoded signals (250 samples, 1 mm
   isotropic FOV).  Local maxima above an adaptive amplitude floor are refined with a
   3-point parabolic sub-sample fit.  Peaks wider than one 5 mm marker (FWHM >= 9 mm)
   are split by subtracting a primary Gaussian lobe and re-detecting the residual, to
   resolve overlapping projections.
2. Peak pruning: keep a peak if amp >= 0.25 or amp >= 0.25 * max_amp on that axis
   (and amp >= 0.15).  At most three peaks per axis.  Weak coil-sensitivity peaks are
   retained when they clear the relative floor; noise spikes on a strong axis are dropped.
3. Marker association: every combination of one X, one Y and one Z peak is a candidate
   3D point (the same 1D peak may be reused when markers share a coordinate).  Triads
   are scored against the known rigid marker spacings in F_rob.  When an axis has only
   two peaks for three markers (overlap), solutions that use BOTH peaks are preferred —
   the secondary peak is assigned to the "middle" marker along a fully resolved axis
   (three distinct peaks), matching the geometry that all three markers lie in the
   robot YZ plane (identical X in F_rob) so two markers often share a projection.

Ground-truth poses (F_MRI_from_rob, robot placed then rotated in the scanner)
-----------------------------------------------------------------------------
Case 1  identity
Case 2  Rx(+30°)
Case 3  filename Case-3-rx30_ry30.csv  = Ry(+30°) @ Rx(+30°)   [PDF "Case-4"]
Case 4  filename Case-4-rx30_rz15.csv  = Rz(+15°) @ Rx(+30°)   [PDF "Case-3"]
(The CSV filenames encode the transform; PDF case numbers 3/4 are swapped relative to
the files.)

Importing this module has no side effects.
"""

import os
import warnings
from itertools import combinations, permutations, product

import numpy as np
from matplotlib.figure import Figure

from kinematics import rotation_x, rotation_y, rotation_z
from registration import (MARKERS_ROB, _marker_spacings, compute_mri_to_robot,
                          construct_transform, transform_point)

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Marker-Localization-Test-Data")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

NOMINAL_SPACING = _marker_spacings(MARKERS_ROB)   # (|M1M2|, |M1M3|, |M2M3|)
SPACING_TOL_MM = 6.0                              # accept triad if max spacing residual <= this
ABS_PEAK_FLOOR = 0.15                             # minimum normalised amplitude to consider
STRONG_PEAK_AMP = 0.25                            # "strong" peak absolute threshold
REL_PEAK_FRAC = 0.25                              # keep if amp >= REL_PEAK_FRAC * max_amp
MAX_PEAKS_PER_AXIS = 3
MIN_PEAK_SEP_MM = 3.0
WIDE_PEAK_FWHM_MM = 9.0                           # split if broader than ~one marker
VALIDATION_TOL_MM = 5.0                           # pass if every marker is within this of GT

CASE_FILES = {
    "Case-1": "Case-1-ideal_home.csv",
    "Case-2": "Case-2-rx30.csv",
    "Case-3": "Case-3-rx30_ry30.csv",   # filename: Ry@Rx  (PDF labels this Case-4)
    "Case-4": "Case-4-rx30_rz15.csv",   # filename: Rz@Rx  (PDF labels this Case-3)
}


def case_pose_F_MRI_from_rob(case_id):
    """
    4x4 F_MRI_from_rob for a named test case (matches the CSV filename transforms).
    Composition is applied right-to-left: 'first Rx then Rz' -> Rz @ Rx.
    """
    if case_id == "Case-1":
        R = np.eye(3)
    elif case_id == "Case-2":
        R = rotation_x(30.0)
    elif case_id == "Case-3":
        R = rotation_y(30.0) @ rotation_x(30.0)
    elif case_id == "Case-4":
        R = rotation_z(15.0) @ rotation_x(30.0)
    else:
        raise ValueError(f"Unknown case_id {case_id!r}.")
    return construct_transform(R, np.zeros(3))


def predicted_markers_MRI(case_id):
    """Ground-truth M1,M2,M3 in F_MRI [mm] for the named case.  Returns (3,3) rows."""
    return transform_point(case_pose_F_MRI_from_rob(case_id), MARKERS_ROB)


# --------------------------------------------------------------------------- #
# Peak detection
# --------------------------------------------------------------------------- #
def _parabolic_refine(signal, i, positions):
    """Sub-sample peak position/amplitude from samples i-1,i,i+1."""
    y0, y1, y2 = float(signal[i - 1]), float(signal[i]), float(signal[i + 1])
    denom = y0 - 2.0 * y1 + y2
    delta = 0.0 if abs(denom) < 1e-12 else float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
    dx = float(positions[1] - positions[0])
    pos = float(positions[i] + delta * dx)
    amp = float(y1 - 0.25 * (y0 - y2) * delta)
    return pos, max(amp, y1)


def detect_raw_peaks(signal, positions, abs_thr=0.12, min_sep=MIN_PEAK_SEP_MM):
    """
    Local maxima of `signal` above abs_thr, with parabolic refinement and non-maximum
    suppression by min_sep [mm].  Returns list of (position, amplitude, index) sorted by amp desc.
    """
    signal = np.asarray(signal, dtype=float)
    positions = np.asarray(positions, dtype=float)
    noise = float(np.median(signal))
    thr = max(abs_thr, noise + 0.05)
    cands = []
    for i in range(1, len(signal) - 1):
        if signal[i] >= signal[i - 1] and signal[i] >= signal[i + 1] and signal[i] >= thr:
            p, a = _parabolic_refine(signal, i, positions)
            cands.append((p, a, i))
    cands.sort(key=lambda t: -t[1])
    kept = []
    for c in cands:
        if all(abs(c[0] - k[0]) >= min_sep for k in kept):
            kept.append(c)
    return kept


def split_wide_peaks(signal, positions, peaks, width_thr=WIDE_PEAK_FWHM_MM):
    """
    If a peak's FWHM exceeds width_thr, treat it as two overlapping markers: subtract a
    Gaussian lobe at the primary peak and re-detect a residual peak in the same window.
    """
    signal = np.asarray(signal, dtype=float)
    positions = np.asarray(positions, dtype=float)
    out = []
    for p, a, i in peaks:
        half = max(a, signal[i]) * 0.5
        left, right = i, i
        while left > 0 and signal[left] >= half:
            left -= 1
        while right < len(signal) - 1 and signal[right] >= half:
            right += 1
        fwhm = float(positions[min(right, len(positions) - 1)] - positions[max(left, 0)])
        if fwhm >= width_thr and a >= 0.3:
            w0, w1 = max(0, i - 15), min(len(signal), i + 16)
            wpos = positions[w0:w1]
            wsig = signal[w0:w1]
            sigma = max(fwhm / 2.355, 1.5)
            resid = np.clip(wsig - a * np.exp(-0.5 * ((wpos - p) / sigma) ** 2), 0.0, None)
            if resid.max() >= 0.12:
                gi = w0 + int(np.argmax(resid))
                if 0 < gi < len(signal) - 1 and abs(positions[gi] - p) >= 2.5:
                    p2, a2 = _parabolic_refine(signal, gi, positions)
                    out.append((p, a, i))
                    out.append((p2, max(a2, float(resid.max())), gi))
                    continue
        out.append((p, a, i))
    out.sort(key=lambda t: -t[1])
    final = []
    for c in out:
        if all(abs(c[0] - k[0]) >= 2.5 for k in final):
            final.append(c)
    return final


def select_peaks(peaks, max_keep=MAX_PEAKS_PER_AXIS):
    """
    Keep strong / relatively strong peaks only (drops noise on axes that already have a
    clear dominant peak).  Returns list sorted by position ascending.
    """
    if not peaks:
        return []
    peaks = sorted(peaks, key=lambda t: -t[1])
    max_amp = peaks[0][1]
    rel = REL_PEAK_FRAC * max_amp
    chosen = []
    for c in peaks:
        if c[1] >= ABS_PEAK_FLOOR and (c[1] >= STRONG_PEAK_AMP or c[1] >= rel):
            if all(abs(c[0] - k[0]) >= 2.5 for k in chosen):
                chosen.append(c)
        if len(chosen) >= max_keep:
            break
    if not chosen:
        chosen = [peaks[0]]
    return sorted(chosen, key=lambda t: t[0])


def detect_axis_peaks(signal, positions):
    """Full peak pipeline for one frequency-encoding direction.  Returns [(pos, amp), ...]."""
    raw = detect_raw_peaks(signal, positions)
    split = split_wide_peaks(signal, positions, raw)
    selected = select_peaks(split)
    return [(p, a) for p, a, _ in selected]


# --------------------------------------------------------------------------- #
# Association
# --------------------------------------------------------------------------- #
def _spacing_residuals(markers):
    """(max abs residual, RMS residual) of pairwise distances vs nominal [mm]."""
    resid = np.abs(_marker_spacings(markers) - NOMINAL_SPACING)
    return float(np.max(resid)), float(np.sqrt(np.mean(resid ** 2)))


def associate_markers(peaks, amps):
    """
    Label three markers from per-axis peak lists.

    peaks : dict axis -> list of positions
    amps  : dict axis -> {position: amplitude}

    Returns (markers (3,3) rows M1..M3, info dict).

    Scoring (lexicographic, lower tuple wins among spacing-feasible triads):
        (-overlap_bonus, max_spacing_residual, -n_strong_peaks_used, -amplitude_strength, rms)
    overlap_bonus counts axes that have exactly two peaks and where the triad uses both —
    this resolves the Case-4 ambiguity where sharing only the strongest X peak preserves
    distances but ignores a real secondary X peak belonging to M2.
    """
    axes = ("X", "Y", "Z")
    candidates = [np.array([x, y, z], dtype=float)
                  for x in peaks["X"] for y in peaks["Y"] for z in peaks["Z"]]
    if len(candidates) < 3:
        raise ValueError("Fewer than 3 candidate 3D points from the detected peaks.")

    best = None
    best_key = None

    def consider(ordered):
        nonlocal best, best_key
        err, rms = _spacing_residuals(ordered)
        if err > SPACING_TOL_MM:
            return
        strength = sum(amps["X"][m[0]] * amps["Y"][m[1]] * amps["Z"][m[2]] for m in ordered)
        used = {ax: {float(m[i]) for m in ordered} for i, ax in enumerate(axes)}
        n_strong = sum(sum(1 for p in used[ax] if amps[ax][p] >= STRONG_PEAK_AMP) for ax in axes)
        overlap_bonus = sum(1 for ax in axes if len(peaks[ax]) == 2 and len(used[ax]) == 2)
        key = (-overlap_bonus, err, -n_strong, -strength, rms)
        if best_key is None or key < best_key:
            best_key = key
            best = np.asarray(ordered, dtype=float).copy()

    # Constrained generator when one axis is fully resolved (3 peaks) and another is
    # overlapped (2 peaks): extremes along the resolved axis share the dominant overlapped
    # peak; the middle marker takes the secondary peak.  This matches the robot geometry
    # (markers coplanar at x = 0 in F_rob) and prevents a secondary peak from being
    # wrongly assigned to an extreme marker just because that slightly improves spacing.
    resolved = [ax for ax in axes if len(peaks[ax]) >= 3]
    overlapped = [ax for ax in axes if len(peaks[ax]) == 2]
    used_constrained = False
    if resolved and overlapped:
        r_ax, o_ax = resolved[0], overlapped[0]
        r_idx, o_idx = axes.index(r_ax), axes.index(o_ax)
        other = [ax for ax in axes if ax not in (r_ax, o_ax)][0]
        other_idx = axes.index(other)
        dominant, secondary = sorted(peaks[o_ax], key=lambda p: -amps[o_ax][p])[:2]
        for r_assign in permutations(sorted(peaks[r_ax])[:3]):
            order = np.argsort(r_assign)
            o_vals = [None, None, None]
            o_vals[int(order[0])] = dominant
            o_vals[int(order[2])] = dominant
            o_vals[int(order[1])] = secondary
            for other_assign in product(peaks[other], repeat=3):
                pts = np.zeros((3, 3))
                for mi in range(3):
                    pts[mi, r_idx] = r_assign[mi]
                    pts[mi, o_idx] = o_vals[mi]
                    pts[mi, other_idx] = other_assign[mi]
                for lab in permutations(range(3)):
                    consider(pts[list(lab)])
        used_constrained = best is not None

    # Unconstrained combinatorial search when the constrained path does not apply
    # (or failed to find a spacing-feasible triad).
    if not used_constrained:
        for i, j, k in combinations(range(len(candidates)), 3):
            trio = np.stack([candidates[i], candidates[j], candidates[k]])
            for perm in permutations(range(3)):
                consider(trio[list(perm)])

    if best is None:
        raise ValueError("No marker triad matched the nominal spacings within tolerance.")
    info = {"score_key": best_key, "spacing_residuals_mm": _spacing_residuals(best),
            "used_overlap_constraint": used_constrained}
    return best, info


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def load_frequency_csv(path):
    """Load a marker CSV.  Returns positions (N,), signals dict {'X','Y','Z'} -> (N,)."""
    data = np.genfromtxt(path, delimiter=",", names=True)
    positions = np.asarray(data["position_mm"], dtype=float)
    signals = {ax: np.asarray(data[ax], dtype=float) for ax in ("X", "Y", "Z")}
    return positions, signals


def localize_markers_from_signals(positions, signals):
    """
    Localize M1,M2,M3 from frequency-encoded signals.

    Returns dict with:
        markers (3,3), peaks (axis -> [(pos, amp)]), association info.
    """
    peaks, amps = {}, {}
    for ax in ("X", "Y", "Z"):
        detected = detect_axis_peaks(signals[ax], positions)
        peaks[ax] = [p for p, _ in detected]
        amps[ax] = {p: a for p, a in detected}
    markers, info = associate_markers(peaks, amps)
    return {"markers": markers, "peaks": {ax: list(zip(peaks[ax], [amps[ax][p] for p in peaks[ax]]))
                                          for ax in ("X", "Y", "Z")},
            "info": info}


def localize_markers_from_csv(path):
    """Convenience: load CSV and localize.  Returns the dict from localize_markers_from_signals."""
    positions, signals = load_frequency_csv(path)
    result = localize_markers_from_signals(positions, signals)
    result["path"] = path
    return result


# --------------------------------------------------------------------------- #
# Figures / driver
# --------------------------------------------------------------------------- #
def plot_case_signals(case_id, result, predicted, path=None):
    """Plot X/Y/Z signals with detected peaks and predicted / estimated marker coords."""
    path = os.path.join(RESULTS_DIR, f"marker_loc_{case_id.lower()}.png") if path is None else path
    csv_path = os.path.join(DATA_DIR, CASE_FILES[case_id])
    positions, signals = load_frequency_csv(csv_path)
    fig = Figure(figsize=(12, 8), layout="constrained")
    est = result["markers"]
    for i, ax_name in enumerate(("X", "Y", "Z")):
        ax = fig.add_subplot(3, 1, i + 1)
        ax.plot(positions, signals[ax_name], color="0.35", lw=1.0, label="signal")
        for p, a in result["peaks"][ax_name]:
            ax.plot(p, a, "v", color="tab:orange", ms=8, label="detected peak" if p == result["peaks"][ax_name][0][0] else None)
        for m, color, name in zip(range(3), ("tab:red", "tab:green", "tab:blue"), ("M1", "M2", "M3")):
            ax.axvline(predicted[m, i], color=color, ls="--", lw=1.0, alpha=0.8,
                       label=f"{name} predicted" if i == 0 else None)
            ax.axvline(est[m, i], color=color, ls="-", lw=1.2, alpha=0.5,
                       label=f"{name} estimated" if i == 0 else None)
        ax.set_ylabel(f"{ax_name} amp")
        ax.set_xlim(positions[0], positions[-1])
        ax.grid(alpha=0.3)
        if i == 0:
            ax.legend(fontsize=7, ncol=4, loc="upper right")
            ax.set_title(f"{case_id}: frequency-encoded projections")
        if i == 2:
            ax.set_xlabel("position [mm]")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=140)
    return path


def run_marker_localization_tests(save=True, verbose=True, make_figures=True):
    """
    Run all four provided CSV cases against precomputed ground-truth marker positions.
    Writes results/marker_localization_results.txt and per-case figures.  Returns True if
    every marker of every case is within VALIDATION_TOL_MM of its prediction.
    """
    lines = [
        "MRI MARKER LOCALIZATION", "=" * 24,
        "Peak detection: parabolic sub-sample local maxima; wide-peak split; adaptive amplitude gate.",
        "Association: rigid spacing match to MARKERS_ROB with overlap-bonus for 2-peak axes.",
        f"Validation tolerance: {VALIDATION_TOL_MM:.1f} mm per marker.",
        "",
        "Note: CSV Case-3 filename is Rx30+Ry30 (PDF Case-4); CSV Case-4 is Rx30+Rz15 (PDF Case-3).",
        "",
    ]
    checks = {}
    fig_paths = []

    for case_id, filename in CASE_FILES.items():
        csv_path = os.path.join(DATA_DIR, filename)
        predicted = predicted_markers_MRI(case_id)
        result = localize_markers_from_csv(csv_path)
        est = result["markers"]
        err = np.linalg.norm(est - predicted, axis=1)
        ok = bool(np.all(err <= VALIDATION_TOL_MM))
        checks[f"{case_id}: all markers within {VALIDATION_TOL_MM:.0f} mm of GT"] = ok

        # registration sanity: recovered F should map predicted MRI markers near MARKERS_ROB
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            F = compute_mri_to_robot(*est)
        back = transform_point(F, est)
        back_err = np.linalg.norm(back - MARKERS_ROB, axis=1)

        lines += [
            f"{case_id}  ({filename})",
            f"  pose F_MRI_from_rob : see case_pose_F_MRI_from_rob('{case_id}')",
            "  predicted markers MRI [mm]:",
            f"    M1 {np.round(predicted[0], 3)}",
            f"    M2 {np.round(predicted[1], 3)}",
            f"    M3 {np.round(predicted[2], 3)}",
            "  estimated markers MRI [mm]:",
            f"    M1 {np.round(est[0], 3)}",
            f"    M2 {np.round(est[1], 3)}",
            f"    M3 {np.round(est[2], 3)}",
            f"  per-marker error [mm] : {np.round(err, 3)}   max = {err.max():.3f}   mean = {err.mean():.3f}",
            f"  detected peaks X : {[(round(p, 2), round(a, 2)) for p, a in result['peaks']['X']]}",
            f"  detected peaks Y : {[(round(p, 2), round(a, 2)) for p, a in result['peaks']['Y']]}",
            f"  detected peaks Z : {[(round(p, 2), round(a, 2)) for p, a in result['peaks']['Z']]}",
            f"  spacing residual (max, rms) [mm] : {tuple(round(v, 3) for v in result['info']['spacing_residuals_mm'])}",
            f"  registration back-proj error to MARKERS_ROB [mm] : max {back_err.max():.3f}",
            f"  [{'PASS' if ok else 'FAIL'}]",
            "",
        ]
        if make_figures:
            fig_paths.append(plot_case_signals(case_id, result, predicted))

    passed = all(checks.values())
    lines.append("Checks:")
    for label, ok in checks.items():
        lines.append(f"  [{'PASS' if ok else 'FAIL'}] {label}")
    lines.append(f"OVERALL: {'PASS' if passed else 'FAIL'}")
    if fig_paths:
        lines += ["", "Figures:"] + [f"  {os.path.relpath(p)}" for p in fig_paths]

    text = "\n".join(lines)
    if verbose:
        print(text)
    if save:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        with open(os.path.join(RESULTS_DIR, "marker_localization_results.txt"), "w", encoding="utf-8") as f:
            f.write(text + "\n")
    return passed


if __name__ == "__main__":
    run_marker_localization_tests()
