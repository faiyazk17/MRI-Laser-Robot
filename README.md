# MRI-Guided Robotic Focal Laser Ablation

A mathematical modeling and simulation framework for a 3-DOF MRI-guided prostate focal laser ablation robot. Built with `Python`, `NumPy`, and `Matplotlib`, it covers MRI-to-robot fiducial registration, analytical workspace analysis, forward/inverse kinematics with coupled needle spin, needle deflection calibration, frequency-encoded MRI marker localization, spatial Target Registration Error (TRE) mapping, and an end-to-end phantom targeting workflow.

![Robot Workspace and Prostate Coverage](assets/workspace_3d.png)

## Why This Matters

Focal laser ablation treats prostate cancer by heating and destroying only the tumour, not removing the whole prostate. This can spare patients side effects such as incontinence and impotence. Done inside an MRI scanner, the procedure lets clinicians see both the tumour and the heat as it spreads. A small robot inside the scanner bore can place the laser needle more precisely than a human hand in that cramped space. The robot only helps, though, if it can reach the tumour and knows exactly where it is relative to the MRI images.

## The Questions It Explores

**Can this robot design reach the entire prostate, and how accurately must the MRI locate the robot's markers for the ablation to fully destroy a lesion?**

The project answers this with a full mathematical model of the robot and its registration to the scanner:

1. **Reachability:** Using forward and inverse kinematics, it works out the joint ranges needed to cover the whole prostate and checks phantom targets against the robot's joint limits.
2. **Error budget:** A 12 mm ablation zone has to completely cover a 6 mm lesion, so the needle can be off by at most **3 mm**.
3. **Required imaging accuracy:** By simulating noisy marker measurements across the workspace, it finds where targeting is worst and shows that the MRI must locate markers to within about **0.60 mm** to keep error inside that 3 mm budget.
4. **Working from raw scanner data:** It locates the robot's markers directly from MRI readout signals and identifies which marker is which.

## Key Capabilities

- **MRI-to-Robot Registration** (`registration.py`) — 3-marker orthonormal frame construction and homogeneous transform chain `F_rob_from_MRI = F_rob_from_mar @ F_mar_from_MRI` with ground-truth validation.
- **Workspace & Kinematics** (`workspace.py`, `kinematics.py`) — Analytical joint-range derivation over the prostate volume, forward/inverse kinematics for joints `(d, theta, s)` with fixed 45° needle inclination and coupled spin `phi = 360 * s / 5°`, plus joint-limit verification.
- **Clinical Error Budget** (`max_tre.py`) — Derives the maximum allowable targeting error (`maxTRE = 3.0 mm`) from a 12 mm ablation zone vs. 6 mm lesion diameter.
- **Needle Deflection Calibration** (`calibration.py`) — Recovers actual needle inclination and deflection trajectory from M4 fiducial observations.
- **Frequency-Encoded Marker Localization** (`marker_localization.py`) — Peak detection and rigid fiducial association directly from MRI scanner readout CSVs (`Marker-Localization-Test-Data/`), achieving ~1.7–2.8 mm mean error across all 4 test cases.
- **TRE & Max-MLE Analysis** (`targeting_error.py`) — Identifies best- and worst-case TRE locations across the prostate workspace, sweeps isotropic Gaussian marker noise `sigma`, and determines the maximum allowable Marker Localization Error (`maxMLE ≈ 0.60 mm`).
- **Phantom Targeting Workflow** (`phantom_workflow.py`) — Solves IK for phantom targets T1–T3, predicts carriage-mounted marker poses `T(d) @ Rz(theta) @ MARKERS_ROB`, and renders 3D surgical scenes.

## Visual Highlights

| Phantom Targeting Scene | TRE vs. Marker Noise (`sigma`) | Needle Deflection Calibration |
| :---: | :---: | :---: |
| ![Phantom 3D Workflow](assets/phantom_workflow_3d.png) | ![TRE vs Sigma](assets/targeting_error_tre_vs_sigma.png) | ![Calibration Trajectory](assets/calibration_trajectory.png) |

## Architecture

| Module | Responsibility |
| :--- | :--- |
| `registration.py` | 3-marker frame construction & MRI-to-robot rigid transform |
| `workspace.py` | Analytical joint ranges, prostate sampling, 3D/cross-section plots |
| `kinematics.py` | Forward/inverse kinematics, coupled needle spin, joint-limit checks |
| `max_tre.py` | Clinical targeting error budget (`R_abl − R_les = 3 mm`) |
| `calibration.py` | Needle angle & deflection calibration from M4 measurements |
| `marker_localization.py` | Frequency-encoded peak detection + rigid association on 4 scanner CSV cases |
| `targeting_error.py` | Spatial TRE mapping, Gaussian `sigma` sweep, `maxMLE` calculation |
| `phantom_workflow.py` | End-to-end IK, predicted marker poses, and 3D scene visualization for T1–T3 |
| `main.py` | Executes the complete pipeline and writes reports/figures to `results/` |

## Quickstart

```bash
pip install -r requirements.txt
python main.py          # ~1-2 min; runs all modules, prints reports, saves figures to results/
```

Every module is import-safe (no side effects on import) and can also be run individually:

```bash
python kinematics.py
python marker_localization.py
python targeting_error.py
python phantom_workflow.py
```

## Coordinate & Kinematic Conventions

- **Transforms:** `F_A_from_B` maps frame `B` into frame `A` (`p_A = F_A_from_B @ p_B`); right-handed 4×4 homogeneous matrices; composition right-to-left.
- **Units:** millimetres (`mm`) and degrees (`deg`) at all public interfaces.
- **Robot Frame `F_rob`:** origin at shaft center, `+z` along shaft, `+y` up, `x = y × z`; needle lies in the `yz` plane at α = 45°.
- **Joints `(d, theta, s)`:** translation `d` along `+z` [mm], rotation `theta` about `+z` [deg], insertion `s` along needle axis [mm], coupled spin `phi = 360 * s / 5` [deg].
