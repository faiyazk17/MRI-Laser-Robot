"""Run every section of the assignment and write results/."""

import sys

from calibration import run_calibration_tests
from kinematics import run_kinematics_tests
from marker_localization import run_marker_localization_tests
from max_tre import run_max_tre_analysis
from phantom_workflow import run_phantom_workflow
from registration import run_registration_tests
from targeting_error import run_targeting_error_simulation
from workspace import run_workspace_analysis


def main():
    outcomes = {}

    print("PART 1: MRI-TO-ROBOT TRANSFORM")
    outcomes["Part 1 registration"] = run_registration_tests()

    print("\nPART 2: WORKSPACE ANALYSIS")
    outcomes["Part 2 workspace"] = run_workspace_analysis()

    print("\nPART 3: ROBOT KINEMATICS")
    outcomes["Part 3 kinematics"] = run_kinematics_tests()

    print("\nPART 4: MAXIMUM TARGETING ERROR")
    outcomes["Part 4 max TRE"] = run_max_tre_analysis()

    print("\nPART 5: NEEDLE CALIBRATION (M4)")
    outcomes["Part 5 needle calibration"] = run_calibration_tests()

    print("\nPART 6: MRI MARKER LOCALIZATION")
    outcomes["Part 6 marker localization"] = run_marker_localization_tests()

    print("\nPART 7: TARGETING ERROR SIMULATION")
    outcomes["Part 7 targeting error"] = run_targeting_error_simulation()

    print("\nPART 8: PHANTOM TARGETING WORKFLOW")
    outcomes["Part 8 phantom workflow"] = run_phantom_workflow()

    print("\nSUMMARY")
    for name, ok in outcomes.items():
        print(f"  {name}: {'PASS' if ok else 'FAIL'}")
    print("Results saved in the results/ folder.")
    return 0 if all(outcomes.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
