"""
Examora PROGRAM 1 - pre-exam face verification + anti-spoofing.

    python pre_exam_verification.py          verify, then exit
    python pre_exam_verification.py --help   options

Exit code 0 = verified (True), 1 = not verified (False). A JSON result line is
printed on exit. This is a local result only; it does not grant exam access.
"""

import sys

from examora.programs.pre_exam import main

if __name__ == "__main__":
    sys.exit(main())
