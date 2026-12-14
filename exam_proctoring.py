"""
Examora PROGRAM 2 - AI proctoring during the exam (independent of Program 1).

    python exam_proctoring.py                 run until Q (or the exam is terminated)
    python exam_proctoring.py --test-mode     random identity check every 60 s instead of 300 s
    python exam_proctoring.py --help          options
"""

import sys

from examora.programs.exam_proctoring import main

if __name__ == "__main__":
    sys.exit(main())
