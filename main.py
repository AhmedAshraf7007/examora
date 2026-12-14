"""
Examora student face verification - entry point.

    python main.py            start the pre-exam verification and monitoring
    python main.py --help     list command-line options

See README.md for setup, controls and limitations.
"""

import sys

from examora.app import main

if __name__ == "__main__":
    sys.exit(main())
