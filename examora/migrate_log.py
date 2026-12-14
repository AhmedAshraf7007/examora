"""
migrate_log.py
==============
Convert the old mixed-format exam_violations.csv into the current event-log
schema. The source file is only read; the destination must not exist yet.

Run:  python -m examora.migrate_log [--source exam_violations.csv]
                                    [--destination logs/legacy_events_migrated.csv]
"""

import argparse
import sys
from pathlib import Path

from .config import PROJECT_ROOT
from .events import migrate_legacy_log


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Migrate the legacy event log")
    parser.add_argument("--source", type=Path, default=PROJECT_ROOT / "exam_violations.csv")
    parser.add_argument("--destination", type=Path,
                        default=PROJECT_ROOT / "logs" / "legacy_events_migrated.csv")
    args = parser.parse_args(argv)
    try:
        count = migrate_legacy_log(args.source, args.destination)
    except (FileNotFoundError, FileExistsError) as exc:
        print(f"[ERROR] {exc}")
        return 1
    print(f"Migrated {count} rows from {args.source} to {args.destination}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
