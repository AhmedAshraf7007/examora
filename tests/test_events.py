import csv
import threading
import unittest

from tests.helpers import TempDirMixin

from examora.events import (EVENT_CATEGORIES, FIELDS, Category, EventLogger, EventType,
                            convert_legacy_rows, migrate_legacy_log, read_events)

LEGACY_SAMPLE = """Timestamp,Event,Details
2026-10-16T19:26:38,No face detected,Violation count: 1
2026-10-16T19:26:44,Identity mismatch,Violation count: 2
2026-10-16T19:37:08,Monitoring stopped,Stopped by user
2026-10-16 20:01:17,SESSION_STARTED,INFO,,Application started; waiting for initial verification
2026-10-16 20:01:20,INITIAL_VERIFICATION,VERIFICATION,VERIFIED,"#1 VERIFIED/OK: distance=0.475, threshold=0.680"
2026-10-16 20:24:51,NO_FACE_PERSISTENT,VIOLATION,,No face detected for at least 5s
2026-10-16 20:28:39,SOMETHING_NEW,INFO,,unknown event
"""


class EventLoggerTests(TempDirMixin, unittest.TestCase):
    def test_every_event_type_has_a_category(self):
        valid = {Category.INFO, Category.CHECK, Category.INCIDENT, Category.TECHNICAL}
        for event in EventType:
            self.assertIn(EVENT_CATEGORIES[event], valid, event)

    def test_writes_header_and_rows(self):
        path = self.tmp / "logs" / "events.csv"
        logger = EventLogger(path, session_id="S1", echo=False)
        logger.log(EventType.LIVENESS_PASS, "ok", "LIVE", 0.91234, "PRE_EXAM")
        logger.log(EventType.CAMERA_ERROR, "gone", "FAILED")
        with open(path, newline="", encoding="utf-8") as f:
            self.assertEqual(next(csv.reader(f)), FIELDS)
        rows = read_events(path)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["category"], Category.CHECK)
        self.assertEqual(rows[0]["score"], "0.9123")
        self.assertEqual(rows[0]["session_id"], "S1")
        self.assertEqual(rows[0]["phase"], "PRE_EXAM")
        self.assertEqual(rows[1]["category"], Category.TECHNICAL)
        self.assertRegex(rows[0]["timestamp"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d$")

    def test_technical_failure_is_not_an_identity_mismatch(self):
        self.assertEqual(EVENT_CATEGORIES[EventType.IDENTITY_ERROR], Category.TECHNICAL)
        self.assertEqual(EVENT_CATEGORIES[EventType.IDENTITY_MISMATCH], Category.CHECK)

    def test_appends_to_existing_log_with_same_schema(self):
        path = self.tmp / "events.csv"
        EventLogger(path, echo=False).log(EventType.SESSION_STARTED)
        EventLogger(path, echo=False).log(EventType.SESSION_STARTED)
        self.assertEqual(len(read_events(path)), 2)

    def test_file_with_other_schema_is_preserved_not_mixed(self):
        path = self.tmp / "events.csv"
        path.write_text("Timestamp,Event,Details\nx,y,z\n", encoding="utf-8")
        EventLogger(path, echo=False).log(EventType.SESSION_STARTED)
        kept = list(self.tmp.glob("events.schema-mismatch-*.csv"))
        self.assertEqual(len(kept), 1)
        self.assertIn("x,y,z", kept[0].read_text(encoding="utf-8"))
        self.assertEqual(len(read_events(path)), 1)

    def test_concurrent_logging_keeps_rows_intact(self):
        path = self.tmp / "events.csv"
        logger = EventLogger(path, echo=False)

        def write():
            for _ in range(50):
                logger.log(EventType.FACE_DETECTED, "a, b, \"quoted\"")

        threads = [threading.Thread(target=write) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        rows = read_events(path)
        self.assertEqual(len(rows), 400)
        self.assertTrue(all(r["details"] == 'a, b, "quoted"' for r in rows))


class LegacyMigrationTests(TempDirMixin, unittest.TestCase):
    def test_converts_both_legacy_formats(self):
        rows = convert_legacy_rows(csv.reader(LEGACY_SAMPLE.splitlines()))
        types = [r["event_type"] for r in rows]
        self.assertEqual(types, ["FACE_MISSING", "IDENTITY_MISMATCH", "SESSION_ENDED",
                                 "SESSION_STARTED", "IDENTITY_MATCH", "FACE_MISSING",
                                 "LEGACY_EVENT"])
        self.assertTrue(all(r["session_id"] == "legacy" for r in rows))
        self.assertEqual(rows[0]["timestamp"], "2026-10-16T19:26:38")
        self.assertEqual(rows[3]["timestamp"], "2026-10-16T20:01:17")
        self.assertIn("distance=0.475, threshold=0.680", rows[4]["details"])
        self.assertIn("[legacy: SOMETHING_NEW]", rows[6]["details"])

    def test_migration_never_overwrites(self):
        source = self.tmp / "old.csv"
        source.write_text(LEGACY_SAMPLE, encoding="utf-8")
        destination = self.tmp / "out" / "migrated.csv"
        self.assertEqual(migrate_legacy_log(source, destination), 7)
        self.assertEqual(source.read_text(encoding="utf-8"), LEGACY_SAMPLE)
        with self.assertRaises(FileExistsError):
            migrate_legacy_log(source, destination)
        self.assertEqual(len(read_events(destination)), 7)


if __name__ == "__main__":
    unittest.main()
