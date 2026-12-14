import os
import unittest
from pathlib import Path

from tests.helpers import PROJECT_ROOT  # noqa: F401  (adds the project to sys.path)

import examora
from examora.config import DEFAULT_SETTINGS, PROJECT_ROOT as CONFIG_ROOT, Settings


class ConfigTests(unittest.TestCase):
    def test_defaults_are_valid(self):
        self.assertEqual(DEFAULT_SETTINGS.validate(), [])

    def test_identity_check_interval_defaults_to_five_minutes(self):
        self.assertEqual(DEFAULT_SETTINGS.identity_check_interval, 300)

    def test_paths_are_absolute_and_relative_to_project(self):
        self.assertEqual(CONFIG_ROOT, Path(examora.__file__).resolve().parent.parent)
        for path in (DEFAULT_SETTINGS.reference_image, DEFAULT_SETTINGS.log_file):
            self.assertTrue(path.is_absolute())
            self.assertEqual(path.relative_to(CONFIG_ROOT).parts[0] in ("image", "logs"), True)
        self.assertEqual(DEFAULT_SETTINGS.reference_image.name, "test2.jpeg")

    def test_paths_do_not_depend_on_current_directory(self):
        before = DEFAULT_SETTINGS.reference_image
        cwd = os.getcwd()
        try:
            os.chdir(Path.home())
            self.assertEqual(Settings().reference_image, before)
        finally:
            os.chdir(cwd)

    def test_with_overrides_returns_a_new_object(self):
        changed = DEFAULT_SETTINGS.with_overrides(identity_check_interval=60)
        self.assertEqual(changed.identity_check_interval, 60)
        self.assertEqual(DEFAULT_SETTINGS.identity_check_interval, 300)
        with self.assertRaises(TypeError):
            DEFAULT_SETTINGS.with_overrides(no_such_setting=1)

    def test_invalid_values_are_reported(self):
        cases = {
            "pad_spoof_threshold": dict(pad_spoof_threshold=0.9, pad_live_threshold=0.8),
            "no_face_grace_seconds": dict(no_face_grace_seconds=0),
            "confirmed_mismatches_required": dict(confirmed_mismatches_required=5),
            "challenge_directions": dict(challenge_directions=("UP",)),
            "yaw_sign": dict(yaw_sign=0.5),
            "frontal_yaw_max": dict(frontal_yaw_max=0.3, challenge_yaw_threshold=0.2),
            "identity_check_interval": dict(identity_check_interval=-1),
            "pad_live_threshold": dict(pad_live_threshold=1.5),
        }
        for label, changes in cases.items():
            with self.subTest(label):
                errors = DEFAULT_SETTINGS.with_overrides(**changes).validate()
                self.assertTrue(errors, f"{label} should be invalid")


if __name__ == "__main__":
    unittest.main()
