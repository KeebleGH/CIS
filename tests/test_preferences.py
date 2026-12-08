import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fanartsort.preferences import (
    Settings,
    default_settings_path,
    load_settings,
    save_settings,
)


class SettingsPathTests(unittest.TestCase):
    def test_xdg_config_home_is_honoured(self):
        with mock.patch.dict(
            os.environ,
            {"XDG_CONFIG_HOME": "/tmp/xdg-config"},
            clear=False,
        ):
            self.assertEqual(
                default_settings_path(),
                Path("/tmp/xdg-config/fanart-sort/settings.json"),
            )

    def test_home_fallback_is_used_without_xdg(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("XDG_CONFIG_HOME", None)
            with mock.patch.dict(
                os.environ, {"HOME": "/tmp/test-home"}, clear=False
            ):
                self.assertEqual(
                    default_settings_path(),
                    Path("/tmp/test-home/.config/fanart-sort/settings.json"),
                )

    def test_relative_xdg_config_home_is_ignored(self):
        with mock.patch.dict(
            os.environ,
            {"XDG_CONFIG_HOME": "relative-config", "HOME": "/tmp/test-home"},
            clear=False,
        ):
            self.assertEqual(
                default_settings_path(),
                Path("/tmp/test-home/.config/fanart-sort/settings.json"),
            )


class SettingsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / "nested" / "settings.json"

    def test_missing_file_returns_defaults(self):
        self.assertEqual(load_settings(self.path), Settings())
        self.assertFalse(load_settings(self.path).whole_cache_suggestions)

    def test_round_trip_creates_parent_and_leaves_no_temporary_files(self):
        save_settings(Settings(whole_cache_suggestions=True), self.path)

        self.assertEqual(
            load_settings(self.path),
            Settings(whole_cache_suggestions=True),
        )
        self.assertTrue(self.path.is_file())
        self.assertEqual(
            [
                path
                for path in self.root.rglob("*")
                if path.is_file() and path.name.endswith(".tmp")
            ],
            [],
        )

    def test_corrupt_json_falls_back_to_defaults(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_text("{not json", encoding="utf-8")

        self.assertEqual(load_settings(self.path), Settings())

    def test_non_object_json_falls_back_to_defaults(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_text("[true]", encoding="utf-8")

        self.assertEqual(load_settings(self.path), Settings())

    def test_deeply_nested_json_falls_back_to_defaults(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_text(
            "[" * 2000 + "]" * 2000, encoding="utf-8"
        )

        self.assertEqual(load_settings(self.path), Settings())

    def test_unusable_path_falls_back_to_defaults(self):
        unusable = Path(str(self.root) + "/settings\0json")

        self.assertEqual(load_settings(unusable), Settings())

    def test_unavailable_home_falls_back_to_defaults(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("XDG_CONFIG_HOME", None)
            with mock.patch.object(
                Path, "home", side_effect=RuntimeError("no home")
            ):
                self.assertEqual(load_settings(), Settings())

    def test_failed_atomic_replace_preserves_old_file_and_cleans_temp(self):
        self.path.parent.mkdir(parents=True)
        save_settings(Settings(whole_cache_suggestions=False), self.path)

        with mock.patch(
            "fanartsort.preferences.os.replace",
            side_effect=OSError("read-only file system"),
        ):
            with self.assertRaises(OSError):
                save_settings(
                    Settings(whole_cache_suggestions=True), self.path
                )

        self.assertEqual(load_settings(self.path), Settings())
        self.assertEqual(
            [
                path
                for path in self.root.rglob("*")
                if path.is_file() and path.name.endswith(".tmp")
            ],
            [],
        )

    def test_non_bool_value_falls_back_to_defaults(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_text(
            '{"whole_cache_suggestions": 1}', encoding="utf-8"
        )

        self.assertEqual(load_settings(self.path), Settings())

    def test_unreadable_file_falls_back_to_defaults(self):
        with mock.patch.object(
            Path, "read_text", side_effect=OSError("unreadable")
        ):
            self.assertEqual(load_settings(self.path), Settings())

    def test_default_path_is_used_when_none_is_given(self):
        with mock.patch.dict(
            os.environ,
            {"XDG_CONFIG_HOME": str(self.root)},
            clear=False,
        ):
            save_settings(Settings(whole_cache_suggestions=True))
            self.assertEqual(
                load_settings(),
                Settings(whole_cache_suggestions=True),
            )
            self.assertTrue(
                (self.root / "fanart-sort" / "settings.json").is_file()
            )


if __name__ == "__main__":
    unittest.main()
