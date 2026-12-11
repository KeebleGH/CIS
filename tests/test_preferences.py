import json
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

    def test_round_trip_creates_parent_and_leaves_no_temporary_files(self):
        save_settings(Settings(), self.path)

        self.assertEqual(load_settings(self.path), Settings())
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

    def test_save_writes_both_folder_lists(self):
        save_settings(Settings(), self.path)

        self.assertEqual(
            json.loads(self.path.read_text(encoding="utf-8")),
            {
                "clip_exclude_folders": [],
                "clip_include_folders": [],
                "last_dest_folder": None,
                "last_source_folder": None,
            },
        )

    def test_last_folders_round_trip(self):
        settings = Settings(
            last_source_folder="/photos/Unsorted",
            last_dest_folder="/photos/Art",
        )

        save_settings(settings, self.path)

        self.assertEqual(load_settings(self.path), settings)

    def test_last_folders_with_none_values_round_trip(self):
        settings = Settings(
            last_source_folder=None,
            last_dest_folder=None,
        )

        save_settings(settings, self.path)

        self.assertEqual(load_settings(self.path), settings)
        self.assertEqual(
            json.loads(self.path.read_text(encoding="utf-8")),
            {
                "clip_exclude_folders": [],
                "clip_include_folders": [],
                "last_dest_folder": None,
                "last_source_folder": None,
            },
        )

    def test_malformed_last_folders_fall_back_to_none(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_text(
            json.dumps(
                {
                    "last_source_folder": 42,
                    "last_dest_folder": "",
                }
            ),
            encoding="utf-8",
        )

        self.assertEqual(load_settings(self.path), Settings())

    def test_a_bad_last_folder_keeps_the_other_valid_folder(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_text(
            json.dumps(
                {
                    "last_source_folder": "/photos/Unsorted",
                    "last_dest_folder": ["/not", "a", "path"],
                }
            ),
            encoding="utf-8",
        )

        self.assertEqual(
            load_settings(self.path),
            Settings(last_source_folder="/photos/Unsorted"),
        )

    def test_legacy_file_without_last_folder_keys_loads_none(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_text(
            json.dumps(
                {
                    "clip_include_folders": ["/photos/good"],
                    "clip_exclude_folders": [],
                }
            ),
            encoding="utf-8",
        )

        settings = load_settings(self.path)

        self.assertIsNone(settings.last_source_folder)
        self.assertIsNone(settings.last_dest_folder)
        self.assertEqual(settings.clip_include_folders, ("/photos/good",))

    def test_folder_lists_round_trip_and_keep_order(self):
        settings = Settings(
            clip_include_folders=("/photos/good", "/art/favourites"),
            clip_exclude_folders=("/photos", "/tmp/private"),
        )

        save_settings(settings, self.path)

        self.assertEqual(load_settings(self.path), settings)

    def test_folder_lists_dedupe_while_loading(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_text(
            json.dumps(
                {
                    "clip_include_folders": ["/b", "/a", "/b"],
                    "clip_exclude_folders": ["/x", "/x"],
                }
            ),
            encoding="utf-8",
        )

        self.assertEqual(
            load_settings(self.path),
            Settings(
                clip_include_folders=("/b", "/a"),
                clip_exclude_folders=("/x",),
            ),
        )

    def test_wrong_folder_list_types_fall_back_per_field(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_text(
            json.dumps(
                {
                    "clip_include_folders": "not a list",
                    "clip_exclude_folders": ["/valid", 3],
                }
            ),
            encoding="utf-8",
        )

        self.assertEqual(load_settings(self.path), Settings())

    def test_a_bad_list_keeps_the_other_valid_list(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_text(
            json.dumps(
                {
                    "clip_include_folders": ["/good"],
                    "clip_exclude_folders": 42,
                }
            ),
            encoding="utf-8",
        )

        self.assertEqual(
            load_settings(self.path),
            Settings(clip_include_folders=("/good",)),
        )

    def test_legacy_file_without_folder_keys_loads_defaults(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_text(
            '{"whole_cache_suggestions": true}', encoding="utf-8"
        )

        self.assertEqual(load_settings(self.path), Settings())

    def test_unknown_keys_load_as_defaults(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_text(
            '{"whole_cache_suggestions": true, "future_option": 1}',
            encoding="utf-8",
        )

        self.assertEqual(load_settings(self.path), Settings())

    def test_failed_atomic_replace_preserves_old_file_and_cleans_temp(self):
        self.path.parent.mkdir(parents=True)
        save_settings(Settings(), self.path)

        with mock.patch(
            "fanartsort.preferences.os.replace",
            side_effect=OSError("read-only file system"),
        ):
            with self.assertRaises(OSError):
                save_settings(Settings(), self.path)

        self.assertEqual(load_settings(self.path), Settings())
        self.assertEqual(
            [
                path
                for path in self.root.rglob("*")
                if path.is_file() and path.name.endswith(".tmp")
            ],
            [],
        )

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
            save_settings(Settings())
            self.assertEqual(load_settings(), Settings())
            self.assertTrue(
                (self.root / "fanart-sort" / "settings.json").is_file()
            )


if __name__ == "__main__":
    unittest.main()
