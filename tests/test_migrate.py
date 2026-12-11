"""Tests for moving legacy Fanart Sorter data to CIS paths."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from cis import migrate


class MigrateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.home = self.root / "home"
        self.home.mkdir()
        self.config = self.root / "config"
        self.cache = self.root / "cache"
        self.data = self.root / "data"
        env = {
            "HOME": str(self.home),
            "XDG_CONFIG_HOME": str(self.config),
            "XDG_CACHE_HOME": str(self.cache),
            "XDG_DATA_HOME": str(self.data),
        }
        patcher = mock.patch.dict(os.environ, env, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        for name in (
            "CIS_ML_ENV",
            "FANART_SORT_ML_ENV",
            "CIS_MODEL_DIR",
            "FANART_SORT_MODEL_DIR",
            "CIS_EMBEDDING_DIR",
            "FANART_SORT_EMBEDDING_DIR",
        ):
            os.environ.pop(name, None)

    def write(self, path: Path, text: str) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path

    def test_fresh_install_is_a_no_op(self):
        migrate.migrate_legacy_paths()
        migrate.migrate_legacy_paths()

        self.assertFalse((self.config / "cis").exists())
        self.assertFalse((self.cache / "cis").exists())
        self.assertFalse((self.data / "cis").exists())

    def test_legacy_only_data_is_moved(self):
        settings = self.write(
            self.config / "fanart-sort" / "settings.json", '{"old": 1}\n'
        )
        self.write(self.cache / "fanart-sort" / "models" / "weights.bin", "w")
        self.write(
            self.cache / "fanart-sort" / "embeddings" / "vec.json", "e"
        )
        self.write(self.cache / "fanart-sort" / "bootstrap.log", "log\n")
        venv = self.data / "fanart-sort" / "ml-venv"
        (venv / "bin").mkdir(parents=True)
        self.write(venv / ".fanartsort-ml-ready.json", "{}\n")

        migrate.migrate_legacy_paths()

        self.assertEqual(
            (self.config / "cis" / "settings.json").read_text(
                encoding="utf-8"
            ),
            '{"old": 1}\n',
        )
        self.assertFalse(settings.exists())
        self.assertEqual(
            (self.cache / "cis" / "models" / "weights.bin").read_text(
                encoding="utf-8"
            ),
            "w",
        )
        self.assertTrue(
            (self.cache / "cis" / "embeddings" / "vec.json").is_file()
        )
        self.assertTrue((self.cache / "cis" / "bootstrap.log").is_file())
        self.assertFalse((self.cache / "fanart-sort").exists())
        new_venv = self.data / "cis" / "ml-venv"
        self.assertTrue((new_venv / ".cis-ml-ready.json").is_file())
        self.assertFalse(
            (new_venv / ".fanartsort-ml-ready.json").exists()
        )
        self.assertFalse(venv.exists())

    def test_both_present_merges_missing_entries_without_overwriting(self):
        self.write(self.config / "fanart-sort" / "settings.json", "legacy\n")
        self.write(self.config / "cis" / "settings.json", "current\n")
        self.write(
            self.cache / "fanart-sort" / "models" / "conflict.bin",
            "legacy-conflict\n",
        )
        self.write(
            self.cache / "fanart-sort" / "embeddings" / "vec.json", "emb\n"
        )
        self.write(self.cache / "fanart-sort" / "bootstrap" / "pip.whl", "p")
        self.write(
            self.cache / "cis" / "models" / "conflict.bin", "current\n"
        )
        self.write(
            self.data / "fanart-sort" / "ml-venv" / "pyvenv.cfg", "legacy\n"
        )
        self.write(
            self.data / "cis" / "ml-venv" / "pyvenv.cfg", "current\n"
        )

        migrate.migrate_legacy_paths()

        self.assertEqual(
            (self.config / "cis" / "settings.json").read_text(
                encoding="utf-8"
            ),
            "current\n",
        )
        self.assertEqual(
            (self.config / "fanart-sort" / "settings.json").read_text(
                encoding="utf-8"
            ),
            "legacy\n",
        )
        self.assertEqual(
            (self.cache / "cis" / "models" / "conflict.bin").read_text(
                encoding="utf-8"
            ),
            "current\n",
        )
        self.assertTrue(
            (self.cache / "cis" / "embeddings" / "vec.json").is_file()
        )
        self.assertTrue(
            (self.cache / "cis" / "bootstrap" / "pip.whl").is_file()
        )
        # The conflicting top-level legacy entry is left in place.
        self.assertEqual(
            (
                self.cache
                / "fanart-sort"
                / "models"
                / "conflict.bin"
            ).read_text(encoding="utf-8"),
            "legacy-conflict\n",
        )
        self.assertEqual(
            (self.data / "cis" / "ml-venv" / "pyvenv.cfg").read_text(
                encoding="utf-8"
            ),
            "current\n",
        )

    def test_model_override_skips_only_the_model_cache(self):
        self.write(self.cache / "fanart-sort" / "models" / "weights.bin", "w")
        self.write(self.cache / "fanart-sort" / "embeddings" / "vec", "e")

        with mock.patch.dict(
            os.environ, {"CIS_MODEL_DIR": str(self.root / "custom")}
        ):
            migrate.migrate_legacy_paths()

        self.assertTrue(
            (self.cache / "fanart-sort" / "models" / "weights.bin").is_file()
        )
        self.assertFalse((self.cache / "cis" / "models").exists())
        self.assertEqual(
            (
                self.cache / "cis" / "embeddings" / "vec"
            ).read_text(encoding="utf-8"),
            "e",
        )
        self.assertFalse(
            (self.cache / "fanart-sort" / "embeddings").exists()
        )

    def test_embedding_override_skips_only_the_embedding_cache(self):
        self.write(self.cache / "fanart-sort" / "models" / "weights.bin", "w")
        self.write(self.cache / "fanart-sort" / "embeddings" / "vec", "e")

        with mock.patch.dict(
            os.environ, {"CIS_EMBEDDING_DIR": str(self.root / "custom")}
        ):
            migrate.migrate_legacy_paths()

        self.assertTrue(
            (self.cache / "fanart-sort" / "embeddings" / "vec").is_file()
        )
        self.assertFalse((self.cache / "cis" / "embeddings").exists())
        self.assertEqual(
            (
                self.cache / "cis" / "models" / "weights.bin"
            ).read_text(encoding="utf-8"),
            "w",
        )
        self.assertFalse((self.cache / "fanart-sort" / "models").exists())

    def test_failed_venv_move_keeps_using_the_legacy_environment(self):
        venv = self.data / "fanart-sort" / "ml-venv"
        (venv / "bin").mkdir(parents=True)

        with mock.patch.object(
            migrate.os, "replace", side_effect=OSError("busy")
        ):
            migrate.migrate_legacy_paths()

        self.assertEqual(os.environ.get("CIS_ML_ENV"), str(venv))
        self.assertTrue(venv.is_dir())
        self.assertFalse((self.data / "cis" / "ml-venv").exists())

    def test_env_override_skips_the_ml_environment(self):
        venv = self.data / "fanart-sort" / "ml-venv"
        (venv / "bin").mkdir(parents=True)

        for name in ("CIS_ML_ENV", "FANART_SORT_ML_ENV"):
            with self.subTest(name=name):
                with mock.patch.dict(
                    os.environ, {name: str(self.root / "custom")}
                ):
                    migrate.migrate_legacy_paths()
                self.assertTrue(venv.is_dir())
                self.assertFalse((self.data / "cis" / "ml-venv").exists())


if __name__ == "__main__":
    unittest.main()
