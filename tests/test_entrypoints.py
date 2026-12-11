"""Tests for the startup migration ordering in the app and CLI entry points."""

from __future__ import annotations

import unittest
from unittest import mock

from cis import model_cli

try:
    import cis.app as app_module
except (ImportError, ValueError):  # pragma: no cover - GTK is optional
    app_module = None  # type: ignore[assignment]


@unittest.skipIf(app_module is None, "GTK/libadwaita is not available")
class AppMainTests(unittest.TestCase):
    def test_main_migrates_before_starting_the_application(self):
        events: list[str] = []

        class FakeApplication:
            def __init__(self, *_args, **_kwargs):
                events.append("application")
                self.restart_pending = False

            def run(self, _argv):
                events.append("run")
                return 0

        def reexec_if_ready(*_args):
            events.append("reexec")
            return False

        with mock.patch.object(
            app_module.migrate,
            "migrate_legacy_paths",
            side_effect=lambda: events.append("migrate"),
        ), mock.patch.object(
            app_module.ml_env,
            "reexec_if_ready",
            side_effect=reexec_if_ready,
        ), mock.patch.object(
            app_module, "CisApplication", FakeApplication
        ):
            self.assertEqual(app_module.main([]), 0)

        self.assertEqual(
            events, ["migrate", "reexec", "application", "run"]
        )


class ModelCliMainTests(unittest.TestCase):
    def test_main_migrates_before_parsing_arguments(self):
        events: list[str] = []
        real_build_parser = model_cli.build_parser

        def build_parser():
            events.append("parser")
            return real_build_parser()

        def command(_args):
            events.append("command")
            return 0

        with mock.patch.object(
            model_cli.migrate,
            "migrate_legacy_paths",
            side_effect=lambda: events.append("migrate"),
        ), mock.patch.object(
            model_cli, "build_parser", side_effect=build_parser
        ), mock.patch.object(
            model_cli, "cmd_list", side_effect=command
        ):
            self.assertEqual(model_cli.main(["list"]), 0)

        self.assertEqual(events, ["migrate", "parser", "command"])


if __name__ == "__main__":
    unittest.main()
