import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional dependency
    np = None  # type: ignore[assignment]

from fanartsort import model_cli


class ParserTests(unittest.TestCase):
    def setUp(self):
        self.parser = model_cli.build_parser()

    def test_setup_and_doctor_are_available(self):
        setup = self.parser.parse_args(["setup"])
        self.assertIs(setup.func, model_cli.cmd_setup)
        self.assertFalse(setup.force)
        self.assertFalse(setup.dry_run)

        alias = self.parser.parse_args(["install-ml"])
        self.assertIs(alias.func, model_cli.cmd_setup)

        doctor = self.parser.parse_args(["doctor"])
        self.assertIs(doctor.func, model_cli.cmd_doctor)

        alias = self.parser.parse_args(["deps"])
        self.assertIs(alias.func, model_cli.cmd_doctor)

    def test_ml_commands_are_marked(self):
        for command in (
            ["embed", "x.jpg"],
            ["similar", "a.jpg", "b.jpg"],
            ["recommend", "x.jpg", "--root", "/tmp"],
        ):
            args = self.parser.parse_args(command)
            self.assertTrue(args.needs_ml, command)

    def test_non_ml_commands_are_not_marked(self):
        for command in ("list", "dir", "verify", "setup", "doctor"):
            args = self.parser.parse_args([command])
            self.assertFalse(getattr(args, "needs_ml", False), command)

    def test_recommend_options(self):
        args = self.parser.parse_args(
            [
                "recommend",
                "x.jpg",
                "--root",
                "/collection",
                "--top",
                "2",
                "--top-images",
                "5",
                "--no-recursive",
                "--json",
            ]
        )
        self.assertIs(args.func, model_cli.cmd_recommend)
        self.assertEqual(args.image, Path("x.jpg"))
        self.assertEqual(args.root, Path("/collection"))
        self.assertEqual(args.top, 2)
        self.assertEqual(args.top_images, 5)
        self.assertTrue(args.no_recursive)
        self.assertTrue(args.json)

    def test_recommend_accepts_repeated_folders(self):
        args = self.parser.parse_args(
            [
                "recommend",
                "x.jpg",
                "--folder",
                "one",
                "--folder",
                "two",
            ]
        )
        self.assertEqual(args.folder, [Path("one"), Path("two")])

    def test_recommend_requires_a_target(self):
        with self.assertRaises(SystemExit):
            self.parser.parse_args(["recommend", "x.jpg"])

    def test_tagger_command_is_gone(self):
        with self.assertRaises(SystemExit):
            self.parser.parse_args(["tag", "x.jpg"])


class FakeEmbedder:
    def __init__(self):
        self.spec = SimpleNamespace(id="fake-clip")
        self.closed = False

    def close(self):
        self.closed = True


class FakeScanEngine:
    next_snapshot = None
    last = None

    def __init__(self, embedder, cache, **kwargs):
        self.embedder = embedder
        self.cache = cache
        self.kwargs = kwargs
        self.start_args = None
        FakeScanEngine.last = self

    def start(self, *args, **kwargs):
        self.start_args = (args, kwargs)

    def wait(self):
        return self.next_snapshot


def make_snapshot(**kwargs):
    coverage = SimpleNamespace(
        embedded=kwargs.pop("embedded", 1),
        total=kwargs.pop("total", 1),
        complete=kwargs.pop("complete", True),
        errors=tuple(kwargs.pop("errors", ())),
    )
    return SimpleNamespace(
        query=kwargs.pop("query", Path("query.jpg")),
        query_error=kwargs.pop("query_error", None),
        coverage=coverage,
        matches=tuple(kwargs.pop("matches", ())),
    )


@unittest.skipIf(np is None, "numpy required")
class RecommendCommandTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        self.source.mkdir()
        self.query = self.source / "query.jpg"
        self.query.write_bytes(b"query")
        self.dest = self.root / "Destination"
        self.dest.mkdir()
        (self.dest / "image.jpg").write_bytes(b"image")
        self.parser = model_cli.build_parser()

    def run_recommend(self, snapshot, extra=()):
        args = self.parser.parse_args(
            [
                "recommend",
                str(self.query),
                "--folder",
                str(self.dest),
                *extra,
            ]
        )
        FakeScanEngine.next_snapshot = snapshot
        stdout = io.StringIO()
        stderr = io.StringIO()
        with mock.patch.object(
            model_cli, "_load_embedder", return_value=FakeEmbedder()
        ), mock.patch(
            "fanartsort.scanning.ScanEngine", FakeScanEngine
        ), redirect_stdout(stdout), redirect_stderr(stderr):
            code = model_cli.cmd_recommend(args)
        return code, stdout.getvalue(), stderr.getvalue()

    def test_successful_json_recommendation(self):
        match = SimpleNamespace(
            folder=self.dest,
            score=0.9,
            best_image=self.dest / "image.jpg",
            best_score=0.9,
            image_count=1,
        )
        snapshot = make_snapshot(matches=[match], embedded=1, total=1)
        code, stdout, _stderr = self.run_recommend(snapshot, ["--json"])

        self.assertEqual(code, 0)
        payload = json.loads(stdout)
        self.assertEqual(payload["model"], "fake-clip")
        self.assertEqual(payload["matches"][0]["folder"], str(self.dest))
        self.assertIsNone(payload["query_error"])

    def test_query_failure_exits_nonzero_and_reports_error(self):
        snapshot = make_snapshot(
            query_error="query.jpg: bad image",
            embedded=0,
            total=0,
        )
        code, stdout, stderr = self.run_recommend(snapshot, ["--json"])

        self.assertEqual(code, 1)
        payload = json.loads(stdout)
        self.assertEqual(payload["query_error"], "query.jpg: bad image")
        self.assertIn("bad image", stderr)

    def test_all_candidate_failures_exit_nonzero(self):
        snapshot = make_snapshot(
            embedded=0,
            total=1,
            errors=("Destination: unreadable",),
        )
        code, _stdout, stderr = self.run_recommend(snapshot)

        self.assertEqual(code, 1)
        self.assertIn("warning: Destination: unreadable", stderr)
        self.assertIn("no candidate images could be embedded", stderr)

    def test_nonzero_top_exits_with_argument_error(self):
        code, _stdout, stderr = self.run_recommend(
            make_snapshot(), ["--top", "0"]
        )
        self.assertEqual(code, 2)
        self.assertIn("--top must be at least 1", stderr)

    def test_nonzero_top_images_exits_with_argument_error(self):
        code, _stdout, stderr = self.run_recommend(
            make_snapshot(), ["--top-images", "0"]
        )
        self.assertEqual(code, 2)
        self.assertIn("--top-images must be at least 1", stderr)


if __name__ == "__main__":
    unittest.main()
