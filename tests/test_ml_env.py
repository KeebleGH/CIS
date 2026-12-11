import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from cis import ml_env
import importlib

install_module = importlib.import_module("cis.ml_env._install")
import cis.ml_env.restart as restart_module
import cis.ml_env.status as status_module


class PathTests(unittest.TestCase):
    def test_env_override(self):
        with mock.patch.dict(
            os.environ, {ml_env.ENV_VAR: "~/custom-ml"}, clear=False
        ):
            self.assertEqual(
                ml_env.default_env_dir(), Path.home() / "custom-ml"
            )

    def test_legacy_env_override_is_honoured(self):
        with mock.patch.dict(
            os.environ,
            {"FANART_SORT_ML_ENV": "~/legacy-ml"},
            clear=False,
        ):
            os.environ.pop(ml_env.ENV_VAR, None)
            self.assertEqual(
                ml_env.default_env_dir(), Path.home() / "legacy-ml"
            )

    def test_xdg_data_fallback(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(ml_env.ENV_VAR, None)
            os.environ.pop("XDG_DATA_HOME", None)
            self.assertEqual(
                ml_env.default_env_dir(),
                Path.home() / ".local" / "share" / "cis" / "ml-venv",
            )

    def test_env_python(self):
        root = Path("/tmp/example-env")
        self.assertEqual(ml_env.env_python(root), root / "bin" / "python")

    def test_requirements_file(self):
        path = ml_env.requirements_file()
        text = path.read_text(encoding="utf-8")
        self.assertIn("numpy", text)
        self.assertIn("onnxruntime", text)


class PublicApiTests(unittest.TestCase):
    def test_install_is_the_function_not_a_module(self):
        self.assertTrue(callable(ml_env.install))
        with self.assertRaises(ModuleNotFoundError):
            importlib.import_module("cis.ml_env.install")


class AutoInstallTests(unittest.TestCase):
    def test_default_enabled(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(ml_env.AUTO_VAR, None)
            self.assertTrue(ml_env.auto_install_enabled())

    def test_disabled_values(self):
        for value in ("0", "false", "no", "off", "never", " FALSE "):
            with mock.patch.dict(
                os.environ, {ml_env.AUTO_VAR: value}, clear=False
            ):
                self.assertFalse(ml_env.auto_install_enabled(), value)

    def test_other_values_enabled(self):
        for value in ("1", "yes", "true", "on", ""):
            with mock.patch.dict(
                os.environ, {ml_env.AUTO_VAR: value}, clear=False
            ):
                self.assertTrue(ml_env.auto_install_enabled(), value)

    def test_reexec_attempted(self):
        with mock.patch.dict(
            os.environ, {ml_env.REEXEC_VAR: "1"}, clear=False
        ):
            self.assertTrue(ml_env.reexec_attempted())
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(ml_env.REEXEC_VAR, None)
            self.assertFalse(ml_env.reexec_attempted())

    def test_legacy_auto_install_fallback(self):
        with mock.patch.dict(
            os.environ,
            {"FANART_SORT_ML_AUTO_INSTALL": "0"},
            clear=False,
        ):
            os.environ.pop(ml_env.AUTO_VAR, None)
            self.assertFalse(ml_env.auto_install_enabled())

    def test_current_auto_install_wins_over_legacy(self):
        with mock.patch.dict(
            os.environ,
            {
                ml_env.AUTO_VAR: "1",
                "FANART_SORT_ML_AUTO_INSTALL": "0",
            },
            clear=False,
        ):
            self.assertTrue(ml_env.auto_install_enabled())

    def test_legacy_reexec_fallback(self):
        with mock.patch.dict(
            os.environ,
            {"FANART_SORT_ML_REEXEC": "1"},
            clear=False,
        ):
            os.environ.pop(ml_env.REEXEC_VAR, None)
            self.assertTrue(ml_env.reexec_attempted())


class DistroTests(unittest.TestCase):
    def test_arch_hint(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "os-release"
            path.write_text(
                'ID=arch\nID_LIKE=arch\nPRETTY_NAME="Arch Linux"\n',
                encoding="utf-8",
            )
            hint = ml_env.install_hint(path)
            self.assertIn("pacman", hint)
            self.assertIn("python-onnxruntime-cpu", hint)

    def test_non_arch_hint(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "os-release"
            path.write_text(
                'ID=debian\nPRETTY_NAME="Debian GNU/Linux"\n',
                encoding="utf-8",
            )
            hint = ml_env.install_hint(path)
            self.assertNotIn("pacman", hint)
            self.assertIn("model_cli setup", hint)


class VersionTests(unittest.TestCase):
    def test_requires_python(self):
        current = (3, 13)
        self.assertTrue(ml_env._python_satisfies(">=3.9", current))
        self.assertTrue(ml_env._python_satisfies(">=3.9,<4", current))
        self.assertTrue(ml_env._python_satisfies("~=3.9", current))
        self.assertFalse(ml_env._python_satisfies("~=3.9.1", current))
        self.assertFalse(ml_env._python_satisfies(">=3.14", current))
        self.assertFalse(ml_env._python_satisfies("==3.9.*", current))
        self.assertFalse(ml_env._python_satisfies("!=3.13", current))
        self.assertTrue(ml_env._python_satisfies(None, current))

    def test_pip_candidate_prefers_compatible(self):
        metadata = {
            "releases": {
                "99.0": [
                    {
                        "filename": "pip-99.0-py3-none-any.whl",
                        "requires_python": ">=3.99",
                        "url": "https://example/99",
                        "digests": {"sha256": "00"},
                    }
                ],
                "26.3": [
                    {
                        "filename": "pip-26.3-py3-none-any.whl",
                        "requires_python": ">=3.9",
                        "url": "https://example/26",
                        "digests": {"sha256": "11"},
                    }
                ],
            }
        }
        candidate = ml_env._pip_wheel_candidate(metadata)
        self.assertIsNotNone(candidate)
        self.assertEqual(candidate["filename"], "pip-26.3-py3-none-any.whl")

    def test_pip_candidate_skips_yanked(self):
        metadata = {
            "releases": {
                "26.3": [
                    {
                        "filename": "pip-26.3-py3-none-any.whl",
                        "requires_python": ">=3.9",
                        "url": "https://example/26",
                        "digests": {"sha256": "11"},
                        "yanked": True,
                    }
                ]
            }
        }
        self.assertIsNone(ml_env._pip_wheel_candidate(metadata))


class ProbeTests(unittest.TestCase):
    def test_current_probe_is_well_formed(self):
        status = ml_env.probe()
        self.assertEqual(status.version, sys.version_info[:2])
        self.assertIsInstance(status.versions, dict)
        self.assertIsInstance(status.missing, tuple)

    def test_python_ready_uses_import_check(self):
        ready = _ready_status()
        with mock.patch.object(
            status_module, "probe", return_value=ready
        ), mock.patch.object(
            status_module,
            "_verify_imports",
            side_effect=ml_env.InstallError("broken import"),
        ):
            self.assertFalse(ml_env.python_ready())

    def test_python_ready_rejects_old_version(self):
        ready = _ready_status()
        ready = ml_env.EnvironmentStatus(
            python=ready.python,
            version=ready.version,
            versions={
                "numpy": "1.20.0",
                "Pillow": "11.1.0",
                "onnxruntime": "1.21",
            },
            missing=(),
        )
        with mock.patch.object(
            status_module, "probe", return_value=ready
        ), mock.patch.object(status_module, "_verify_imports") as verify:
            self.assertFalse(ml_env.python_ready())
            verify.assert_not_called()

    def test_missing_env_status(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "missing"
            self.assertIsNone(ml_env.env_status(root))
            self.assertFalse(ml_env.env_ready_for_host(root))

    def test_reexec_if_ready_returns_false_without_env(self):
        with tempfile.TemporaryDirectory() as temp:
            with mock.patch.dict(
                os.environ, {ml_env.ENV_VAR: temp}, clear=False
            ):
                with mock.patch.object(
                    status_module, "probe", return_value=_missing_status()
                ):
                    self.assertFalse(
                        ml_env.reexec_if_ready("cis", [])
                    )

    def test_reexec_loop_guard(self):
        with mock.patch.dict(
            os.environ, {ml_env.REEXEC_VAR: "1"}, clear=False
        ):
            with mock.patch.object(
                status_module, "probe", return_value=_missing_status()
            ):
                self.assertFalse(ml_env.reexec_if_ready("cis", []))

    def test_reexec_if_ready_uses_private_env(self):
        with mock.patch.object(
            status_module, "probe", return_value=_missing_status()
        ), mock.patch.object(
            status_module, "reexec_attempted", return_value=False
        ), mock.patch.object(
            status_module, "env_usable_for_host", return_value=True
        ), mock.patch.object(
            restart_module, "reexec", side_effect=RuntimeError("exec")
        ) as reexec:
            with self.assertRaises(RuntimeError):
                ml_env.reexec_if_ready("cis", ["a"])
            reexec.assert_called_once_with("cis", ["a"])


class ReexecTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.env_dir = root / "env"
        (self.env_dir / "bin").mkdir(parents=True)
        (self.env_dir / "pyvenv.cfg").write_text("", encoding="utf-8")
        self.python = self.env_dir / "bin" / "python"
        self.python.write_text("", encoding="utf-8")
        self.python.chmod(0o755)
        patcher = mock.patch.dict(
            os.environ,
            {
                ml_env.ENV_VAR: str(self.env_dir),
                "XDG_CACHE_HOME": str(root / "cache"),
            },
            clear=False,
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        for name in (
            "FANART_SORT_ML_ENV",
            "FANART_SORT_ML_REEXEC",
            ml_env.REEXEC_VAR,
        ):
            os.environ.pop(name, None)

    def test_can_import_gtk_success(self):
        result = subprocess.CompletedProcess([], 0, "ok", "")
        with mock.patch.object(
            status_module, "_run_quiet", return_value=result
        ) as run:
            self.assertEqual(
                restart_module._can_import_gtk(self.python), (True, "")
            )

        command = run.call_args.args[0]
        self.assertEqual(command[0], str(self.python))
        self.assertIn("require_version('Gtk', '4.0')", command[2])
        self.assertEqual(run.call_args.kwargs["timeout"], 30)
        self.assertTrue(run.call_args.kwargs["clean_env"])

    def test_can_import_gtk_probe_pins_gdk_gtk_and_adw(self):
        result = subprocess.CompletedProcess([], 0, "", "")
        with mock.patch.object(
            status_module, "_run_quiet", return_value=result
        ) as run:
            self.assertEqual(
                restart_module._can_import_gtk(self.python), (True, "")
            )

        script = run.call_args.args[0][2]
        self.assertIn("require_version('Gdk', '4.0')", script)
        self.assertIn("require_version('Gtk', '4.0')", script)
        self.assertIn("require_version('Adw', '1')", script)

    def test_can_import_gtk_failure_prefers_stderr(self):
        result = subprocess.CompletedProcess([], 1, "stdout", "stderr\n")
        with mock.patch.object(
            status_module, "_run_quiet", return_value=result
        ):
            ok, detail = restart_module._can_import_gtk(self.python)

        self.assertFalse(ok)
        self.assertEqual(detail, "stderr")

    def test_can_import_gtk_failure_falls_back_to_truncated_stdout(self):
        result = subprocess.CompletedProcess([], 1, "x" * 1500, "")
        with mock.patch.object(
            status_module, "_run_quiet", return_value=result
        ):
            ok, detail = restart_module._can_import_gtk(self.python)

        self.assertFalse(ok)
        self.assertEqual(detail, "x" * 1000)

    def test_reexec_runs_the_private_interpreter(self):
        result = subprocess.CompletedProcess([], 0, "", "")
        execve = mock.Mock(side_effect=OSError("stop"))
        with mock.patch.object(
            status_module, "_run_quiet", return_value=result
        ) as run, mock.patch.object(
            restart_module.os, "execve", execve
        ):
            with self.assertRaises(ml_env.MlEnvError):
                restart_module.reexec("cis", ["a", "b"])

        run.assert_called_once()
        execve.assert_called_once()
        path, command, env = execve.call_args.args
        self.assertEqual(path, str(self.python))
        self.assertEqual(
            command, [str(self.python), "-m", "cis", "a", "b"]
        )
        self.assertEqual(env[ml_env.REEXEC_VAR], "1")
        repo_root = Path(restart_module.__file__).resolve().parents[2]
        self.assertEqual(env["PYTHONPATH"], str(repo_root))
        self.assertNotIn("PYTHONHOME", env)
        self.assertNotIn("VIRTUAL_ENV", env)

    def test_reexec_without_env_python_raises(self):
        self.python.unlink()
        with self.assertRaises(ml_env.MlEnvError):
            restart_module.reexec("cis", [])

    def test_app_restart_supported_requires_env_python(self):
        self.python.unlink()
        self.assertFalse(restart_module.app_restart_supported())

    def test_app_restart_supported_checks_gtk(self):
        for code, expected in ((0, True), (1, False)):
            with self.subTest(code=code):
                result = subprocess.CompletedProcess([], code, "", "no gtk")
                with mock.patch.object(
                    status_module, "_run_quiet", return_value=result
                ):
                    self.assertEqual(
                        restart_module.app_restart_supported(), expected
                    )

    def test_app_restart_supported_handles_probe_error(self):
        with mock.patch.object(
            status_module,
            "_run_quiet",
            side_effect=ml_env.InstallError("no python"),
        ):
            self.assertFalse(restart_module.app_restart_supported())


class EnsureTests(unittest.TestCase):
    def test_auto_disabled_raises_with_hint(self):
        with mock.patch.object(
            status_module, "probe", return_value=_missing_status()
        ), mock.patch.object(
            status_module, "reexec_attempted", return_value=False
        ), mock.patch.object(
            status_module, "env_ready_for_host", return_value=False
        ):
            with self.assertRaises(ml_env.MissingMlDependency) as ctx:
                ml_env.ensure_ml(
                    module="cis.model_cli", argv=[], auto=False
                )
            self.assertIn("model_cli setup", str(ctx.exception))

    def test_auto_install_then_reexec(self):
        with mock.patch.object(
            status_module, "probe", return_value=_missing_status()
        ), mock.patch.object(
            status_module, "reexec_attempted", return_value=False
        ), mock.patch.object(
            status_module, "env_ready_for_host", return_value=False
        ), mock.patch.object(
            install_module, "install"
        ) as install, mock.patch.object(
            restart_module, "reexec", side_effect=RuntimeError("exec")
        ) as reexec:
            with self.assertRaises(RuntimeError):
                ml_env.ensure_ml(
                    module="cis.model_cli", argv=["x"], auto=True
                )
            install.assert_called_once()
            reexec.assert_called_once_with("cis.model_cli", ["x"])

    def test_reexec_loop_guard_raises(self):
        with mock.patch.object(
            status_module, "probe", return_value=_missing_status()
        ), mock.patch.object(
            status_module, "reexec_attempted", return_value=True
        ):
            with self.assertRaises(ml_env.MissingMlDependency):
                ml_env.ensure_ml(
                    module="cis.model_cli", argv=[], auto=True
                )


class CancelTests(unittest.TestCase):
    def test_streaming_process_is_terminated(self):
        import sys
        import threading
        import time

        cancel = threading.Event()

        def stop() -> None:
            time.sleep(0.2)
            cancel.set()

        threading.Thread(target=stop, daemon=True).start()
        with self.assertRaises(ml_env.InstallCancelled):
            ml_env._run_streaming(
                [
                    sys.executable,
                    "-c",
                    "import time; print('started', flush=True); "
                    "time.sleep(10)",
                ],
                stage="test",
                progress=None,
                cancel=cancel,
            )


class PipCacheTests(unittest.TestCase):
    def test_wheel_version_parser(self):
        self.assertEqual(
            ml_env._pip_wheel_version(
                Path("pip-24.3-py3-none-any.whl")
            ),
            (24, 3),
        )
        self.assertEqual(
            ml_env._pip_wheel_version(
                Path("pip-24.3.1-py3-none-any.whl")
            ),
            (24, 3, 1),
        )
        self.assertEqual(
            ml_env._pip_wheel_version(Path("not-pip.whl")), (0,)
        )

    def test_cached_wheel_requires_matching_sidecar(self):
        import hashlib

        with tempfile.TemporaryDirectory() as temp:
            cache = Path(temp)
            wheel = cache / "pip-26.3-py3-none-any.whl"
            wheel.write_bytes(b"valid-ish wheel bytes")
            sidecar = wheel.with_name(wheel.name + ".sha256")
            sidecar.write_text(
                hashlib.sha256(wheel.read_bytes()).hexdigest() + "\n",
                encoding="utf-8",
            )

            def no_network(*_args, **_kwargs):
                raise AssertionError("network should not be used")

            result = ml_env._download_pip_wheel(
                cache=cache,
                progress=None,
                cancel=None,
                urlopen=no_network,
            )
            self.assertEqual(result, wheel)

    def test_bad_sidecar_is_discarded(self):
        with tempfile.TemporaryDirectory() as temp:
            cache = Path(temp)
            wheel = cache / "pip-26.3-py3-none-any.whl"
            wheel.write_bytes(b"bad")
            sidecar = wheel.with_name(wheel.name + ".sha256")
            sidecar.write_text("0" * 64 + "\n", encoding="utf-8")
            called = {"value": False}

            def fake_urlopen(*_args, **_kwargs):
                called["value"] = True
                raise OSError("offline")

            with self.assertRaises(ml_env.InstallError):
                ml_env._download_pip_wheel(
                    cache=cache,
                    progress=None,
                    cancel=None,
                    urlopen=fake_urlopen,
                )
            self.assertTrue(called["value"])
            self.assertFalse(wheel.exists())
            self.assertFalse(sidecar.exists())


class RequirementsTests(unittest.TestCase):
    def test_requirements_met(self):
        self.assertTrue(ml_env._requirements_met(_ready_status()))
        old = ml_env.EnvironmentStatus(
            python=str(Path(sys.executable)),
            version=sys.version_info[:2],
            versions={
                "numpy": "1.20.0",
                "Pillow": "11.1.0",
                "onnxruntime": "1.21",
            },
            missing=(),
        )
        self.assertFalse(ml_env._requirements_met(old))


class VenvRetryTests(unittest.TestCase):
    def test_retries_without_pip_when_ensurepip_fails(self):
        import subprocess

        with tempfile.TemporaryDirectory() as temp:
            env_dir = Path(temp) / "env"
            commands = []

            def fake_run(command, **_kwargs):
                commands.append(list(command))
                if "--without-pip" in command:
                    python = env_dir / "bin" / "python"
                    python.parent.mkdir(parents=True)
                    python.write_text("", encoding="utf-8")
                    return subprocess.CompletedProcess(command, 0, "", "")
                return subprocess.CompletedProcess(
                    command, 1, "", "ensurepip is broken"
                )

            with mock.patch.object(
                status_module, "_has_module", return_value=True
            ), mock.patch.object(
                status_module, "_run_quiet", side_effect=fake_run
            ):
                ml_env._create_venv(
                    env_dir, progress=None, cancel=None
                )

            self.assertEqual(len(commands), 2)
            self.assertNotIn("--without-pip", commands[0])
            self.assertIn("--without-pip", commands[1])


class DryRunTests(unittest.TestCase):
    def test_dry_run_does_not_create_environment(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "env"
            stages = []
            result = ml_env.install(
                env_dir=root,
                dry_run=True,
                progress=stages.append,
            )
            self.assertIsNone(result)
            self.assertFalse(root.exists())
            self.assertTrue(any(stage.stage == "plan" for stage in stages))

    def test_dry_run_does_not_touch_existing_marker(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "env"
            root.mkdir()
            marker = root / ml_env.MARKER_NAME
            marker.write_text("untouched", encoding="utf-8")
            with mock.patch.object(
                status_module, "env_ready_for_host"
            ) as ready:
                ml_env.install(env_dir=root, dry_run=True)
            ready.assert_not_called()
            self.assertEqual(
                marker.read_text(encoding="utf-8"), "untouched"
            )

    def test_cancelled_before_start(self):
        import threading

        cancel = threading.Event()
        cancel.set()
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ml_env.InstallCancelled):
                ml_env.install(env_dir=Path(temp) / "env", cancel=cancel)


def _ready_status() -> ml_env.EnvironmentStatus:
    return ml_env.EnvironmentStatus(
        python=str(Path(sys.executable)),
        version=sys.version_info[:2],
        versions={
            "numpy": "2.2.4",
            "Pillow": "11.1.0",
            "onnxruntime": "1.21",
        },
        missing=(),
    )


def _missing_status() -> ml_env.EnvironmentStatus:
    return ml_env.EnvironmentStatus(
        python="/missing/python",
        version=sys.version_info[:2],
        versions={},
        missing=tuple(ml_env.DEPENDENCIES),
    )


if __name__ == "__main__":
    unittest.main()
