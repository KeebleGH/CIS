import hashlib
import io
import os
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

from cis.model_catalog import CLIP_VIT_B32, ModelFile
from cis.model_store import (
    DownloadCancelled,
    ModelIntegrityError,
    ModelStore,
    default_model_root,
)


class FakeResponse:
    def __init__(self, data: bytes, status: int = 200) -> None:
        self._buffer = io.BytesIO(data)
        self.status = status
        self.headers = {}

    def read(self, size: int = -1) -> bytes:
        return self._buffer.read(size)

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self._buffer.close()


class FakeServer:
    def __init__(self, payloads: dict[str, bytes], *, honour_range: bool = True):
        self.payloads = payloads
        self.honour_range = honour_range
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        name = request.full_url.rsplit("/", 1)[-1]
        data = self.payloads[name]
        start = 0
        range_header = request.get_header("Range")
        if range_header and self.honour_range:
            start = int(range_header.removeprefix("bytes=").split("-")[0])
        if start:
            return FakeResponse(data[start:], status=206)
        return FakeResponse(data, status=200)


def make_spec(payloads: dict[str, bytes], *, bad_hash: bool = False):
    files = []
    for name, data in payloads.items():
        digest = hashlib.sha256(data).hexdigest()
        if bad_hash and name == "model.bin":
            digest = "0" * 64
        files.append(ModelFile(name, len(data), digest))
    return replace(
        CLIP_VIT_B32,
        id="test-model",
        repo="example/test",
        revision="0" * 40,
        files=tuple(files),
    )


class ModelStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "models"
        self.payloads = {
            "model.bin": b"model-bytes" * 1000,
            "tags.csv": b"tag_id,name,category\n1,test,0\n",
        }
        self.server = FakeServer(self.payloads)

    def store(self, **kwargs) -> ModelStore:
        return ModelStore(self.root, urlopen=self.server, **kwargs)

    def spec(self, **kwargs):
        return make_spec(self.payloads, **kwargs)

    def test_download_installs_and_verifies(self):
        spec = self.spec()
        store = self.store()
        progress = []
        store.ensure(spec, progress=progress.append)

        self.assertTrue(store.is_installed(spec))
        for file in spec.files:
            self.assertEqual(
                store.file_path(spec, file).read_bytes(),
                self.payloads[file.path],
            )
        self.assertEqual(store.verify(spec), [])
        self.assertEqual(progress[-1].fraction, 1.0)
        self.assertEqual(progress[-1].overall_total, spec.size_bytes)
        self.assertEqual(store.missing_bytes(spec), 0)

    def test_second_download_is_a_noop(self):
        spec = self.spec()
        store = self.store()
        store.download(spec)
        requests = len(self.server.requests)
        store.download(spec)
        self.assertEqual(len(self.server.requests), requests)

    def test_hash_mismatch_leaves_no_final_file(self):
        spec = self.spec(bad_hash=True)
        store = self.store()
        with self.assertRaises(ModelIntegrityError):
            store.download(spec)
        model = store.file_path(spec, spec.files[0])
        self.assertFalse(model.exists())
        self.assertFalse(store.part_path(spec, spec.files[0]).exists())

    def test_resume_uses_range_and_completes(self):
        spec = self.spec()
        store = self.store()
        first = spec.files[0]
        part = store.part_path(spec, first)
        part.parent.mkdir(parents=True)
        part.write_bytes(self.payloads[first.path][:7])

        store.download(spec)

        self.assertTrue(store.is_installed(spec))
        self.assertTrue(
            self.server.requests[0].get_header("Range").startswith("bytes=7-")
        )
        self.assertEqual(
            store.file_path(spec, first).read_bytes(), self.payloads[first.path]
        )

    def test_server_ignoring_range_restarts(self):
        spec = self.spec()
        self.server = FakeServer(self.payloads, honour_range=False)
        store = self.store()
        first = spec.files[0]
        part = store.part_path(spec, first)
        part.parent.mkdir(parents=True)
        part.write_bytes(b"wrong")

        store.download(spec)
        self.assertEqual(
            store.file_path(spec, first).read_bytes(), self.payloads[first.path]
        )

    def test_verify_detects_corruption(self):
        spec = self.spec()
        store = self.store()
        store.download(spec)
        model = store.file_path(spec, spec.files[0])
        data = bytearray(model.read_bytes())
        data[0] ^= 0xFF
        model.write_bytes(bytes(data))

        problems = store.verify(spec)
        self.assertTrue(any("SHA-256" in problem for problem in problems))

    def test_remove(self):
        spec = self.spec()
        store = self.store()
        store.download(spec)
        self.assertTrue(store.remove(spec))
        self.assertFalse(store.model_dir(spec).exists())
        self.assertFalse(store.remove(spec))

    def test_missing_bytes(self):
        spec = self.spec()
        store = self.store()
        self.assertEqual(store.missing_bytes(spec), spec.size_bytes)
        store.download(spec)
        self.assertEqual(store.missing_bytes(spec), 0)

    def test_missing_bytes_accounts_for_partial_file(self):
        spec = self.spec()
        store = self.store()
        first = spec.files[0]
        part = store.part_path(spec, first)
        part.parent.mkdir(parents=True)
        part.write_bytes(self.payloads[first.path][:10])
        self.assertEqual(
            store.missing_bytes(spec), spec.size_bytes - 10
        )

    def test_cancel_keeps_partial_file(self):
        spec = self.spec()
        store = self.store(chunk_size=64 * 1024)
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(DownloadCancelled):
            store.download(spec, cancel=cancel)
        self.assertFalse(store.is_installed(spec))
        self.assertTrue(store.part_path(spec, spec.files[0]).exists())

    def test_partial_file_with_wrong_size_is_discarded(self):
        spec = self.spec()
        store = self.store()
        first = spec.files[0]
        part = store.part_path(spec, first)
        part.parent.mkdir(parents=True)
        part.write_bytes(b"x" * (first.size + 10))
        store.download(spec)
        self.assertTrue(store.is_installed(spec))


class DefaultModelRootTests(unittest.TestCase):
    def test_env_override(self):
        with mock.patch.dict(
            os.environ,
            {"CIS_MODEL_DIR": "/tmp/custom-models"},
            clear=False,
        ):
            os.environ.pop("FANART_SORT_MODEL_DIR", None)
            self.assertEqual(
                default_model_root(), Path("/tmp/custom-models")
            )

    def test_legacy_env_override_is_honoured(self):
        with mock.patch.dict(
            os.environ,
            {"FANART_SORT_MODEL_DIR": "/tmp/legacy-models"},
            clear=False,
        ):
            os.environ.pop("CIS_MODEL_DIR", None)
            self.assertEqual(
                default_model_root(), Path("/tmp/legacy-models")
            )

    def test_current_override_wins_over_legacy(self):
        with mock.patch.dict(
            os.environ,
            {
                "CIS_MODEL_DIR": "/tmp/current-models",
                "FANART_SORT_MODEL_DIR": "/tmp/legacy-models",
            },
            clear=False,
        ):
            self.assertEqual(
                default_model_root(), Path("/tmp/current-models")
            )

    def test_relative_xdg_cache_home_is_ignored(self):
        with mock.patch.dict(
            os.environ,
            {
                "XDG_CACHE_HOME": "relative-cache",
                "HOME": "/tmp/test-home",
            },
            clear=False,
        ):
            os.environ.pop("CIS_MODEL_DIR", None)
            os.environ.pop("FANART_SORT_MODEL_DIR", None)
            self.assertEqual(
                default_model_root(),
                Path("/tmp/test-home/.cache/cis/models"),
            )


if __name__ == "__main__":
    unittest.main()
