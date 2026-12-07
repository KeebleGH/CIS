import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

try:
    import numpy as np
    from PIL import Image
except ImportError:  # pragma: no cover - optional dependencies
    np = None  # type: ignore[assignment]
    Image = None  # type: ignore[assignment]

from fanartsort.inference import (
    ImageEmbedder,
    InferenceError,
    ModelOutputError,
    cosine_similarity,
)
from fanartsort.model_catalog import CLIP_VIT_B32, ModelFile


class FakeIO:
    def __init__(self, name, shape):
        self.name = name
        self.shape = shape
        self.type = "tensor(float)"


class FakeSession:
    def __init__(
        self,
        output,
        *,
        input_name="input",
        input_shape=("batch", 3, 224, 224),
        output_name="output",
        output_shape=None,
    ):
        self.output = np.asarray(output, dtype=np.float32)
        self.input_name = input_name
        self.input_shape = list(input_shape)
        self.output_name = output_name
        self.output_shape = output_shape or ["batch", self.output.shape[-1]]
        self.feeds = None

    def get_inputs(self):
        return [FakeIO(self.input_name, self.input_shape)]

    def get_outputs(self):
        return [FakeIO(self.output_name, self.output_shape)]

    def run(self, _names, feeds):
        self.feeds = feeds
        return [self.output]


@unittest.skipIf(np is None or Image is None, "numpy and Pillow required")
class EmbedderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)

    def make_spec(self, config):
        config_path = self.folder / "preprocessor_config.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        files = (
            ModelFile("model.onnx", 1, "0" * 64),
            ModelFile(
                "preprocessor_config.json",
                config_path.stat().st_size,
                "0" * 64,
            ),
        )
        return replace(
            CLIP_VIT_B32,
            id="test-clip",
            repo="example/test",
            revision="0" * 40,
            files=files,
        )

    def clip_config(self):
        return {
            "crop_size": {"height": 224, "width": 224},
            "do_normalize": True,
            "image_mean": [0.48145466, 0.4578275, 0.40821073],
            "image_std": [0.26862954, 0.26130258, 0.27577711],
            "resample": 3,
            "size": {"shortest_edge": 224},
        }

    def test_clip_embedding_is_normalized_and_batched(self):
        spec = self.make_spec(self.clip_config())
        output = np.zeros((2, 512), dtype=np.float32)
        output[0, 0], output[0, 1] = 3.0, 4.0
        output[1, 0], output[1, 1] = 0.0, 5.0
        session = FakeSession(
            output,
            input_name="pixel_values",
            input_shape=["batch_size", "num_channels", "height", "width"],
            output_name="image_embeds",
            output_shape=["batch_size", 512],
        )
        embedder = ImageEmbedder(self.folder, spec, session=session)
        vectors = embedder.embed_many(
            [Image.new("RGB", (100, 50)), Image.new("RGB", (50, 100))]
        )

        self.assertEqual(vectors.shape, (2, 512))
        feed = session.feeds["pixel_values"]
        self.assertEqual(feed.shape, (2, 3, 224, 224))
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), [1.0, 1.0])
        np.testing.assert_allclose(vectors[0, :2], [0.6, 0.8], atol=1e-6)
        np.testing.assert_allclose(vectors[1, :2], [0.0, 1.0], atol=1e-6)

    def test_sequence_output_is_mean_pooled(self):
        spec = self.make_spec(self.clip_config())
        output = np.zeros((1, 50, 512), dtype=np.float32)
        output[0, :, 0] = 3.0
        output[0, :, 1] = 4.0
        session = FakeSession(
            output,
            input_name="pixel_values",
            input_shape=["batch_size", 3, 224, 224],
            output_name="last_hidden_state",
            output_shape=["batch_size", 50, 512],
        )
        embedder = ImageEmbedder(self.folder, spec, session=session)
        vector = embedder.embed(Image.new("RGB", (50, 50)))
        np.testing.assert_allclose(vector[:2], [0.6, 0.8], atol=1e-6)

    def test_missing_model_raises(self):
        spec = self.make_spec(self.clip_config())
        embedder = ImageEmbedder(self.folder, spec)
        with self.assertRaises(InferenceError):
            embedder.embed(Image.new("RGB", (10, 10)))
        with self.assertRaises(InferenceError):
            embedder.load()

    def test_load_initializes_the_session(self):
        spec = self.make_spec(self.clip_config())
        session = FakeSession(
            np.zeros((1, 512), dtype=np.float32),
            input_name="pixel_values",
            input_shape=["batch_size", 3, 224, 224],
            output_name="image_embeds",
            output_shape=["batch_size", 512],
        )
        embedder = ImageEmbedder(self.folder, spec, session=session)
        embedder.load()

        self.assertEqual(embedder._input_name, "pixel_values")
        self.assertEqual(embedder._output_name, "image_embeds")

    def test_bad_output_shape_raises(self):
        spec = self.make_spec(self.clip_config())
        session = FakeSession(
            np.zeros((1, 2, 3, 4), dtype=np.float32),
            input_name="pixel_values",
            input_shape=["batch_size", 3, 224, 224],
        )
        embedder = ImageEmbedder(self.folder, spec, session=session)
        with self.assertRaises(ModelOutputError):
            embedder.embed(Image.new("RGB", (10, 10)))

    def test_cosine_similarity(self):
        self.assertAlmostEqual(cosine_similarity([1, 0], [1, 0]), 1.0)
        self.assertAlmostEqual(cosine_similarity([1, 0], [0, 1]), 0.0)
        self.assertAlmostEqual(cosine_similarity([3, 4], [6, 8]), 1.0)
        with self.assertRaises(ValueError):
            cosine_similarity([1, 2], [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
