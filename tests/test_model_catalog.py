import unittest

from fanartsort.model_catalog import (
    CLIP_VIT_B32,
    MODEL_CATALOG,
    default_embedder,
    embedder_models,
    get_model,
    human_size,
    resolve_url,
    validate_catalog,
)


class CatalogTests(unittest.TestCase):
    def test_catalog_is_consistent(self):
        validate_catalog()

    def test_clip_is_the_only_model(self):
        self.assertEqual([spec.id for spec in MODEL_CATALOG], ["clip-vit-b32"])
        self.assertEqual(
            [spec.id for spec in embedder_models()], ["clip-vit-b32"]
        )
        self.assertIs(default_embedder(), CLIP_VIT_B32)
        self.assertIs(get_model("clip-vit-b32"), CLIP_VIT_B32)

    def test_removed_models_are_unknown(self):
        for model_id in ("eva02-v3", "eva02-2026-canary", "dinov2-small"):
            with self.assertRaises(KeyError):
                get_model(model_id)

    def test_metadata_and_embedding(self):
        self.assertEqual(CLIP_VIT_B32.role, "embedder")
        self.assertEqual(CLIP_VIT_B32.family, "CLIP")
        self.assertIsNone(CLIP_VIT_B32.data_cutoff)
        self.assertEqual(CLIP_VIT_B32.preprocess, "clip")
        self.assertEqual(CLIP_VIT_B32.embed_dim, 512)
        self.assertEqual(CLIP_VIT_B32.input_size, 224)
        self.assertTrue(CLIP_VIT_B32.default)

    def test_sizes_and_hashes(self):
        for spec in MODEL_CATALOG:
            self.assertGreater(spec.size_bytes, 0)
            for file in spec.files:
                self.assertEqual(len(file.sha256), 64)
                self.assertGreater(file.size, 0)
        self.assertLess(CLIP_VIT_B32.size_bytes, 100_000_000)

    def test_url_is_pinned_to_commit(self):
        url = resolve_url(CLIP_VIT_B32, CLIP_VIT_B32.onnx_file)
        self.assertIn(CLIP_VIT_B32.revision, url)
        self.assertTrue(url.startswith("https://huggingface.co/"))
        self.assertTrue(url.endswith("/vision_model_quantized.onnx"))

    def test_human_size(self):
        self.assertEqual(human_size(0), "0 B")
        self.assertEqual(human_size(999), "999 B")
        self.assertEqual(human_size(1_000), "1 KB")
        self.assertEqual(human_size(89_117_001), "89.1 MB")


if __name__ == "__main__":
    unittest.main()
