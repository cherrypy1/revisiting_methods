"""Exercise guidance through real Diffusers attention.forward, including its kwarg filter."""

import inspect
import unittest


class FluxAttentionKwargsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
            from diffusers.models.transformers.transformer_flux2 import (
                Flux2Attention, Flux2ParallelSelfAttention,
            )
            from pipelines.flux2_klein_base.guidance.processors import (
                GuidanceAttnProcessor, GuidanceParallelAttnProcessor,
            )
        except ImportError as error:
            raise unittest.SkipTest(str(error))
        cls.torch = torch
        cls.double = Flux2Attention
        cls.single = Flux2ParallelSelfAttention
        cls.double_processor = GuidanceAttnProcessor
        cls.single_processor = GuidanceParallelAttnProcessor

    def test_guidance_survives_diffusers_filter_and_changes_attention(self):
        torch = self.torch
        torch.manual_seed(0)
        image = torch.randn(1, 4, 8)
        text = torch.randn(1, 2, 8)
        for mode in ("pag", "sag", "seg", "oseg"):
            prefix = "seg" if mode == "oseg" else mode
            params = {f"{prefix}_image_seq_len": 4, f"{prefix}_text_seq_len": 2,
                      f"{prefix}_image_height": 2, f"{prefix}_image_width": 2}
            for kind in ("double", "single"):
                with self.subTest(mode=mode, kind=kind):
                    if kind == "double":
                        processor = self.double_processor(mode, sigma=2)
                        attention = self.double(query_dim=8, heads=2, dim_head=4,
                                                added_kv_proj_dim=8, processor=processor)
                        args = {"hidden_states": image, "encoder_hidden_states": text}
                    else:
                        processor = self.single_processor(mode, sigma=2)
                        attention = self.single(query_dim=8, heads=2, dim_head=4,
                                                mlp_ratio=2, processor=processor)
                        args = {"hidden_states": torch.cat([text, image], dim=1)}
                    with torch.no_grad():
                        baseline = attention(**args)
                        processor.do_record = mode == "sag"
                        processor.do_perturb = mode != "sag"
                        changed = attention(**args, guidance_kwargs=params)
                    self.assertIn("guidance_kwargs", inspect.signature(processor.__call__).parameters)
                    if mode == "sag":
                        self.assertIsNotNone(processor.attention_probs)
                        self.assertEqual(processor.attention_probs.shape, (2, 4, 4))
                        self.assertTrue(torch.isfinite(processor.attention_probs).all())
                        original = baseline[0] if kind == "double" else baseline
                        result = changed[0] if kind == "double" else changed
                        self.assertTrue(torch.allclose(original, result, atol=1e-6))
                    else:
                        original = baseline[0] if kind == "double" else baseline
                        result = changed[0] if kind == "double" else changed
                        self.assertFalse(torch.allclose(original, result, atol=1e-6))
                        self.assertTrue(torch.isfinite(result).all())


if __name__ == "__main__":
    unittest.main()
