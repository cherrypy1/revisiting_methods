import unittest

from pipelines.flux2_klein_base.guidance import apg, cfg, cfg0s, cfgpp, oseg, pag, sag, seg, tcfg
from pipelines.flux2_klein_base.guidance.common import Term, combine, flow_step, role_latents, routed_step


class GuidanceTests(unittest.TestCase):
    def test_role_latents(self):
        self.assertEqual(role_latents(10, 2, "off"), {"positive": 10, "negative": 10})
        self.assertEqual(role_latents(10, 2, "latent"), {"positive": 12, "negative": 12})
        self.assertEqual(role_latents(10, 2, "positive"), {"positive": 12, "negative": 10})
        self.assertEqual(role_latents(10, 2, "negative"), {"positive": 10, "negative": 8})

    def test_cfg(self):
        terms = cfg.terms(4, 2, 3)
        self.assertEqual([(term.coefficient, term.role) for term in terms], [(-2, "negative"), (3, "positive")])
        self.assertEqual(combine(terms), 8)

    def test_cfgpp_scale(self):
        self.assertAlmostEqual(cfgpp.scale(2, 0.8, 0.6), 3.2)
        terms = cfgpp.cfgpp_terms(4, 2, 2, 0.8, 0.6)
        self.assertAlmostEqual(combine(terms), 8.4)

    def test_cfg_zero_init(self):
        terms = cfg0s.cfg0s_terms(4, 2, 3, step=0, zero_steps=2, zero_init=True, optimize=False)
        self.assertEqual(combine(terms), 0)
        self.assertEqual([(term.coefficient, term.role) for term in terms], [(1, "positive")])
        self.assertEqual(
            routed_step(terms, {"positive": 12, "negative": 10}, 1, 0.75),
            12,
        )

    def test_seg_blurs_full_query_and_oseg_blurs_orthogonal_query(self):
        try:
            import torch
            from pipelines.flux2_klein_base.guidance.processors import blur_query
        except ImportError:
            self.skipTest("torch or diffusers is not installed")

        query = torch.tensor(
            [[[[1.0, 1.0]], [[3.0, 1.0]], [[5.0, 1.0]], [[7.0, 1.0]]]]
        )
        key = torch.tensor([[[[1.0, 0.0]]] * 4])
        seg_query = blur_query(query, key, 0, 4, 2, 2, 10000)
        oseg_query = blur_query(query, key, 0, 4, 2, 2, 10000, orthogonal=True)

        self.assertTrue(torch.allclose(seg_query, torch.tensor([[[[4.0, 1.0]]] * 4])))
        self.assertTrue(torch.allclose(oseg_query, torch.tensor([[[[0.0, 1.0]]] * 4])))

    def test_attention_guidance_terms(self):
        self.assertEqual(combine(pag.terms(5, 1, 3, 4, 2)), 21)
        self.assertEqual(combine(sag.terms(5, 1, -1, 4, 2)), 21)
        self.assertEqual(combine(seg.terms(5, 1, -1, 4, 2)), 21)
        self.assertEqual(combine(oseg.terms(5, 1, 3, 4, 2)), 21)

    def test_flow_transition(self):
        self.assertAlmostEqual(flow_step(10, 4, 1, 0.75), 9)
        terms = [Term(0.25, "negative", 4), Term(0.75, "positive", 8)]
        value = routed_step(terms, {"negative": 10, "positive": 14}, 1, 0.75)
        self.assertAlmostEqual(value, 11.25)

    def test_coefficients_sum_to_one(self):
        families = [
            cfg.terms(0, 0, 7),
            pag.terms(0, 0, 0, 4.5, 1.5),
            sag.terms(0, 0, 0, 5, 0.4),
            seg.terms(0, 0, 0, 4, 2),
            oseg.terms(0, 0, 0, 4, 0.75),
        ]
        for terms in families:
            self.assertAlmostEqual(sum(term.coefficient for term in terms), 1)

    def test_tcfg_and_apg_tensors(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed")

        positive = torch.tensor([[[2.0, 0.0]]])
        negative = torch.tensor([[[0.0, 1.0]]])
        projected = tcfg.project(positive, negative, rank=1)
        self.assertEqual(projected.shape, negative.shape)

        metadata = {}
        velocity, momentum = apg.velocity(
            torch.tensor([[[3.0, 2.0]]]),
            torch.tensor([[[1.0, 2.0]]]),
            positive,
            negative,
            torch.tensor(0.5),
            4,
            metadata=metadata,
        )
        self.assertEqual(velocity.shape, positive.shape)
        self.assertEqual(momentum.shape, positive.shape)
        self.assertIn("raw_update_norm", metadata)
        self.assertIn("projected_update_norm", metadata)

    def test_zero_shared_delta_matches_apg_off(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed")

        latent = torch.tensor([[[1.0, 2.0]]])
        zero = torch.zeros_like(latent)
        shared = role_latents(latent, zero, "latent")
        baseline = role_latents(latent, zero, "off")
        self.assertTrue(torch.equal(shared["positive"], baseline["positive"]))
        self.assertTrue(torch.equal(shared["negative"], baseline["negative"]))


if __name__ == "__main__":
    unittest.main()
