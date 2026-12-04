import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "torch is unavailable")
class SanaGuidanceTests(unittest.TestCase):
    def test_sag_flow_correction_matches_noise_difference(self):
        from pipelines.sana.pipeline_sana_methods import _GuidanceWrapper

        class Transformer(torch.nn.Module):
            def forward(self, hidden_states, **kwargs):
                return (2 * hidden_states,)

        pipe = SimpleNamespace(scheduler=SimpleNamespace(sigmas=torch.tensor([0.5])))
        wrapper = _GuidanceWrapper(Transformer(), pipe, "sag", sag_blur_sigma=1.0)
        x = torch.ones(2, 1, 3, 3)
        uncond = 2 * x[:1]
        with patch("pipelines.sana.pipeline_sana_methods._gaussian_blur_2d",
                   side_effect=lambda img, *args: img + 0.4):
            ptb, delta = wrapper._sag_degraded(
                x, {"timestep": torch.zeros(2)}, 1, uncond, torch.ones_like(uncond) * 2)
        degraded = x[:1] + 0.5 * delta
        noise_difference = (x[:1] + 0.5 * uncond) - (degraded + 0.5 * ptb)
        torch.testing.assert_close(uncond - ptb - delta, noise_difference / 0.5)

        pipe.scheduler.sigmas = torch.tensor([1.0])
        ptb, delta = wrapper._sag_degraded(
            x, {"timestep": torch.zeros(2)}, 1, uncond, torch.ones_like(uncond) * 2)
        torch.testing.assert_close(uncond - ptb - delta, torch.zeros_like(uncond))

    def test_seg_and_oseg_use_paper_branches(self):
        from pipelines.sana.pipeline_sana_methods import _GuidanceWrapper

        class Transformer(torch.nn.Module):
            config = SimpleNamespace(timestep_scale=1.0)
            dtype = torch.float32

            def forward(self, hidden_states, **kwargs):
                return (torch.tensor([2.0, 4.0]).reshape(2, 1, 1, 1),)

        pipe = SimpleNamespace(
            scheduler=SimpleNamespace(timesteps=torch.tensor([10.0])),
            guidance_scale=3.0, do_classifier_free_guidance=True,
        )
        latent = torch.zeros(2, 1, 1, 1)
        for method, expected in (("seg", 2 + 3 * (4 - 2) + 0.5 * (2 - 1)),
                                 ("oseg", 4 + (3 - 1) * (4 - 1) + 0.5 * (4 - 3))):
            with self.subTest(method=method):
                wrapper = _GuidanceWrapper(Transformer(), pipe, method, ptb_scale=0.5)
                wrapper._perturbed = lambda *args, conditional=True: torch.full(
                    (1, 1, 1, 1), 3.0 if conditional else 1.0)
                pair = wrapper(latent, timestep=torch.full((2,), 10.0))[0]
                guided = pair[:1] + pipe.guidance_scale * (pair[1:2] - pair[:1])
                torch.testing.assert_close(guided, torch.full_like(guided, expected))

    def test_apg_projects_clean_latent(self):
        from pipelines.sana.pipeline_sana_methods import _GuidanceWrapper

        class Transformer(torch.nn.Module):
            config = SimpleNamespace(timestep_scale=1.0)
            dtype = torch.float32

            def forward(self, hidden_states, **kwargs):
                return (torch.tensor([[[[1.0, 0.0]]], [[[0.0, 1.0]]]]),)

        pipe = SimpleNamespace(
            scheduler=SimpleNamespace(timesteps=torch.tensor([10.0]),
                                      sigmas=torch.tensor([0.5, 0.0])),
            guidance_scale=3.0, do_classifier_free_guidance=True,
        )
        wrapper = _GuidanceWrapper(Transformer(), pipe, "apg", apg_eta=0.0,
                                   apg_step_radius=100.0, apg_momentum=0.0)
        x = torch.tensor([[[[0.7, -0.3]]]])
        pair = wrapper(torch.cat([x, x]), timestep=torch.full((2,), 10.0))[0]
        guided = pair[:1] + pipe.guidance_scale * (pair[1:2] - pair[:1])
        x0_u = x - 0.5 * torch.tensor([[[[1.0, 0.0]]]])
        x0_c = x - 0.5 * torch.tensor([[[[0.0, 1.0]]]])
        delta = x0_c - x0_u
        parallel = (delta * x0_c).sum() / (x0_c * x0_c).sum() * x0_c
        expected = (x - (x0_c + 2.0 * (delta - parallel))) / 0.5
        torch.testing.assert_close(guided, expected)

    def test_cfg0s_state_resets_for_each_generation(self):
        from pipelines.sana.pipeline_sana_methods import _GuidanceWrapper

        class Transformer(torch.nn.Module):
            config = SimpleNamespace(timestep_scale=1.0)
            dtype = torch.float32

            def forward(self, hidden_states, **kwargs):
                return (torch.tensor([2.0, 4.0]).reshape(2, 1, 1, 1),)

        pipe = SimpleNamespace(
            scheduler=SimpleNamespace(timesteps=torch.tensor([10.0, 5.0])),
            guidance_scale=4.5,
            do_classifier_free_guidance=True,
        )
        wrapper = _GuidanceWrapper(Transformer(), pipe, "cfg0s", zero_steps=1)
        latent = torch.zeros(2, 1, 1, 1)
        first = wrapper(latent, timestep=torch.full((2,), 10.0))[0]
        wrapper(latent, timestep=torch.full((2,), 5.0))
        repeated = wrapper(latent, timestep=torch.full((2,), 10.0))[0]
        self.assertTrue(torch.equal(first, repeated))
        self.assertEqual(wrapper._step, 1)

    def test_cfgpp_offset_matches_paper_dpm2m_steps(self):
        try:
            from diffusers import DPMSolverMultistepScheduler
        except ImportError:
            self.skipTest("diffusers is unavailable")

        scheduler = DPMSolverMultistepScheduler(
            algorithm_type="dpmsolver++", prediction_type="flow_prediction",
            solver_order=2, solver_type="midpoint", use_flow_sigmas=True,
            flow_shift=3.0, lower_order_final=False, final_sigmas_type="zero",
        )
        scheduler.set_timesteps(20)
        sigmas = scheduler.sigmas
        x = torch.tensor([[[[0.7, -0.4]]]])
        velocities = (
            (torch.tensor([[[[0.2, 0.6]]]]), torch.tensor([[[[-0.1, 0.3]]]])),
            (torch.tensor([[[[0.5, -0.2]]]]), torch.tensor([[[[0.1, 0.4]]]])),
            (torch.tensor([[[[0.1, 0.3]]]]), torch.tensor([[[[-0.3, 0.2]]]])),
        )
        previous_uncond = None
        previous_h = None
        for i, (uncond, cond) in enumerate(velocities):
            sigma, next_sigma = sigmas[i], sigmas[i + 1]
            alpha, next_alpha = 1 - sigma, 1 - next_sigma
            d_uncond = x - sigma * uncond
            d_guided = d_uncond + 0.6 * ((x - sigma * cond) - d_uncond)
            base = scheduler.step(uncond, scheduler.timesteps[i], x).prev_sample
            actual = base + next_alpha * (d_guided - d_uncond)
            b = next_sigma / sigma
            expected = b * x + next_alpha * d_guided - b * alpha * d_uncond
            if previous_uncond is not None:
                h = math.log(float(next_alpha / next_sigma)) - math.log(float(alpha / sigma))
                r = previous_h / h
                expected += (next_alpha - b * alpha) / (2 * r) * (d_uncond - previous_uncond)
            torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
            previous_uncond = d_uncond
            previous_h = (
                math.inf if float(alpha) == 0.0 else
                math.log(float(next_alpha / next_sigma)) - math.log(float(alpha / sigma))
            )
            x = actual


if __name__ == "__main__":
    unittest.main()
