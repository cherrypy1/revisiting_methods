"""Meaningful CPU checks; run with the cluster's GNU14/PyTorch environment."""
from __future__ import annotations

import contextlib
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import torch
from torch import nn
from diffusers.models.transformers.transformer_flux2 import Flux2TransformerBlock, Flux2SingleTransformerBlock
import flux_repr_observer as obs
import flux_repr_pilot as pilot
from flux_repr_report import cosine, metrics_for

torch.set_num_threads(1)


class TinyTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer_blocks = nn.ModuleList([Flux2TransformerBlock(32, 2, 16) for _ in range(5)])
        self.single_transformer_blocks = nn.ModuleList([Flux2SingleTransformerBlock(32, 2, 16) for _ in range(20)])
    @contextlib.contextmanager
    def cache_context(self, name):
        yield
    def forward(self, hidden_states, encoder_hidden_states, **kwargs):
        img, txt = hidden_states, encoder_hidden_states
        dual_mod = torch.full((1, 1, 192), .08)
        single_mod = torch.full((1, 1, 96), .08)
        for block in self.transformer_blocks:
            txt, img = block(img, txt, dual_mod, dual_mod)
        value = torch.cat([txt, img], dim=1)
        for block in self.single_transformer_blocks:
            value = block(value, None, single_mod)
        return (value[:, -hidden_states.shape[1]:],)


class TinyScheduler:
    def step(self, model_output, timestep, sample, return_dict=False):
        return (sample - .01 * model_output,)


class TinyPipe:
    def __init__(self):
        self.transformer, self.scheduler = TinyTransformer(), TinyScheduler()


TOKENS = {"word_indices": [[0], [1]], "prompt_indices": [0, 1], "words": ["red", "cat"]}


def tiny_generate(pipe, scale=1.):
    g = torch.Generator().manual_seed(13)
    sample = torch.randn(1, 4, 32, generator=g)
    cond = torch.randn(1, 3, 32, generator=g)
    ids = torch.tensor([[[0, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 1, 1, 0]]])
    with torch.no_grad():
        for i in range(30):
            with pipe.transformer.cache_context("cond"):
                positive = pipe.transformer(hidden_states=sample, encoder_hidden_states=cond, img_ids=ids)[0]
            with pipe.transformer.cache_context("uncond"):
                negative = pipe.transformer(hidden_states=sample, encoder_hidden_states=cond * 0, img_ids=ids)[0]
            sample = pipe.scheduler.step(scale * positive + .1 * negative, 30-i, sample, return_dict=False)[0]
    return sample


class AttentionTests(unittest.TestCase):
    def test_full_key_normalization_and_identity_mask(self):
        q = torch.zeros(1, 5, 1, 2)
        k = torch.zeros_like(q)
        value = obs.effective_attention(q, k, None, 4, 1, (2, 2), [[0]], [0])
        self.assertTrue(torch.allclose(value["word_maps"], torch.full((1, 2, 2), .2)))
        mask = torch.zeros(5, 5)
        mask[1:, 1:] = -torch.inf
        mask[torch.arange(1, 5), torch.arange(1, 5)] = 0
        value = obs.effective_attention(q, k, mask, 4, 1, (2, 2), [[0]], [0])
        self.assertTrue(torch.allclose(value["word_maps"], torch.full((1, 2, 2), .5)))
        boolean = mask != -torch.inf
        other = obs.effective_attention(q, k, boolean, 4, 1, (2, 2), [[0]], [0])
        self.assertTrue(torch.equal(value["word_maps"], other["word_maps"]))

    def test_flux_coordinate_axes(self):
        ids = torch.tensor([[[0, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 1, 1, 0]]])
        self.assertEqual(obs.spatial_grid(ids), (2, 2))
        with self.assertRaises(ValueError): obs.spatial_grid(ids.flip(1))

    def test_conditional_perturbation_maps_and_negative_semantics(self):
        pipe = TinyPipe()
        observer = obs.FluxObserver(pipe, TOKENS)
        observer.layer, observer.grid, observer.image_len, observer.text_len = 'd0', (2, 2), 4, 3
        q = torch.zeros(1, 7, 2, 16)
        for branch in ('cond', 'pag', 'oseg', 'uncond', 'seg', 'sag', 'uncond_oseg'):
            observer.branch = branch
            observer._capture_attention(q, q, None)
            has_words = 'word_maps' in observer.attention[observer._key('d0')]
            self.assertEqual(has_words, branch in ('cond', 'pag', 'oseg'))

    def test_real_blocks_output_preservation_complete_coverage_and_replay(self):
        torch.manual_seed(3)
        pipe = TinyPipe()
        expected = tiny_generate(pipe)
        with obs.FluxObserver(pipe, TOKENS) as observer:
            actual = tiny_generate(pipe)
        reference = observer.payload()
        self.assertTrue(torch.equal(expected, actual))
        self.assertEqual(len(reference['features']), 6*25*2)
        self.assertEqual(len(reference['attention']), 6*25*2)
        with obs.FluxObserver(pipe, TOKENS, reference=reference) as observer:
            replay_output = tiny_generate(pipe, scale=1.7)
        replay = observer.payload()
        self.assertTrue(torch.equal(replay_output, expected))
        for x, y in zip(reference['latents'], replay['latents']): self.assertTrue(torch.equal(x, y))

    def test_context_cleanup_on_failure(self):
        import diffusers.models.transformers.transformer_flux2 as module
        pipe = TinyPipe()
        original_forward = pipe.transformer.forward
        original_dispatch = module.dispatch_attention_fn
        with self.assertRaisesRegex(RuntimeError, 'intentional'):
            with obs.FluxObserver(pipe, TOKENS): raise RuntimeError('intentional')
        self.assertEqual(pipe.transformer.forward, original_forward)
        self.assertIs(module.dispatch_attention_fn, original_dispatch)

    def test_native_sag_saliency_path_is_captured_without_changing_output(self):
        from cfgbench.models.diffusers_adapter import _load_source_class
        native = _load_source_class('_test_repr_sag', ROOT/'pipelines/flux2_klein_base/sag.py',
                                    'Flux2KleinSAGPipeline')
        module = sys.modules[native.__module__]
        cls = type('Flux2KleinSAGPipeline', (TinyPipe,), {'__module__': native.__module__})
        pipe = cls()
        q, k, v = [torch.randn(1, 7, 2, 16) for _ in range(3)]
        expected = module._attention_with_probs(q, k, v, None, 3, 4)
        with obs.FluxObserver(pipe, TOKENS) as observer:
            observer.branch, observer.layer = 'uncond', 'd0'
            observer.grid, observer.image_len, observer.text_len = (2,2), 4, 3
            actual = module._attention_with_probs(q, k, v, None, 3, 4)
        self.assertTrue(torch.equal(expected[0], actual[0]))
        self.assertTrue(torch.equal(expected[1], actual[1]))
        self.assertIn('01|uncond|d0', observer.attention)

    def test_zero_update_has_no_defined_angle(self):
        self.assertIsNone(cosine(torch.zeros(5), torch.ones(5)))

    def test_negative_oseg_branch_compares_to_cfg_unconditional(self):
        feature = torch.ones(4, 3)
        basic = {'text_mass_by_head': torch.ones(2)}
        trace = {'features': {'01|uncond_oseg|d0': feature}, 'attention': {'01|uncond_oseg|d0': basic}}
        ref = {'features': {'01|uncond|d0': feature, '01|cond|d0': feature*7},
               'attention': {'01|uncond|d0': basic}}
        rows = metrics_for(trace, ref, 'oseg', 0, {'id': 'x', 'group': 'random'}, 'cfg_replay')
        self.assertEqual(rows[0]['repr_relative_l2'], 0)
        self.assertEqual(rows[0]['reference_branch'], 'uncond')


class RecoveryTests(unittest.TestCase):
    def test_record_detects_content_corruption_and_wrong_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            files = {}
            for name in ('image.png', 'trajectory.pt', 'replay.pt'):
                (p/name).write_bytes(b'abcd')
                files[name] = {'size': 4, 'sha256': pilot.digest(p/name)}
            pilot.write_json(p/'record.json', {'identity': {'x': 1}, 'files': files, 'steps': 30,
                                               'snapshots': list(obs.SNAPSHOTS)})
            self.assertTrue(pilot.valid_record(p, {'x': 1}, deep=True))
            self.assertFalse(pilot.valid_record(p, {'x': 2}))
            (p/'trajectory.pt').write_bytes(b'abce')
            self.assertFalse(pilot.valid_record(p, {'x': 1}, deep=True))

    def test_invalid_generation_never_starts_dpg(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'plan.json').write_text('{}')
            pilot.write_json(root/'smoke.json', {'passed': True, 'plan_sha256': pilot.digest(root/'plan.json')})
            manifest={'seeds':[0], 'prompts':[{'id':'x', 'text':'x'}]}
            with patch.object(pilot, 'read_study', return_value=(manifest, {})), \
                 patch.object(pilot, 'load_handle', side_effect=RuntimeError('generation failed')), \
                 patch.object(pilot, 'evaluate') as evaluate:
                with self.assertRaisesRegex(RuntimeError, 'generation failed'): pilot.run_method(root, 'cfg')
                evaluate.assert_not_called()

    def test_corrupt_score_is_rescored(self):
        from cfgbench.benchmarks.dpg import DPGAdapter
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'plan.json').write_text('{}')
            p={'id':'x', 'text':'x', 'group':'random'}
            manifest={'seeds':[0], 'prompts':[p]}
            directory=pilot.sample_dir(root, 'cfg', 0, 'x')
            directory.mkdir(parents=True)
            (directory/'image.png').write_bytes(b'PNG')
            pilot.write_json(directory/'record.json', {'files': {'image.png': {'sha256': pilot.digest(directory/'image.png')}}})
            (directory/'score.json').write_text('{broken')
            with patch.object(DPGAdapter, 'evaluate', return_value={'x': {'dpg': .75}}) as evaluate:
                pilot.evaluate(root, 'cfg', manifest, {})
                evaluate.assert_called_once()
            self.assertEqual(json.loads((directory/'score.json').read_text())['dpg'], .75)

    def test_retry_completion_detects_same_size_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); (root/'plan.json').write_text('{}')
            manifest={'seeds':[0,1], 'prompts':[{'id':str(i),'text':'x'} for i in range(12)]}
            for seed in manifest['seeds']:
                for p in manifest['prompts']:
                    directory=pilot.sample_dir(root,'cfg',seed,p['id']); directory.mkdir(parents=True)
                    files={}
                    for name in ('image.png','trajectory.pt','replay.pt'):
                        (directory/name).write_bytes(b'abcd')
                        files[name]={'size':4,'sha256':pilot.digest(directory/name)}
                    identity=pilot.sample_identity(root,'cfg',seed,p)
                    pilot.write_json(directory/'record.json', {'identity':identity,'files':files,'steps':30,
                                                               'snapshots':list(obs.SNAPSHOTS)})
                    pilot.write_json(directory/'score.json', {'identity':identity,'dpg':.5,
                                                              'image_sha256':files['image.png']['sha256']})
            pilot.write_json(root/'runs/cfg/summary.json', {'n':24,'plan_sha256':pilot.digest(root/'plan.json')})
            self.assertTrue(pilot.complete_method(root,'cfg',manifest,deep=True))
            (pilot.sample_dir(root,'cfg',0,'0')/'trajectory.pt').write_bytes(b'abce')
            self.assertFalse(pilot.complete_method(root,'cfg',manifest,deep=True))

    def test_freeze_selection_has_8_random_4_spread_no_overlap(self):
        original = ROOT/'experiments/sana_dpg100_20261001/prompts.json'
        data=json.loads(original.read_text())
        settings={m: {} for m in pilot.METHODS}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for i,m in enumerate(pilot.METHODS):
                run=root/m/'current'; (run/'scores').mkdir(parents=True)
                pilot.write_json(run/'run.json', {'settings': {}, 'pipeline': 'pipelines.flux2_klein_base.'+m,
                                                   'prompt_manifest_sha256': pilot.digest(original)})
                for p in data['prompts']:
                    high=p['id'] in ('partiprompts297','partiprompts19','diffusiondb16','diffusiondb22')
                    pilot.write_json(run/'scores'/(p['id']+'.json'), {'id':p['id'], 'dpg': float(high and i%2)})
            manifest=pilot.select_prompts(original, root, settings)
            self.assertEqual(len(manifest['prompts']),12)
            self.assertEqual(sum(p['group']=='random' for p in manifest['prompts']),8)
            self.assertEqual(sum(p['group']=='disagreement' for p in manifest['prompts']),4)
            self.assertEqual(len({p['id'] for p in manifest['prompts']}),12)


if __name__ == '__main__':
    unittest.main(verbosity=2)
