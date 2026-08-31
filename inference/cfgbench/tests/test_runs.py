import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cfgbench.benchmarks.base import PromptSpec
from cfgbench.core.layout import CampaignPaths, ItemRef, build_sidecar, write_json_atomic
from cfgbench.core.shard import Shard
from cfgbench.runs import MODEL_ID, RunRequest, _generation_shards, _validation_shards, resolve


PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d4944415408d763f8ffff3f0005fe02fea73581780000000049454e44ae426082"
)


class Bench:
    def prompts(self):
        return [
            PromptSpec("0", "a cat", "object"),
            PromptSpec("1", "a sign", "text"),
            PromptSpec("2", "a fact", "reasoning"),
        ]


class RunTests(unittest.TestCase):
    def test_no_cfg_rejects_role_modes(self):
        with self.assertRaisesRegex(ValueError, "no_cfg supports"):
            resolve(RunRequest("flux2_klein_base", "no_cfg", "positive", "geneval"))

    def test_fingerprint_changes_with_seed(self):
        config = Path(__file__).parents[2] / "configs" / "flux2_klein_base" / "cfg.yaml"
        with patch("cfgbench.runs.get_benchmark", return_value=Bench()), patch(
            "cfgbench.runs.method_config_path", return_value=config
        ), patch("cfgbench.runs.load_method_params", return_value={"num_inference_steps": 30}):
            _, first, _ = resolve(RunRequest("flux2_klein_base", "cfg", "off", "oneig", seed=0))
            _, same, _ = resolve(RunRequest("flux2_klein_base", "cfg", "off", "oneig", seed=0))
            _, changed, _ = resolve(RunRequest("flux2_klein_base", "cfg", "off", "oneig", seed=1))
        self.assertEqual(first, same)
        self.assertNotEqual(first, changed)

    def test_random_prompt_limit_is_reproducible(self):
        config = Path(__file__).parents[2] / "configs" / "flux2_klein_base" / "cfg.yaml"
        with patch("cfgbench.runs.get_benchmark", return_value=Bench()), patch(
            "cfgbench.runs.method_config_path", return_value=config
        ), patch("cfgbench.runs.load_method_params", return_value={"num_inference_steps": 30}):
            first, _, first_prompts = resolve(
                RunRequest("flux2_klein_base", "cfg", "latent", "oneig", limit=2, sample_seed=7)
            )
            same, _, same_prompts = resolve(
                RunRequest("flux2_klein_base", "pag", "latent", "oneig", limit=2, sample_seed=7)
            )
        self.assertEqual(
            [(prompt.category, prompt.id) for prompt in first_prompts],
            [(prompt.category, prompt.id) for prompt in same_prompts],
        )
        self.assertEqual(len(first["prompts"]), 2)
        self.assertEqual(len(same["prompts"]), 2)

    def test_prompt_limit_must_be_positive(self):
        with self.assertRaisesRegex(ValueError, "limit must be positive"):
            resolve(RunRequest("flux2_klein_base", "cfg", "latent", "oneig", limit=0))

    def test_fingerprint_contains_model_and_subjects(self):
        config = Path(__file__).parents[2] / "configs" / "flux2_klein_base" / "cfg.yaml"
        with tempfile.TemporaryDirectory() as tmp:
            subjects = Path(tmp) / "subjects.yaml"
            subjects.write_text("object/0:\n  - cat\n")
            with patch("cfgbench.runs.get_benchmark", return_value=Bench()), patch(
                "cfgbench.runs.method_config_path", return_value=config
            ), patch(
                "cfgbench.runs.load_method_params",
                return_value={"num_inference_steps": 30},
            ), patch(
                "cfgbench.runs._subjects",
                side_effect=lambda path: {"content": Path(path).read_text()},
            ):
                data, first, _ = resolve(
                    RunRequest(
                        "flux2_klein_base",
                        "cfg",
                        "off",
                        "oneig",
                        subjects_path=str(subjects),
                    )
                )
                subjects.write_text("object/0:\n  - small cat\n")
                _, changed, _ = resolve(
                    RunRequest(
                        "flux2_klein_base",
                        "cfg",
                        "off",
                        "oneig",
                        subjects_path=str(subjects),
                    )
                )
        self.assertEqual(data["model_id"], MODEL_ID)
        self.assertNotEqual(first, changed)

    def test_resume_and_active_job_deduplication(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths, data, refs = self.make_run(Path(tmp))
            self.finish(paths, refs[0], data["fingerprint"])
            shard = Shard("flux2_klein_base", "cfg", "oneig", "gen", [refs[1].item_id], str(paths.root))
            shard_path = shard.save(paths.root / "active.json")
            with patch(
                "cfgbench.runs.active_jobs",
                return_value=[{"job_id": "10", "phase": "gen", "shard": str(shard_path)}],
            ):
                shards = _generation_shards(paths, data, refs, 25)
            pending = [item for shard in shards for item in shard.item_ids]
            self.assertEqual(pending, [refs[2].item_id])

    def test_generation_shard_can_mix_oneig_categories(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths, data, refs = self.make_run(Path(tmp))
            with patch("cfgbench.runs.active_jobs", return_value=[]):
                shards = _generation_shards(paths, data, refs, 5)
            self.assertEqual(len(shards), 1)
            self.assertIsNone(shards[0].category)
            self.assertEqual(shards[0].item_ids, [ref.item_id for ref in refs])

    def test_validation_requires_complete_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths, data, refs = self.make_run(Path(tmp))
            with self.assertRaisesRegex(RuntimeError, "complete generated set"):
                _validation_shards(paths, data, refs)

    def test_partial_validation_uses_only_generated_items(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths, data, refs = self.make_run(Path(tmp))
            self.finish(paths, refs[0], data["fingerprint"])
            self.finish(paths, refs[2], data["fingerprint"])
            with patch("cfgbench.runs.active_jobs", return_value=[]):
                shards = _validation_shards(paths, data, refs, allow_partial=True)
            self.assertEqual([shard.category for shard in shards], ["object", "reasoning"])
            self.assertEqual(
                [item for shard in shards for item in shard.item_ids],
                [refs[0].item_id, refs[2].item_id],
            )

    def test_oneig_validation_is_split_by_category(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths, data, refs = self.make_run(Path(tmp))
            for ref in refs:
                self.finish(paths, ref, data["fingerprint"])
            with patch("cfgbench.runs.active_jobs", return_value=[]):
                shards = _validation_shards(paths, data, refs)
            self.assertEqual([shard.category for shard in shards], ["object", "reasoning", "text"])

    def make_run(self, root):
        paths = CampaignPaths(root)
        data = {
            "fingerprint": "abc",
            "request": {
                "model": "flux2_klein_base",
                "method": "cfg",
                "benchmark": "oneig",
                "seed": 0,
                "attend": "off",
            },
        }
        write_json_atomic(paths.run_config, data)
        paths.ensure()
        refs = [
            ItemRef("flux2_klein_base", "cfg", "oneig", category, str(index), 0)
            for index, category in enumerate(("object", "text", "reasoning"))
        ]
        return paths, data, refs

    def finish(self, paths, ref, fingerprint):
        image = paths.image(ref)
        image.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(PNG)
        write_json_atomic(
            paths.sidecar(ref),
            build_sidecar(
                ref,
                text="prompt",
                seed=0,
                params={},
                gen_time_s=1,
                run_fingerprint=fingerprint,
            ),
        )


if __name__ == "__main__":
    unittest.main()
