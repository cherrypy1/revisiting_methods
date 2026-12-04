import ast
import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).parents[2] / "tools"))
import flux_dpg100 as runner
from cfgbench.models.diffusers_adapter import load_config


class FluxDPG100Tests(unittest.TestCase):
    def test_variants_keep_flux_configs_and_supported_parameters(self):
        tree = ast.parse((runner.REPO_ROOT / "pipelines/flux2_klein_base/pipeline.py").read_text())
        call = next(node for node in ast.walk(tree)
                    if isinstance(node, ast.FunctionDef) and node.name == "__call__")
        accepted = {arg.arg for arg in call.args.args}
        self.assertEqual(len(runner.CONFIGS) * len(runner.VARIANTS), 27)
        for method, filename in runner.CONFIGS.items():
            _, config = load_config(str(runner.REPO_ROOT / "configs/flux2_klein_base" /
                                        f"{filename}.yaml"))
            current = runner.settings_for(method, "current")
            for key, value in config.items():
                self.assertEqual(current[key], value)
            self.assertFalse(set(current) - accepted)
            for variant, factor in (("minus30", 0.7), ("plus30", 1.3)):
                setting = runner.settings_for(method, variant)
                self.assertEqual(setting["guidance_scale"],
                                 round(current["guidance_scale"] * factor, 4))
                self.assertEqual([key for key in current if current[key] != setting[key]],
                                 ["guidance_scale"])
        self.assertEqual(runner.settings_for("cfgpp", "minus30")["guidance_scale"], 0.84)

    def make_experiment(self, root):
        manifest = root / "prompts.json"
        manifest.write_text(json.dumps({"benchmark": "dpg", "selection_seed": 0,
                                        "prompts": [{"id": str(i), "text": f"prompt {i}"}
                                                    for i in range(100)]}))
        plan_path = root / "plan.json"
        plan_path.write_text(json.dumps(runner.build_plan(manifest, root / "model")))
        return manifest, plan_path

    def test_frozen_plan_rejects_changed_prompts_or_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, plan_path = self.make_experiment(root)
            self.assertEqual(len(runner.read_plan(manifest, plan_path)["runs"]), 27)
            plan = json.loads(plan_path.read_text())
            plan["runs"][0]["settings"]["guidance_scale"] += 1
            plan_path.write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError, "frozen experiment"):
                runner.read_plan(manifest, plan_path)
            manifest, plan_path = self.make_experiment(root)
            data = json.loads(manifest.read_text())
            data["prompts"][0]["text"] = "a different prompt"
            manifest.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "frozen experiment"):
                runner.read_plan(manifest, plan_path)

    def test_generation_barrier_resume_and_invalid_scores(self):
        calls = {"generated": 0, "evaluated": [], "closed": 0, "fail": True,
                 "bad_size": False, "loaded": [], "score": 0.5}

        class Handle:
            def generate(self, prompt, *, seed, n):
                self_test.assertEqual((seed, n), (0, 1))
                if calls["fail"] and calls["generated"] == 3:
                    raise RuntimeError("synthetic generation failure")
                calls["generated"] += 1
                size = (7, 7) if calls["bad_size"] else (8, 8)
                return [Image.new("RGB", size, (calls["generated"] % 255, 0, 0))]

            def close(self):
                calls["closed"] += 1

        class Model:
            def load(self, config):
                calls["loaded"].append(config)
                return Handle()

        def evaluate(adapter, items, workdir):
            self_test.assertGreater(calls["closed"], 0)
            images = list((output / "cfgpp/minus30/images").glob("*.png"))
            self_test.assertEqual(len(images), 100)
            self_test.assertTrue(all(runner._valid_image(path, (8, 8)) for path in images))
            calls["evaluated"].append(len(items))
            return {item.item_id: {"dpg": calls["score"]} for item in items}

        self_test = self
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, plan_path = self.make_experiment(root)
            output = root / "output"
            summary = output / "cfgpp/minus30/summary.json"
            with patch("flux_dpg100.preflight"), patch(
                "cfgbench.models.registry.get_model", return_value=Model()
            ), patch("cfgbench.benchmarks.dpg.DPGAdapter.evaluate", evaluate), patch(
                "flux_dpg100.IMAGE_SIZE", (8, 8)
            ), patch("flux_dpg100.PREVIEW_SIZE", (4, 4)), contextlib.redirect_stdout(io.StringIO()):
                args = ("cfgpp", "minus30", manifest, plan_path, output)
                with self.assertRaisesRegex(RuntimeError, "synthetic generation failure"):
                    runner.run(*args)
                self.assertEqual(calls["evaluated"], [])
                self.assertEqual(calls["closed"], 1)
                self.assertFalse(summary.exists())
                calls["fail"] = False
                calls["bad_size"] = True
                with self.assertRaisesRegex(ValueError, "unexpected FLUX image size"):
                    runner.run(*args)
                self.assertEqual(calls["evaluated"], [])
                calls["bad_size"] = False
                runner.run(*args)
                self.assertEqual(calls["generated"], 101)
                self.assertEqual(calls["evaluated"], [100])
                config = calls["loaded"][-1]
                self.assertEqual(config["pipeline"], runner.PIPELINE)
                self.assertEqual(config["pretrained"], str(root / "model"))
                self.assertEqual(config["generation_params"],
                                 runner.settings_for("cfgpp", "minus30"))
                runner.run(*args)
                self.assertEqual(calls["generated"], 101)
                self.assertEqual(calls["evaluated"], [100])
                (output / "cfgpp/minus30/images/0.png").write_bytes(b"corrupt")
                calls["score"] = True
                with self.assertRaisesRegex(RuntimeError, "DPG validation incomplete"):
                    runner.run(*args)
                self.assertFalse(summary.exists())
                self.assertFalse((output / "cfgpp/minus30/scores/0.json").exists())
                self.assertEqual(calls["generated"], 102)
                self.assertEqual(calls["evaluated"], [100, 1])
                calls["score"] = 0.8
                runner.run(*args)
                self.assertEqual(calls["generated"], 102)
                self.assertEqual(calls["evaluated"], [100, 1, 1])
                self.assertEqual(json.loads(summary.read_text())["n"], 100)

    def test_submit_27_independent_jobs_and_resume_partial_submission(self):
        commands = []
        fail = [True]

        def sbatch(command, **kwargs):
            if fail[0] and len(commands) == 5:
                raise subprocess.CalledProcessError(1, command)
            commands.append(command)
            return subprocess.CompletedProcess(command, 0, str(123000 + len(commands)) + ";cluster\n", "")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, plan_path = self.make_experiment(root)
            output = root / "output"
            with patch("flux_dpg100.preflight"), patch(
                "flux_dpg100.subprocess.run", side_effect=sbatch
            ), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(subprocess.CalledProcessError):
                    runner.submit(manifest, plan_path, output)
                self.assertEqual(len(json.loads((output / "jobs.json").read_text())["jobs"]), 5)
                fail[0] = False
                runner.submit(manifest, plan_path, output)
                runner.submit(manifest, plan_path, output)
            self.assertEqual(len(commands), 27)
            self.assertEqual(len({tuple(command[-2:]) for command in commands}), 27)
            for command in commands:
                self.assertFalse(any("dependency" in part for part in command))
                self.assertIn(f"--chdir={runner.REPO_ROOT}", command)
                self.assertTrue(any(f"FLUX_DPG_CODE={runner.REPO_ROOT}" in part for part in command))
                self.assertTrue(command[-3].endswith("flux_dpg100.sbatch"))
            index = json.loads((output / "jobs.json").read_text())
            self.assertEqual(len({row["job_id"] for row in index["jobs"]}), 27)

    def test_retry_subset_submits_only_12_affected_variants(self):
        commands = []

        def sbatch(command, **kwargs):
            commands.append(command)
            return subprocess.CompletedProcess(command, 0, str(123000 + len(commands)), "")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, plan_path = self.make_experiment(root)
            methods = ["pag", "sag", "seg", "oseg"]
            with patch("flux_dpg100.preflight"), patch(
                "flux_dpg100.subprocess.run", side_effect=sbatch
            ), contextlib.redirect_stdout(io.StringIO()):
                runner.submit(manifest, plan_path, root / "output", methods=methods)
                runner.submit(manifest, plan_path, root / "output", methods=methods)
            self.assertEqual(len(commands), 12)
            self.assertEqual({command[-2] for command in commands}, set(methods))


if __name__ == "__main__":
    unittest.main()
