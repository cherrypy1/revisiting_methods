import ast
import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).parents[2] / "tools"))
import flux_dpg100_individual as runner
from cfgbench.models.diffusers_adapter import load_config


class FluxIndividualDPG100Tests(unittest.TestCase):
    def test_loader_uses_original_source_classes_for_all_nine_methods(self):
        from cfgbench.models import diffusers_adapter as adapter

        for method in runner.CONFIGS:
            base = object()
            target = object()

            def from_pipe(pipe):
                self.assertIs(pipe, base)
                return target

            cls = SimpleNamespace(from_pipe=from_pipe)
            with patch.dict(sys.modules, {"torch": SimpleNamespace()}), patch.object(
                adapter, "_load_flux2_base", return_value=base
            ) as load_base, patch.object(adapter, "_load_source_class", return_value=cls) as load_source:
                actual = adapter.load_pipeline(runner.pipeline_for(method), "cpu", "/frozen/model")
            self.assertIs(actual, base if method == "cfg" else target)
            load_base.assert_called_once_with("cpu", "/frozen/model")
            if method == "cfg":
                load_source.assert_not_called()
            else:
                load_source.assert_called_once_with(
                    f"_cfgbench_flux2_{method}", adapter.FLUX2_METHOD_DIR / f"{method}.py",
                    runner.class_for(method),
                )

    def test_shared_pipeline_and_unsupported_parameters_are_rejected(self):
        with patch("cfgbench.models.diffusers_adapter.load_config", return_value=(
            "pipelines.flux2_klein_base.pipeline", {"guidance_scale": 7}
        )):
            with self.assertRaisesRegex(ValueError, "separate cfg pipeline"):
                runner.pipeline_for("cfg")
        with patch("cfgbench.models.diffusers_adapter.load_config", return_value=(
            "pipelines.flux2_klein_base.cfg", {"guidance_scale": 7, "method": "cfg"}
        )):
            with self.assertRaisesRegex(ValueError, "unsupported cfg parameters"):
                runner.settings_for("cfg", "current")

    def test_variants_keep_flux_configs_and_supported_parameters(self):
        self.assertEqual(len(runner.CONFIGS) * len(runner.VARIANTS), 27)
        for method, filename in runner.CONFIGS.items():
            tree = ast.parse((runner.REPO_ROOT / "pipelines/flux2_klein_base" / f"{method}.py").read_text())
            cls = next(node for node in tree.body
                       if isinstance(node, ast.ClassDef) and node.name == runner.class_for(method))
            call = next(node for node in cls.body
                        if isinstance(node, ast.FunctionDef) and node.name == "__call__")
            accepted = {arg.arg for arg in call.args.args}
            pipeline, config = load_config(str(runner.REPO_ROOT / "configs/flux2_klein_base" /
                                        f"{filename}.yaml"))
            self.assertEqual(runner.pipeline_for(method), pipeline)
            self.assertEqual(pipeline, f"pipelines.flux2_klein_base.{method}")
            current = runner.settings_for(method, "current")
            self.assertFalse({"method", "attend", "negative_prompt"} & set(current))
            for key, value in config.items():
                self.assertEqual(current[key], value)
            self.assertFalse(set(current) - accepted)
            for variant, factor in (("minus25", 0.75), ("plus25", 1.25)):
                setting = runner.settings_for(method, variant)
                self.assertEqual(setting["guidance_scale"],
                                 round(current["guidance_scale"] * factor, 4))
                self.assertEqual([key for key in current if current[key] != setting[key]],
                                 ["guidance_scale"])
        self.assertEqual(runner.settings_for("cfgpp", "minus25")["guidance_scale"], 0.9)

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
            plan = json.loads(plan_path.read_text())
            self.assertFalse(any("/guidance/" in name or name.endswith("/pipeline.py")
                                 for name in plan["source_sha256"]))
            self.assertTrue(all(f"pipelines/flux2_klein_base/{method}.py" in plan["source_sha256"]
                                for method in runner.CONFIGS))
            plan["runs"][0]["pipeline"] = "pipelines.flux2_klein_base.pipeline"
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
            pipe = type("Flux2KleinCFGPPPipeline", (), {})()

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
            images = list((output / "cfgpp/minus25/images").glob("*.png"))
            self_test.assertEqual(len(images), 100)
            self_test.assertTrue(all(runner._valid_image(path, (8, 8)) for path in images))
            calls["evaluated"].append(len(items))
            return {item.item_id: {"dpg": calls["score"]} for item in items}

        self_test = self
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, plan_path = self.make_experiment(root)
            output = root / "output"
            summary = output / "cfgpp/minus25/summary.json"
            with patch("flux_dpg100_individual.preflight"), patch(
                "cfgbench.models.registry.get_model", return_value=Model()
            ), patch("cfgbench.benchmarks.dpg.DPGAdapter.evaluate", evaluate), patch(
                "flux_dpg100_individual.IMAGE_SIZE", (8, 8)
            ), patch("flux_dpg100_individual.PREVIEW_SIZE", (4, 4)), contextlib.redirect_stdout(io.StringIO()):
                args = ("cfgpp", "minus25", manifest, plan_path, output)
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
                self.assertEqual(config["pipeline"], runner.pipeline_for("cfgpp"))
                self.assertEqual(config["pretrained"], str(root / "model"))
                self.assertEqual(config["generation_params"],
                                 runner.settings_for("cfgpp", "minus25"))
                runner.run(*args)
                self.assertEqual(calls["generated"], 101)
                self.assertEqual(calls["evaluated"], [100])
                (output / "cfgpp/minus25/images/0.png").write_bytes(b"corrupt")
                calls["score"] = True
                with self.assertRaisesRegex(RuntimeError, "DPG validation incomplete"):
                    runner.run(*args)
                self.assertFalse(summary.exists())
                self.assertFalse((output / "cfgpp/minus25/scores/0.json").exists())
                self.assertEqual(calls["generated"], 102)
                self.assertEqual(calls["evaluated"], [100, 1])
                calls["score"] = 0.8
                runner.run(*args)
                self.assertEqual(calls["generated"], 102)
                self.assertEqual(calls["evaluated"], [100, 1, 1])
                self.assertEqual(json.loads(summary.read_text())["n"], 100)

    def test_wrong_loaded_class_stops_before_generation_and_validation(self):
        from unittest.mock import Mock

        handle = Mock()
        handle.pipe = type("Flux2KleinComposablePipeline", (), {})()
        model = Mock()
        model.load.return_value = handle
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, plan_path = self.make_experiment(root)
            with patch("flux_dpg100_individual.preflight"), patch(
                "cfgbench.models.registry.get_model", return_value=model
            ), patch("cfgbench.benchmarks.dpg.DPGAdapter.evaluate") as evaluate:
                with self.assertRaisesRegex(RuntimeError, "wrong FLUX pipeline loaded"):
                    runner.run("cfg", "current", manifest, plan_path, root / "output")
            handle.generate.assert_not_called()
            handle.close.assert_called_once()
            evaluate.assert_not_called()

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
            with patch("flux_dpg100_individual.preflight"), patch(
                "flux_dpg100_individual.subprocess.run", side_effect=sbatch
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
                self.assertTrue(command[-3].endswith("flux_dpg100_individual.sbatch"))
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
            with patch("flux_dpg100_individual.preflight"), patch(
                "flux_dpg100_individual.subprocess.run", side_effect=sbatch
            ), contextlib.redirect_stdout(io.StringIO()):
                runner.submit(manifest, plan_path, root / "output", methods=methods)
                runner.submit(manifest, plan_path, root / "output", methods=methods)
            self.assertEqual(len(commands), 12)
            self.assertEqual({command[-2] for command in commands}, set(methods))


if __name__ == "__main__":
    unittest.main()
