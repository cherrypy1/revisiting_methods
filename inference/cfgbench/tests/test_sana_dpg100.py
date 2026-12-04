import json
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).parents[2] / "tools"))
from sana_dpg100 import (BASELINE, VARIANTS, _read_manifest, _valid_score,
                         run, select_prompts, settings_for)
from sana_dpg100_followup import RUNS


class SanaDPG100Tests(unittest.TestCase):
    def test_followup_settings(self):
        self.assertEqual(len(RUNS), 5)
        self.assertEqual(RUNS[("cfgpp", "w_plus20")],
                         {"guidance_scale": 4.5, "params": {"cfgpp_w": 1.092}})
        for variant, scale in (("minus30", 3.15), ("current", 4.5),
                               ("plus30", 5.85)):
            self.assertEqual(RUNS[("cfg0s", variant)],
                             {"guidance_scale": scale,
                              "params": {"use_zero_init": True, "zero_steps": 1}})
        self.assertEqual(RUNS[("tcfg", "plus20")],
                         {"guidance_scale": 9.36, "params": {"tcfg_rank": 1}})

    def test_all_27_variants_change_only_effective_guidance(self):
        self.assertEqual(len(BASELINE) * len(VARIANTS), 27)
        for method, (scale, params) in BASELINE.items():
            current = settings_for(method, "current")
            self.assertEqual(current, {"guidance_scale": scale, "params": params})
            for variant, factor in (("minus30", 0.7), ("plus30", 1.3)):
                setting = settings_for(method, variant)
                if method == "cfgpp":
                    self.assertEqual(setting["guidance_scale"], scale)
                    self.assertEqual(setting["params"]["cfgpp_w"],
                                     round(params["cfgpp_w"] * factor, 2))
                else:
                    self.assertEqual(setting["guidance_scale"], round(scale * factor, 2))
                    self.assertEqual(setting["params"], params)

    def test_selection_is_reproducible_and_manifest_rejects_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for index in range(1065):
                (directory / f"{index}.txt").write_text(f"prompt {index}\n")
            first = select_prompts(directory, "revision", "0" * 64)
            second = select_prompts(directory, "revision", "0" * 64)
            self.assertEqual(first, second)
            self.assertEqual(len({row["id"] for row in first["prompts"]}), 100)
            manifest = directory / "prompts.json"
            manifest.write_text(json.dumps(first))
            self.assertEqual(_read_manifest(manifest), first)
            first["prompts"][1] = dict(first["prompts"][0])
            manifest.write_text(json.dumps(first))
            with self.assertRaisesRegex(ValueError, "invalid DPG prompt manifest"):
                _read_manifest(manifest)

    def test_score_requires_matching_id_and_finite_number(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.json"
            for value in (True, "0.5", float("nan"), -0.1, 1.1):
                path.write_text(json.dumps({"id": "test", "dpg": value}))
                self.assertFalse(_valid_score(path))
            path.write_text(json.dumps({"id": "other", "dpg": 0.5}))
            self.assertFalse(_valid_score(path))
            path.write_text(json.dumps({"id": "test", "dpg": 0.5}))
            self.assertTrue(_valid_score(path))

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "Pillow is unavailable")
    def test_runner_rechecks_regenerated_image_and_skips_eval_after_failure(self):
        from PIL import Image

        class Handle:
            def __init__(self, fail=False):
                self.pipe = type("Pipe", (), {"transformer": type("Transformer", (), {})()})()
                self.fail = fail

            def generate(self, *args, **kwargs):
                if self.fail:
                    raise RuntimeError("synthetic generation failure")
                calls["generated"] += 1
                return [Image.new("RGB", (8, 8), (calls["generated"] % 255, 0, 0))]

            def close(self):
                pass

        class Model:
            def load(self, config):
                return Handle(calls["fail"])

        def evaluate(self, items, workdir):
            calls["evaluated"].append(len(items))
            return {item.item_id: {"dpg": 0.5} for item in items}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "model"
            model.mkdir()
            (model / "model_index.json").write_text("{}")
            manifest = root / "prompts.json"
            manifest.write_text(json.dumps({"benchmark": "dpg", "selection_seed": 0,
                                            "prompts": [{"id": str(i), "text": f"prompt {i}"}
                                                        for i in range(100)]}))
            calls = {"generated": 0, "evaluated": [], "fail": True}
            with patch("sana_dpg100._check_source"), patch(
                "cfgbench.benchmarks.dpg_runner.find_model"
            ), patch("cfgbench.config.method_config_path", return_value=root), patch(
                "cfgbench.models.registry.get_model", return_value=Model()
            ), patch("cfgbench.benchmarks.dpg.DPGAdapter.evaluate", evaluate), patch(
                "sana_dpg100.IMAGE_SIZE", (8, 8)
            ), patch("sana_dpg100.PREVIEW_SIZE", (4, 4)):
                with self.assertRaisesRegex(RuntimeError, "synthetic generation failure"):
                    run("cfg", "current", manifest, model, root / "output")
                self.assertEqual(calls["evaluated"], [])
                calls["fail"] = False
                run("cfg", "current", manifest, model, root / "output")
                self.assertEqual(calls["generated"], 100)
                self.assertEqual(calls["evaluated"], [100])
                run("cfg", "current", manifest, model, root / "output")
                self.assertEqual(calls["generated"], 100)
                self.assertEqual(calls["evaluated"], [100])
                image = root / "output" / "cfg" / "current" / "images" / "0.png"
                image.write_bytes(b"corrupt")
                run("cfg", "current", manifest, model, root / "output")
                self.assertEqual(calls["generated"], 101)
                self.assertEqual(calls["evaluated"], [100, 1])
                run("cfg0s", "current", manifest, model, root / "followup",
                    settings_override=RUNS[("cfg0s", "current")])
                followup_config = json.loads((root / "followup" / "cfg0s" /
                                              "current" / "run.json").read_text())
                self.assertEqual(followup_config["settings"], RUNS[("cfg0s", "current")])


if __name__ == "__main__":
    unittest.main()
