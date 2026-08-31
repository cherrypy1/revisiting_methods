import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cfgbench.benchmarks.base import GenItem, PromptSpec
from cfgbench.benchmarks.dpg import DPGAdapter
from cfgbench.benchmarks.dpg_runner import find_model


class DPGTests(unittest.TestCase):
    def test_evaluate_passes_absolute_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old_cwd = Path.cwd()
            os.chdir(root)
            try:
                image = root / "sample.png"
                image.touch()
                item = GenItem(
                    "flux2_klein_base/cfg/dpg/dpg/0/s0",
                    PromptSpec("0", "prompt", "dpg"),
                    image,
                    root / "sample.json",
                    0,
                )
                command = []

                def fake_run(args, **kwargs):
                    command.extend(args)
                    result = Path(args[args.index("--res-path") + 1])
                    result.write_text(f"{image}, 1.0, 1.0\n")

                with (
                    patch("cfgbench.benchmarks.dpg.link_or_copy"),
                    patch("cfgbench.benchmarks.dpg.run", side_effect=fake_run),
                ):
                    DPGAdapter().evaluate([item], Path("relative/eval"))
            finally:
                os.chdir(old_cwd)

        image_root = Path(command[command.index("--image-root-path") + 1])
        result = Path(command[command.index("--res-path") + 1])
        self.assertTrue(image_root.is_absolute())
        self.assertTrue(result.is_absolute())
        self.assertIn("dpg_runner.py", [Path(str(value)).name for value in command])

    def test_local_model_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "mplug"
            model.mkdir()
            with patch.dict(os.environ, {"DPG_MPLUG_MODEL": str(model)}):
                self.assertEqual(find_model(), model.resolve())

    def test_legacy_local_model_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "mplug"
            model.mkdir()
            with patch.dict(os.environ, {"MPLUG_VQA_MODEL": str(model)}, clear=True):
                self.assertEqual(find_model(), model.resolve())


if __name__ == "__main__":
    unittest.main()
