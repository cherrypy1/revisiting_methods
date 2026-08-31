import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cfgbench.benchmarks.base import GenItem, PromptSpec
from cfgbench.benchmarks.geneval import GenEvalAdapter


class GenEvalTests(unittest.TestCase):
    def test_evaluate_uses_mmdetection_v2_config_and_absolute_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / "sample.png"
            image.touch()
            prompt = PromptSpec("00000", "prompt", "single_object", {"tag": "single_object"})
            item = GenItem(
                "flux2_klein_base/cfg/geneval/single_object/00000/s0",
                prompt,
                image,
                root / "sample.json",
                0,
            )
            command = []

            def fake_link(src, dst):
                Path(dst).parent.mkdir(parents=True, exist_ok=True)
                Path(dst).touch()

            def fake_run(args, **kwargs):
                command.extend(args)
                outfile = Path(args[args.index("--outfile") + 1])
                filename = Path(args[2]) / "00000" / "samples" / "00000.png"
                outfile.write_text(
                    json.dumps(
                        {"filename": str(filename), "correct": True, "tag": "single_object"}
                    )
                )

            with (
                patch("cfgbench.benchmarks.geneval.GENEVAL_ROOT", root),
                patch("cfgbench.benchmarks.geneval.link_or_copy", side_effect=fake_link),
                patch("cfgbench.benchmarks.geneval.run", side_effect=fake_run),
            ):
                metrics = GenEvalAdapter().evaluate([item], root / "relative/eval")

        bridge = Path(command[2])
        outfile = Path(command[command.index("--outfile") + 1])
        config = Path(command[command.index("--model-config") + 1])
        self.assertTrue(bridge.is_absolute())
        self.assertTrue(outfile.is_absolute())
        self.assertIn("mmdetection-v2", config.parts)
        self.assertEqual(config.name, "mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.py")
        self.assertEqual(metrics[item.item_id]["correct"], 1)


if __name__ == "__main__":
    unittest.main()
