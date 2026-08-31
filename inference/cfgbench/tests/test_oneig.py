import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cfgbench.benchmarks.base import GenItem, PromptSpec
from cfgbench.benchmarks.oneig import OneIGAdapter


class OneIGTests(unittest.TestCase):
    def test_evaluate_passes_absolute_image_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old_cwd = Path.cwd()
            os.chdir(root)
            try:
                image = root / "sample.png"
                image.touch()
                item = GenItem(
                    "flux2_klein_base/cfg/oneig/text/0/s0",
                    PromptSpec("0", "text", "text"),
                    image,
                    root / "sample.json",
                    0,
                )
                commands = []

                def fake_webp(src, dst):
                    Path(dst).parent.mkdir(parents=True, exist_ok=True)
                    Path(dst).touch()

                def fake_run(command, **kwargs):
                    commands.append(command)

                with (
                    patch("cfgbench.benchmarks.oneig.ONEIG_ROOT", root),
                    patch("cfgbench.benchmarks.oneig.to_webp", side_effect=fake_webp),
                    patch("cfgbench.benchmarks.oneig.run", side_effect=fake_run),
                ):
                    OneIGAdapter().evaluate([item], Path("relative/eval"))
            finally:
                os.chdir(old_cwd)

        image_dir = Path(commands[0][commands[0].index("--image_dirname") + 1])
        self.assertTrue(image_dir.is_absolute())


if __name__ == "__main__":
    unittest.main()
