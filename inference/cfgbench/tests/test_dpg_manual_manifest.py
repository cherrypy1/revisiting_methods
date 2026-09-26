import json
import unittest
from pathlib import Path

from cfgbench.runs import _custom_prompts
from pipelines.flux2_klein_base.conform import manual_semantic_groups


class DPGManualManifestTests(unittest.TestCase):
    path = Path(__file__).parents[2] / "experiments" / "conform_dpg_manual40" / "prompts.json"

    def test_selection_covers_all_forty_ranges(self):
        data = json.loads(self.path.read_text())
        prompts = data["prompts"]
        self.assertEqual(len(prompts), 40)
        self.assertEqual(len({prompt["id"] for prompt in prompts}), 40)
        for index, prompt in enumerate(prompts):
            source_index = prompt["meta"]["source_index"]
            self.assertGreaterEqual(source_index, index * 1065 // 40)
            self.assertLess(source_index, (index + 1) * 1065 // 40)

    def test_all_manual_groups_resolve_in_order(self):
        for prompt in _custom_prompts(self.path):
            groups = manual_semantic_groups(
                prompt.text, prompt.meta["token_groups"]
            )
            self.assertEqual(len(groups), len(prompt.meta["token_groups"]))


if __name__ == "__main__":
    unittest.main()
