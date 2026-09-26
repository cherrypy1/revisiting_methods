import unittest
from pathlib import Path

from cfgbench.runs import _custom_prompts
from pipelines.flux2_klein_base.conform import manual_semantic_groups


class ManualManifestTests(unittest.TestCase):
    path = Path(__file__).parents[2] / "experiments" / "conform_manual50" / "prompts.json"

    def test_manifest_has_fifty_unique_prompts(self):
        prompts = _custom_prompts(self.path)
        self.assertEqual(len(prompts), 50)
        self.assertEqual([p.id for p in prompts], [f"p{i:03d}" for i in range(1, 51)])

    def test_all_manual_groups_resolve_in_order(self):
        for prompt in _custom_prompts(self.path):
            groups = manual_semantic_groups(
                prompt.text, prompt.meta["token_groups"]
            )
            self.assertEqual(len(groups), len(prompt.meta["token_groups"]))
            for group in groups:
                self.assertTrue(group.members)
                self.assertEqual(group.root, group.members[-1])

    def test_repeated_phrase_uses_next_occurrence(self):
        groups = manual_semantic_groups(
            "red apple beside red apple",
            [["red", "apple"], ["red", "apple"]],
        )
        self.assertEqual([group.root.start for group in groups], [4, 21])

    def test_missing_phrase_is_rejected(self):
        with self.assertRaises(ValueError):
            manual_semantic_groups("a blue cup", [["red", "cup"]])


if __name__ == "__main__":
    unittest.main()
