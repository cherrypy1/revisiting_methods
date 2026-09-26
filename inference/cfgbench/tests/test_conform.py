import math
import unittest

from pipelines.flux2_klein_base.attend import attend_step, prompt_tokens
from pipelines.flux2_klein_base.conform import (
    adaptive_gradient,
    contrastive_loss,
    curriculum_weights,
    extract_semantic_groups,
    info_nce,
    hybrid_step,
    joint_gradient,
    map_semantic_tokens,
    need_weights,
    project_conflict,
    save_previous,
)


class Token:
    def __init__(self, text, start, pos, dep=""):
        self.text = text
        self.idx = start
        self.pos_ = pos
        self.dep_ = dep
        self.children = []


class Chunk(list):
    def __init__(self, values, root):
        super().__init__(values)
        self.root = root


class Doc(list):
    def __init__(self, values, chunks):
        super().__init__(values)
        self.noun_chunks = chunks


class NLP:
    def __call__(self, text):
        red = Token("red", text.index("red"), "ADJ", "amod")
        fox = Token("fox", text.index("fox"), "NOUN")
        blue = Token("blue", text.index("blue"), "ADJ", "amod")
        car = Token("car", text.index("car"), "NOUN")
        return Doc(
            [red, fox, blue, car],
            [Chunk([red, fox], fox), Chunk([blue, car], car)],
        )


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return "USER:" + messages[0]["content"] + "\nASSISTANT:"

    def __call__(self, text, **kwargs):
        size = kwargs["max_length"]
        ids = list(range(1, len(text) + 1))[:size]
        offsets = [(i, i + 1) for i in range(len(ids))]
        mask = [1] * len(ids)
        while len(ids) < size:
            ids.append(0)
            offsets.append((0, 0))
            mask.append(0)
        return {"input_ids": ids, "offset_mapping": offsets, "attention_mask": mask}

    def convert_ids_to_tokens(self, ids):
        return [str(value) for value in ids]


class ConformTests(unittest.TestCase):
    def test_semantic_groups_are_separate_from_subject_subtokens(self):
        prompt = "a red fox and a blue car"
        groups = extract_semantic_groups(prompt, nlp=NLP())
        self.assertEqual([group.root.text for group in groups], ["fox", "car"])
        self.assertEqual(
            [[member.text for member in group.members] for group in groups],
            [["red", "fox"], ["blue", "car"]],
        )

        subjects = [group.root for group in groups]
        tokens = prompt_tokens(Tokenizer(), prompt, subjects, max_length=64)
        semantic = map_semantic_tokens(tokens, groups)
        self.assertEqual(len(tokens.groups), 2)
        self.assertEqual([len(group) for group in semantic.groups], [2, 2])
        self.assertEqual(tokens.groups[0], semantic.groups[0][1])

    def test_info_nce_matches_manual_value(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed")

        embeddings = torch.tensor(
            [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]
        )
        labels = torch.tensor([0, 0, 1, 1])
        loss, negatives, pairs = info_nce(embeddings, labels, temperature=0.5)
        expected = math.log(math.exp(2) + 2) - 2
        self.assertAlmostEqual(float(loss), expected, places=6)
        self.assertEqual((negatives, pairs), (2, 4))

    def test_info_nce_singleton_fallback(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed")

        embeddings = torch.tensor([[1.0, 0.0]], requires_grad=True)
        loss, negatives, pairs = info_nce(embeddings, torch.tensor([0]))
        self.assertEqual(float(loss), 0)
        self.assertEqual((negatives, pairs), (0, 0))
        self.assertTrue(loss.requires_grad)

    def test_info_nce_one_label_has_no_negatives(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed")

        embeddings = torch.tensor(
            [[1.0, 0.0], [0.8, 0.2]], requires_grad=True
        )
        loss, negatives, pairs = info_nce(embeddings, torch.tensor([0, 0]))
        self.assertEqual(float(loss), 0)
        self.assertEqual((negatives, pairs), (0, 0))
        loss.backward()
        self.assertIsNotNone(embeddings.grad)

    def test_previous_maps_are_detached(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed")

        value = torch.tensor([[1.0, 2.0]], requires_grad=True) * 2
        previous = save_previous(value, torch.tensor([0]))
        self.assertIsNone(previous.embeddings.grad_fn)
        self.assertFalse(previous.embeddings.requires_grad)

    def test_previous_maps_create_cross_step_positive_pairs(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed")

        current = torch.tensor(
            [[1.0, 0.0], [0.0, 1.0]], requires_grad=True
        )
        labels = torch.tensor([0, 1])
        previous = save_previous(current * 0.9, labels)
        loss, negatives, pairs = contrastive_loss(current, labels, previous)
        self.assertGreater(float(loss), 0)
        self.assertEqual((negatives, pairs), (2, 4))
        loss.backward()
        self.assertIsNotNone(current.grad)

    def test_pcgrad_removes_negative_dot_product(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed")

        protected = torch.tensor([1.0, 0.0])
        other = torch.tensor([-1.0, 1.0])
        projected = project_conflict(protected, other)
        self.assertGreaterEqual(float((protected * projected).sum()), -1e-7)

    def test_need_weights_and_gate(self):
        first = need_weights(0.8, math.log(3) * 0.2, 2)
        self.assertAlmostEqual(first[0], 0.8)
        self.assertAlmostEqual(first[1], 0.2)
        second = need_weights(0.01, math.log(3) * 0.4, 2)
        self.assertEqual(second[0], 0)
        self.assertEqual(second[1], 1)

    def test_curriculum_and_joint_lambda(self):
        self.assertEqual(curriculum_weights(0), (1, 0))
        self.assertEqual(curriculum_weights(5), (0.5, 0.5))
        self.assertEqual(curriculum_weights(10), (0.25, 0.75))
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed")
        attend = torch.tensor([3.0, 4.0])
        conform = torch.tensor([8.0, 1.0])
        self.assertTrue(torch.equal(joint_gradient(attend, conform, 0), attend))

    def test_adaptive_gradient_keeps_attend_norm(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed")
        attend = torch.tensor([3.0, 4.0])
        conform = torch.tensor([-2.0, 1.0])
        value, _ = adaptive_gradient(
            attend,
            conform,
            "adaptive_pcgrad",
            0.5,
            0.5,
            2,
            5,
        )
        self.assertAlmostEqual(float(value.norm()), float(attend.norm()), places=6)

    def test_joint_zero_matches_attend_step(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed")

        prompt = "a red fox and a blue car"
        groups = extract_semantic_groups(prompt, nlp=NLP())
        tokens = prompt_tokens(
            Tokenizer(), prompt, [group.root for group in groups], max_length=64
        )
        semantic = map_semantic_tokens(tokens, groups)
        latent = torch.randn(1, 256, 2)

        def probe(value):
            signal = value.mean(dim=2, keepdim=True)
            weights = torch.linspace(
                0.1,
                1,
                len(tokens.token_positions),
                device=value.device,
                dtype=value.dtype,
            ).view(1, 1, -1)
            return torch.softmax(signal * weights, dim=-1)

        attend_value, _ = attend_step(
            latent, 1, tokens, 16, 16, probe, max_refinement=0
        )
        hybrid_value, metadata, previous = hybrid_step(
            latent,
            1,
            tokens,
            semantic,
            16,
            16,
            probe,
            "joint",
            conform_weight=0,
            max_refinement=0,
        )
        self.assertTrue(torch.allclose(attend_value, hybrid_value))
        self.assertEqual(metadata["refinement_iterations"], 0)
        self.assertIsNone(previous.embeddings.grad_fn)


if __name__ == "__main__":
    unittest.main()
