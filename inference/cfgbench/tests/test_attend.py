import unittest

from pipelines.flux2_klein_base.attend import (
    THRESHOLDS,
    AttentionStore,
    ProbeProcessors,
    dominant_tokens,
    extract_subjects,
    gaussian_smooth,
    gaussian_weights,
    probe,
    prompt_tokens,
    step_size,
)


class Token:
    def __init__(self, text, start, pos):
        self.text = text
        self.idx = start
        self.pos_ = pos


class Chunk:
    def __init__(self, root):
        self.root = root


class Doc(list):
    def __init__(self, tokens, roots):
        super().__init__(tokens)
        self.noun_chunks = [Chunk(root) for root in roots]


class NLP:
    def __call__(self, text):
        cat = Token("cat", text.index("cat"), "NOUN")
        table = Token("table", text.index("table"), "NOUN")
        return Doc([cat, table], [cat, table])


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


class Transformer:
    def __init__(self):
        self.attn_processors = {
            f"transformer_blocks.{index}.attn.processor": object() for index in range(5)
        }

    def set_attn_processor(self, processors):
        self.attn_processors = dict(processors)


class AttendTests(unittest.TestCase):
    def test_subject_roots(self):
        subjects = extract_subjects("a cat on a table", nlp=NLP())
        self.assertEqual([subject.text for subject in subjects], ["cat", "table"])
        self.assertEqual((subjects[0].start, subjects[0].end), (2, 5))

    def test_exact_override(self):
        subjects = extract_subjects("red fox and red fox", ["red fox", "red fox"])
        self.assertEqual([(s.start, s.end) for s in subjects], [(0, 7), (12, 19)])

    def test_chat_template_offsets(self):
        prompt = "a cat on a table"
        subjects = extract_subjects(prompt, ["cat", "table"])
        tokens = prompt_tokens(Tokenizer(), prompt, subjects, max_length=64)
        self.assertEqual(len(tokens.groups[0]), 3)
        self.assertEqual(len(tokens.groups[1]), 5)
        self.assertTrue(all(position >= 5 for position in tokens.token_positions))

    def test_schedule(self):
        self.assertEqual(THRESHOLDS, {0: 0.05, 6: 0.5, 12: 0.8})
        self.assertEqual(step_size(0), 20)
        self.assertEqual(step_size(14), 10)

    def test_dominant_token_and_kernel(self):
        weights = gaussian_weights(0.5)
        self.assertAlmostEqual(sum(weights), 1)
        self.assertAlmostEqual(weights[0], weights[2])
        self.assertGreater(weights[1], weights[0])

    def test_smoothing_dominant_token_and_second_softmax(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch is not installed")

        attention = torch.zeros(1, 9, 3)
        attention[0, 4, 0] = 0.4
        attention[0, 4, 1] = 0.8
        attention[0, 0, 2] = 0.5
        smoothed = gaussian_smooth(attention, 3, 3)
        scores, dominant = dominant_tokens(attention, [[0, 1], [2]], 3, 3)
        self.assertEqual(smoothed.shape, attention.shape)
        self.assertEqual(dominant, [1, 2])
        self.assertEqual(scores.shape, (1, 2))

        store = AttentionStore()
        store.add(torch.tensor([[[0.2, 0.8]]]))
        store.add(torch.tensor([[[0.4, 0.6]]]))
        value = store.value()
        expected = torch.softmax(torch.tensor([[[30.0, 70.0]]]), dim=-1)
        self.assertTrue(torch.allclose(value, expected))

    def test_processor_restoration(self):
        transformer = Transformer()
        original = transformer.attn_processors.copy()
        probe = ProbeProcessors(transformer, [1], 16)
        self.assertNotEqual(transformer.attn_processors, original)
        probe.restore()
        self.assertEqual(transformer.attn_processors, original)

    def test_processor_restoration_after_error(self):
        transformer = Transformer()
        original = transformer.attn_processors.copy()

        def fail():
            raise RuntimeError("failed probe")

        with self.assertRaisesRegex(RuntimeError, "failed probe"):
            probe(transformer, [1], 16, fail)
        self.assertEqual(transformer.attn_processors, original)


if __name__ == "__main__":
    unittest.main()
