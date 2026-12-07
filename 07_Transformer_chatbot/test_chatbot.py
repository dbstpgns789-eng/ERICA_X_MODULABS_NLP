import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from data import Pair, normalize, split_pairs, tokenize, train_tokenizer
from transformer import Transformer, padding_mask, causal_padding_mask


class FakeTokenizer:
    def encode(self, text, out_type=int):
        return [4] * len(text)


class ChatbotTests(unittest.TestCase):
    def test_normalization_preserves_tone(self):
        self.assertEqual(normalize(' 안녕\x00\t ㅠㅠ !  ', 'ko'), '안녕 ㅠㅠ !')

    def test_conversation_and_question_are_disjoint(self):
        pairs = [Pair(f'q{i}', f'a{i}', str(i)) for i in range(30)]
        pairs += [Pair('q1', 'new answer', '2'), Pair('extra', 'answer', '1')]
        splits = split_pairs(pairs)
        self.assertEqual(sum(map(len, splits.values())), len(pairs))
        self.assertTrue(all(splits.values()))
        for key in ('question', 'group'):
            seen = set()
            for rows in splits.values():
                values = {getattr(row, key) for row in rows}
                self.assertFalse(seen & values)
                seen |= values

    def test_truncation_keeps_eos(self):
        self.assertEqual(tokenize('abcde', FakeTokenizer(), 4), [1, 4, 4, 2])

    def test_sentencepiece_writes_to_korean_path(self):
        pairs = [Pair('안녕 반가워', '나도 반가워', '0')]
        with TemporaryDirectory() as folder:
            output = Path(folder) / '한국어'
            tokenizer = train_tokenizer(pairs, output, 32)
            self.assertEqual(tokenizer.decode(tokenizer.encode('안녕')), '안녕')
            self.assertTrue((output / 'tokenizer.model').is_file())

    def test_masks_do_not_leak_future_tokens(self):
        ids = torch.tensor([[1, 4, 0]])
        self.assertEqual(padding_mask(ids).tolist(), [[[[False, False, True]]]])
        self.assertEqual(causal_padding_mask(ids)[0, 0].tolist(),
                         [[False, True, True], [False, False, True], [False, False, True]])
        torch.manual_seed(42)
        model = Transformer(16, layers=1, dim=16, heads=2, units=32).eval()
        source = torch.tensor([[1, 7, 2, 0]])
        first = model(source, torch.tensor([[1, 5, 6]]))
        second = model(source, torch.tensor([[1, 5, 8]]))
        torch.testing.assert_close(first[:, :2], second[:, :2])
        self.assertEqual(tuple(first.shape), (1, 3, 16))

    def test_label_smoothing_only_changes_training_loss(self):
        from train import run_epoch, token_loss
        torch.manual_seed(42)
        model = Transformer(16, layers=1, dim=16, heads=2, units=32).eval()
        batch = (torch.tensor([[1, 7, 2]]), torch.tensor([[1, 5, 6]]), torch.tensor([[5, 6, 2]]))
        plain, count = token_loss(model, *batch)
        logits = model.project(model.hidden(batch[0], batch[1]).reshape(-1, 16))
        torch.testing.assert_close(plain, torch.nn.functional.cross_entropy(logits, batch[2].reshape(-1),
                                                                            reduction='sum'))
        smoothed, _ = token_loss(model, *batch, label_smoothing=0.1)
        self.assertFalse(torch.isclose(plain, smoothed))
        evaluated = run_epoch(model, [batch], 'cpu', label_smoothing=0.1)
        self.assertAlmostEqual(evaluated, (plain / count).item(), places=5)


if __name__ == '__main__':
    unittest.main()
