"""Compare the Korean baseline and improvement runs on tokenizer-independent metrics."""

import json
import random

import sentencepiece as spm
import torch

from data import SEED, DialogueDataset, Pair, clean_pairs, raw_pairs, split_pairs
from train import ROOT, dataset_path, make_loader, save_json, token_loss
from transformer import Transformer

RUNS = {'base': 'ko', 'v2000': 'ko_v2000', 'reg': 'ko_reg', 'v2000_reg': 'ko_v2000_reg'}
WORDS = ['위험하고', '위험해', '위험은', '퇴근 시간', '퇴근하고', '이별했어', '헤어졌어']


@torch.inference_mode()
def loss_per_char(model, sp, rows):
    """Summed answer-token loss divided by answer characters, so different vocabularies compare fairly."""
    total = 0.0
    for source, decoder_input, labels in make_loader(DialogueDataset(rows, sp), 64, SEED):
        total += token_loss(model, source, decoder_input, labels)[0].item()
    return total / sum(len(row.answer) for row in rows)


def swapped(rows):
    order = list(range(len(rows)))
    random.Random(SEED).shuffle(order)
    return [Pair(rows[order[(i + 1) % len(rows)]].question, rows[order[i]].answer, '') for i in range(len(rows))]


def main():
    torch.set_num_threads(8)
    splits = split_pairs(clean_pairs(raw_pairs(dataset_path('ko'), 'ko', 50_000), 'ko')[0])
    train_answers = {row.answer for row in splits['train']}
    summary = {}
    for name, folder in RUNS.items():
        out = ROOT / 'results' / folder
        history = json.loads((out / 'history.json').read_text(encoding='utf-8'))
        sp = spm.SentencePieceProcessor(model_proto=(out / 'tokenizer.model').read_bytes())
        model = Transformer(sp.vocab_size())
        model.load_state_dict(torch.load(out / 'best.pt', weights_only=True)['state'])
        model.eval()
        replies = [case['reply'] for case in json.loads((out / 'predictions.json').read_text(encoding='utf-8'))]
        test_char = loss_per_char(model, sp, splits['test'])
        summary[name] = dict(
            folder=folder, vocab=sp.vocab_size(), dropout=history.get('dropout', 0.1),
            label_smoothing=history.get('label_smoothing', 0.0), best_epoch=history['best_epoch'],
            epochs=[(row['epoch'], row['train_loss'], row['val_loss']) for row in history['epochs']],
            val_char_loss=loss_per_char(model, sp, splits['val']), test_char_loss=test_char,
            swap_char_gap=loss_per_char(model, sp, swapped(splits['test'])) - test_char,
            distinct=len(set(replies)), copied_from_train=sum(r in train_answers for r in replies),
            pieces={word: sp.encode(word, out_type=str) for word in WORDS})
        print(name, 'done', flush=True)
    save_json(ROOT / 'results' / 'improve_summary.json', summary)


if __name__ == '__main__':
    main()
