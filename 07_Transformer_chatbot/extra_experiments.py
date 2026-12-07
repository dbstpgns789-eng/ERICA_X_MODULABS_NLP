"""Extra experiments on the selected checkpoints: question swap, decoding, and answer copying."""

import json
from pathlib import Path
import random

import sentencepiece as spm
import torch

from data import BOS, EOS, PAD, UNK, MAX_LENGTH, SEED, DialogueDataset, Pair, clean_pairs, normalize, \
    raw_pairs, split_pairs, tokenize
from train import ROOT, dataset_path, generate, make_loader, run_epoch, save_json
from transformer import Transformer, padding_mask

SAMPLE_SEEDS = (0, 1, 2)
TOP_K = 10


def load(language):
    output = ROOT / 'results' / language
    sp = spm.SentencePieceProcessor(model_proto=(output / 'tokenizer.model').read_bytes())
    model = Transformer(sp.vocab_size())
    model.load_state_dict(torch.load(output / 'best.pt', weights_only=True)['state'])
    rows, _, _ = clean_pairs(raw_pairs(dataset_path(language), language, 50_000), language)
    splits = split_pairs(rows)
    report = json.loads((output / 'data_report.json').read_text(encoding='utf-8'))
    # The splits must be the same ones the checkpoint was trained and selected on.
    assert {k: len(v) for k, v in splits.items()} == report['stats']['splits']
    return output, sp, model.eval(), splits


def question_swap(model, sp, test):
    """Loss of each reference answer under its own question vs. another test question."""
    order = list(range(len(test)))
    random.Random(SEED).shuffle(order)
    # Pair each answer with the question of the next row in a shuffled cycle, so no row keeps its question.
    swapped = [Pair(test[order[(i + 1) % len(test)]].question, test[order[i]].answer, '')
               for i in range(len(test))]
    true = run_epoch(model, make_loader(DialogueDataset(test, sp), 64, SEED), 'cpu')
    other = run_epoch(model, make_loader(DialogueDataset(swapped, sp), 64, SEED), 'cpu')
    return dict(pairs=len(test), true_question_loss=true, swapped_question_loss=other, gap=other - true)


@torch.inference_mode()
def sample(model, sp, text, language, generator, k=TOP_K):
    """Same loop as train.generate, but draw from the top-k tokens instead of taking the argmax."""
    source = torch.tensor([tokenize(normalize(text, language), sp)])
    mask = padding_mask(source)
    memory = model.encode(source, mask)
    result = [BOS]
    for _ in range(MAX_LENGTH - 1):
        logits = model.project(model.decode(torch.tensor([result]), memory, mask)[:, -1])[0]
        logits[[PAD, BOS, UNK]] = float('-inf')
        values, indices = logits.topk(k)
        token = indices[torch.multinomial(values.softmax(-1), 1, generator=generator)].item()
        if token == EOS:
            break
        result.append(token)
    return sp.decode(result[1:])


def decoding(model, sp, language, questions, train_answers):
    runs = {'greedy': [generate(model, sp, q, language) for q in questions]}
    for seed in SAMPLE_SEEDS:
        generator = torch.Generator().manual_seed(seed)
        runs[f'top{TOP_K}_seed{seed}'] = [sample(model, sp, q, language, generator) for q in questions]
    summary = {name: dict(distinct=len(set(replies)), empty=sum(not r for r in replies),
                          copied_from_train=sum(r in train_answers for r in replies),
                          mean_pieces=sum(len(sp.encode(r)) for r in replies) / len(replies))
               for name, replies in runs.items()}
    cases = [dict(question=q, **{name: replies[i] for name, replies in runs.items()})
             for i, q in enumerate(questions)]
    return summary, cases


def main():
    torch.set_num_threads(5)
    out = ROOT / 'results' / 'extra'
    out.mkdir(exist_ok=True)
    summary = {'top_k': TOP_K, 'sample_seeds': list(SAMPLE_SEEDS)}
    for language in ('ko', 'en'):
        output, sp, model, splits = load(language)
        questions = [c['question'] for c in json.loads((output / 'evaluation_inputs.json').read_text('utf-8'))]
        train_answers = {row.answer for row in splits['train']}
        swap = question_swap(model, sp, splits['test'])
        decode_summary, cases = decoding(model, sp, language, questions, train_answers)
        summary[language] = dict(question_swap=swap, decoding=decode_summary)
        save_json(out / f'{language}_decoding_cases.json', cases)
        print(language, 'done', flush=True)
    save_json(out / 'summary.json', summary)


if __name__ == '__main__':
    main()
