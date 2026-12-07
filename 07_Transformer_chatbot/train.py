"""Train and evaluate one language on the node 7/8 chatbot pipeline."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import time
from urllib.request import urlopen

import sentencepiece as spm
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from data import (BOS, EOS, PAD, UNK, MAX_LENGTH, SEED, FILENAMES, URLS, DialogueDataset,
                  clean_pairs, collate, normalize, raw_pairs, split_pairs, tokenize, train_tokenizer)
from transformer import Transformer, padding_mask


ROOT = Path(__file__).resolve().parent


def save_json(path, obj):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


def dataset_path(language):
    path = ROOT / 'data' / FILENAMES[language]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(URLS[language], timeout=60) as response:
            payload = response.read()
        path.write_bytes(payload)
    return path


def prepare(language, output, english_limit=50_000, vocab=8000):
    path = dataset_path(language)
    rows, counts, examples = clean_pairs(raw_pairs(path, language, english_limit), language)
    split = split_pairs(rows)
    if not all(split.values()):
        raise ValueError('Training, validation, and test must all contain rows')
    tokenizer = train_tokenizer(split['train'], output, vocab)
    by_question = {}
    for row in split['test']:
        by_question.setdefault(row.question, []).append(row.answer)
    prompts = random.Random(SEED).sample(list(by_question), k=min(20, len(by_question)))
    evaluation = [{'question': q, 'references': by_question[q]} for q in prompts]
    save_json(output / 'evaluation_inputs.json', evaluation)
    sample = split['train'][0]
    counts.update(splits={name: len(pairs) for name, pairs in split.items()},
                  sha256=hashlib.sha256(path.read_bytes()).hexdigest(), tokenizer_vocab=tokenizer.vocab_size(),
                  unique_question_overlap=0, group_overlap=0,
                  truncated={name: {
                      'questions': sum(len(tokenizer.encode(row.question)) > MAX_LENGTH - 2 for row in pairs),
                      'answers': sum(len(tokenizer.encode(row.answer)) > MAX_LENGTH - 2 for row in pairs),
                  } for name, pairs in split.items()})
    report = dict(stats=counts, normalization_examples=examples,
                  token_example={'question': sample.question, 'answer': sample.answer,
                                 'pieces': tokenizer.encode(sample.question, out_type=str),
                                 'question_ids': tokenize(sample.question, tokenizer),
                                 'decoder_input': tokenize(sample.answer, tokenizer)[:-1],
                                 'labels': tokenize(sample.answer, tokenizer)[1:]})
    save_json(output / 'data_report.json', report)
    return split, tokenizer, evaluation


def batch_order(dataset, batch_size, seed):
    indices = list(range(len(dataset)))
    rng = random.Random(seed)
    rng.shuffle(indices)
    batches = []
    for start in range(0, len(indices), batch_size * 20):
        chunk = indices[start:start + batch_size * 20]
        chunk.sort(key=lambda index: max(len(ids) for ids in dataset[index]))
        batches.extend(chunk[i:i + batch_size] for i in range(0, len(chunk), batch_size))
    rng.shuffle(batches)
    return batches


def make_loader(dataset, batch_size, seed):
    return DataLoader(dataset, batch_sampler=batch_order(dataset, batch_size, seed), collate_fn=collate)


def warmup_rate(step, dim=256, warmup_steps=500):
    step = max(step, 1)
    return dim ** -0.5 * min(step ** -0.5, step * warmup_steps ** -1.5)


def token_loss(model, source, decoder_input, labels, label_smoothing=0.0):
    valid = labels != PAD
    hidden = model.hidden(source, decoder_input)
    # Only real target tokens need vocabulary logits. This is equivalent to ignoring PAD in the loss.
    logits = model.project(hidden[valid])
    return F.cross_entropy(logits, labels[valid], reduction='sum', label_smoothing=label_smoothing), valid.sum()


def run_epoch(model, loader, device, optimizer=None, scheduler=None, progress=0, label_smoothing=0.0):
    training = optimizer is not None
    model.train(training)
    totals = torch.zeros(2, device=device)
    since = time.perf_counter()
    with torch.set_grad_enabled(training):
        for index, batch in enumerate(loader, 1):
            source, decoder_input, labels = (tensor.to(device) for tensor in batch)
            if training:
                optimizer.zero_grad(set_to_none=True)
            # Smoothing changes the training target only; validation and test losses stay comparable.
            loss, count = token_loss(model, source, decoder_input, labels, label_smoothing if training else 0.0)
            if training:
                (loss / count).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
            totals += torch.stack([loss.detach(), count])
            if progress and index % progress == 0:
                print(f'  {index}/{len(loader)} batches · {time.perf_counter() - since:.1f}s', flush=True)
    loss, count = totals.tolist()
    mean = loss / count
    if not torch.isfinite(totals).all():
        raise ValueError('Non-finite token loss')
    return mean


@torch.inference_mode()
def generate(model, tokenizer, text, language):
    text = normalize(text, language)
    if not text:
        return ''
    model.eval()
    device = next(model.parameters()).device
    source = torch.tensor([tokenize(text, tokenizer)], device=device)
    mask = padding_mask(source)
    memory = model.encode(source, mask)
    result = [BOS]
    for _ in range(MAX_LENGTH - 1):
        target = torch.tensor([result], device=device)
        logits = model.project(model.decode(target, memory, mask)[:, -1])
        logits[:, [PAD, BOS, UNK]] = float('-inf')
        token = logits.argmax(dim=-1).item()
        if token == EOS:
            break
        result.append(token)
    return tokenizer.decode(result[1:])


def load_reply(output, language, device='cpu'):
    bundle = torch.load(output / 'best.pt', map_location=device, weights_only=True)
    tokenizer = spm.SentencePieceProcessor(model_proto=(output / 'tokenizer.model').read_bytes())
    model = Transformer(tokenizer.vocab_size()).to(device)
    model.load_state_dict(bundle['state'])

    def reply(text: str) -> str:
        return generate(model, tokenizer, text, language)

    return reply, bundle['epoch']


def train(language, output, epochs=15, batch_size=64, english_limit=50_000, vocab=8000, threads=6,
          dropout=0.1, label_smoothing=0.0):
    if not 1 <= epochs <= 15:
        raise ValueError('epochs must be between 1 and 15')
    if (output / 'history.json').exists():
        raise FileExistsError(f'Choose a new --output directory for a new run: {output}')
    torch.set_num_threads(threads)
    torch.manual_seed(SEED)
    random.seed(SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'{language}: Python {sys.version.split()[0]}, PyTorch {torch.__version__}, {device}', flush=True)
    splits, sp, evaluation = prepare(language, output, english_limit, vocab)
    print(f'{language}: {[(name, len(rows)) for name, rows in splits.items()]}, vocab={sp.vocab_size()}', flush=True)
    datasets = {name: DialogueDataset(pairs, sp) for name, pairs in splits.items()}
    model = Transformer(sp.vocab_size(), dropout=dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: warmup_rate(step + 1))
    val_loader = make_loader(datasets['val'], batch_size, SEED)
    source, dec, labels = (tensor.to(device) for tensor in next(iter(make_loader(datasets['train'], batch_size, SEED))))
    model.eval()
    with torch.no_grad():
        loss, count = token_loss(model, source, dec, labels)
        smoke_loss = float(loss / count)
    if not torch.isfinite(torch.tensor(smoke_loss)):
        raise ValueError('Non-finite one-batch smoke test')
    smoke = dict(source=list(source.shape), decoder_input=list(dec.shape), labels=list(labels.shape),
                 logits_shape=[*labels.shape, sp.vocab_size()], loss=smoke_loss)
    history = {'language': language, 'python': sys.version.split()[0], 'torch': str(torch.__version__),
               'sentencepiece': spm.__version__, 'device': str(device), 'threads': threads, 'seed': SEED,
               'batch_size': batch_size, 'max_epochs': epochs, 'patience': 3, 'warmup_steps': 500,
               'vocab': vocab, 'dropout': dropout, 'label_smoothing': label_smoothing,
               'smoke': smoke, 'epochs': [], 'complete': False}
    print(f'{language}: one batch {smoke}', flush=True)
    history['initial_val_loss'] = run_epoch(model, val_loader, device)
    save_json(output / 'history.json', history)
    best_loss, stale = float('inf'), 0
    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        print(f'{language}: epoch {epoch}', flush=True)
        train_loader = make_loader(datasets['train'], batch_size, SEED + epoch)
        train_loss = run_epoch(model, train_loader, device, optimizer, scheduler, progress=100,
                               label_smoothing=label_smoothing)
        val_loss = run_epoch(model, val_loader, device)
        row = dict(epoch=epoch, train_loss=train_loss, val_loss=val_loss,
                   seconds=round(time.perf_counter() - start, 2))
        history['epochs'].append(row)
        if val_loss < best_loss:
            best_loss, stale = val_loss, 0
            history['best_epoch'] = epoch
            torch.save({'epoch': epoch, 'state': model.state_dict()}, output / 'best.tmp')
            (output / 'best.tmp').replace(output / 'best.pt')
        else:
            stale += 1
        print(f'{language}: {row}, best={history["best_epoch"]}', flush=True)
        save_json(output / 'history.json', history)
        if stale == 3:
            break

    checkpoint = torch.load(output / 'best.pt', map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['state'])
    history['test_loss'] = run_epoch(model, make_loader(datasets['test'], batch_size, SEED), device)
    for case in evaluation:
        case['reply'] = generate(model, sp, case['question'], language)
    save_json(output / 'predictions.json', evaluation)
    history['complete'] = True
    save_json(output / 'history.json', history)
    print(f'{language}: test loss={history["test_loss"]:.4f}, {len(evaluation)} generated responses', flush=True)
    return history


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('language', choices=FILENAMES)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--epochs', type=int, default=15)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--english-limit', type=int, default=50_000)
    parser.add_argument('--vocab', type=int, default=8000)
    parser.add_argument('--threads', type=int, default=6)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--label-smoothing', type=float, default=0.0)
    args = parser.parse_args()
    train(args.language, args.output or ROOT / 'results' / args.language, args.epochs, args.batch_size,
          args.english_limit, args.vocab, args.threads, args.dropout, args.label_smoothing)
