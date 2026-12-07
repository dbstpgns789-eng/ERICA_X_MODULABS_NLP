"""Prepare one-turn question/answer pairs and independent SentencePiece vocabularies."""

import ast
import csv
from collections import defaultdict
from dataclasses import dataclass
from io import BytesIO
import random
import re
import unicodedata
from zipfile import ZipFile

import sentencepiece as spm
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


PAD, BOS, EOS, UNK = 0, 1, 2, 3
SEED = 42
MAX_LENGTH = 40
EN_SEPARATOR = ' +++$+++ '
URLS = {
    'en': 'https://www.cs.cornell.edu/~cristian/data/cornell_movie_dialogs_corpus.zip',
    'ko': 'https://raw.githubusercontent.com/songys/Chatbot_data/master/ChatbotData.csv',
}
FILENAMES = {'en': 'cornell_movie_dialogs.zip', 'ko': 'ChatbotData.csv'}


@dataclass(frozen=True)
class Pair:
    question: str
    answer: str
    group: str


def normalize(text, language):
    text = unicodedata.normalize('NFC', text)
    text = ''.join(' ' if char.isspace() else char for char in text
                   if char.isspace() or unicodedata.category(char) not in {'Cc', 'Cf'})
    if language == 'en':
        text = text.lower().replace('’', "'")
    return re.sub(r'\s+', ' ', text).strip()


def raw_pairs(path, language, english_limit):
    if language == 'ko':
        with path.open(encoding='utf-8-sig', newline='') as handle:
            reader = csv.DictReader(handle)
            if not {'Q', 'A'}.issubset(reader.fieldnames or ()):
                raise ValueError('Expected Q and A columns')
            for index, row in enumerate(reader):
                yield Pair(row['Q'] or '', row['A'] or '', str(index))
        return

    with ZipFile(path) as archive:
        members = {name.rsplit('/', 1)[-1]: name for name in archive.namelist()
                   if name.endswith(('/movie_lines.txt', '/movie_conversations.txt'))}
        lines = {}
        for line in archive.read(members['movie_lines.txt']).decode('cp1252', errors='replace').splitlines():
            parts = line.split(EN_SEPARATOR, 4)
            if len(parts) == 5:
                lines[parts[0]] = parts[4]
        conversations = archive.read(members['movie_conversations.txt']).decode('ascii').splitlines()
    order = list(range(len(conversations)))
    random.Random(SEED).shuffle(order)
    count = 0
    for index in order:
        fields = conversations[index].split(EN_SEPARATOR, 3)
        ids = ast.literal_eval(fields[3])
        for left, right in zip(ids, ids[1:]):
            if left in lines and right in lines:
                yield Pair(lines[left], lines[right], str(index))
                count += 1
                if count >= english_limit:
                    return


def clean_pairs(rows, language):
    seen = set()
    answers = defaultdict(set)
    kept, examples = [], []
    stats = dict(raw=0, empty=0, duplicates=0)
    for raw in rows:
        stats['raw'] += 1
        question = normalize(raw.question, language)
        answer = normalize(raw.answer, language)
        if len(examples) < 5 and (question != raw.question or answer != raw.answer):
            examples.append({'before': [raw.question, raw.answer], 'after': [question, answer]})
        if not question or not answer:
            stats['empty'] += 1
        elif (question, answer) in seen:
            stats['duplicates'] += 1
        else:
            seen.add((question, answer))
            answers[question].add(answer)
            kept.append(Pair(question, answer, raw.group))
    stats.update(kept=len(kept), questions_with_multiple_answers=sum(len(a) > 1 for a in answers.values()))
    stats['multiple_answer_examples'] = [{'question': q, 'answers': sorted(a)[:4]}
                                          for q, a in answers.items() if len(a) > 1][:3]
    return kept, stats, examples


def split_pairs(pairs):
    """Keep the connected components of identical questions and dialogue IDs together."""
    parents = list(range(len(pairs)))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    by_question, by_group = {}, {}
    for index, row in enumerate(pairs):
        for owners, key in ((by_question, row.question), (by_group, row.group)):
            parents[root(index)] = root(owners.setdefault(key, index))
    groups = defaultdict(list)
    for index, row in enumerate(pairs):
        groups[root(index)].append(row)
    components = list(groups.values())
    random.Random(SEED).shuffle(components)
    components.sort(key=len, reverse=True)
    targets = {name: len(pairs) * share for name, share in (('train', .8), ('val', .1), ('test', .1))}
    result = {name: [] for name in targets}
    for component in components:
        split = max(targets, key=lambda name: 1 - len(result[name]) / targets[name])
        result[split].extend(component)
    for attribute in ('question', 'group'):
        seen = set()
        for rows in result.values():
            values = {getattr(row, attribute) for row in rows}
            if seen & values:
                raise ValueError(f'{attribute} leaked across splits')
            seen.update(values)
    return result


def train_tokenizer(rows, output, vocab):
    output.mkdir(parents=True, exist_ok=True)
    corpus = output / 'train_text.txt'
    with corpus.open('w', encoding='utf-8', newline='\n') as handle:
        for row in rows:
            handle.write(f'{row.question}\n{row.answer}\n')
    with corpus.open(encoding='utf-8') as sentences, BytesIO() as binary:
        spm.SentencePieceTrainer.train(
            sentence_iterator=sentences, model_writer=binary, vocab_size=vocab, model_type='bpe',
            character_coverage=1.0, hard_vocab_limit=False, pad_id=PAD, bos_id=BOS, eos_id=EOS,
            unk_id=UNK, shuffle_input_sentence=False, num_threads=4, minloglevel=2,
        )
        proto = binary.getvalue()
    (output / 'tokenizer.model').write_bytes(proto)
    sp = spm.SentencePieceProcessor(model_proto=proto)
    (output / 'tokenizer.vocab').write_text(
        ''.join(f'{sp.id_to_piece(i)}\t{sp.get_score(i)}\n' for i in range(sp.vocab_size())), encoding='utf-8',
    )
    if (sp.pad_id(), sp.bos_id(), sp.eos_id(), sp.unk_id()) != (PAD, BOS, EOS, UNK):
        raise ValueError('Tokenizer special IDs do not match')
    return sp


def tokenize(text, sp, length=MAX_LENGTH):
    return [BOS, *sp.encode(text, out_type=int)[:length - 2], EOS]


class DialogueDataset(Dataset):
    def __init__(self, rows, sp):
        self.samples = [(torch.tensor(tokenize(row.question, sp)), torch.tensor(tokenize(row.answer, sp)))
                        for row in rows]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def collate(samples):
    questions, answers = zip(*samples, strict=True)
    source = pad_sequence(questions, batch_first=True, padding_value=PAD)
    target = pad_sequence(answers, batch_first=True, padding_value=PAD)
    return source, target[:, :-1], target[:, 1:]
