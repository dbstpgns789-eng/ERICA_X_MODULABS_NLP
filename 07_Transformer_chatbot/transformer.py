"""An explicit encoder-decoder Transformer in the order used in node 7."""

import math

import torch
from torch import nn

from data import MAX_LENGTH, PAD


class PositionalEncoding(nn.Module):
    def __init__(self, dim, length=MAX_LENGTH):
        super().__init__()
        position = torch.arange(length, dtype=torch.float32)[:, None]
        frequencies = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000) / dim))
        table = torch.empty(length, dim)
        table[:, 0::2] = (position * frequencies).sin()
        table[:, 1::2] = (position * frequencies[:dim // 2]).cos()
        self.register_buffer('table', table.unsqueeze(0))

    def forward(self, inputs):
        return inputs + self.table[:, :inputs.size(1)].to(dtype=inputs.dtype)


def scaled_dot_product_attention(query, key, value, mask=None):
    scores = query @ key.transpose(-2, -1) / math.sqrt(query.size(-1))
    if mask is not None:
        scores = scores.masked_fill(mask, float('-inf'))
    weights = scores.softmax(dim=-1)
    return weights @ value, weights


class MultiHeadAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        if dim % heads:
            raise ValueError('dim must be divisible by heads')
        self.heads, self.depth = heads, dim // heads
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.output = nn.Linear(dim, dim)

    def split(self, x):
        return x.reshape(x.size(0), x.size(1), self.heads, self.depth).transpose(1, 2)

    def forward(self, query, key, value, mask=None):
        q = self.split(self.query(query))
        k = self.split(self.key(key))
        v = self.split(self.value(value))
        context, _ = scaled_dot_product_attention(q, k, v, mask)
        combined = context.transpose(1, 2).reshape(query.size(0), query.size(1), -1)
        return self.output(combined)


def padding_mask(ids):
    return (ids == PAD)[:, None, None, :]


def causal_padding_mask(ids):
    length = ids.size(1)
    future = torch.ones((length, length), dtype=torch.bool, device=ids.device).triu(1)
    return padding_mask(ids) | future[None, None]


def feed_forward(dim, units):
    return nn.Sequential(nn.Linear(dim, units), nn.ReLU(), nn.Linear(units, dim))


class EncoderLayer(nn.Module):
    def __init__(self, dim, heads, units, dropout):
        super().__init__()
        self.attention = MultiHeadAttention(dim, heads)
        self.ffn = feed_forward(dim, units)
        self.dropout = nn.Dropout(dropout)
        self.attention_norm = nn.LayerNorm(dim)
        self.ffn_norm = nn.LayerNorm(dim)

    def forward(self, x, mask):
        x = self.attention_norm(x + self.dropout(self.attention(x, x, x, mask)))
        return self.ffn_norm(x + self.dropout(self.ffn(x)))


class DecoderLayer(nn.Module):
    def __init__(self, dim, heads, units, dropout):
        super().__init__()
        self.self_attention = MultiHeadAttention(dim, heads)
        self.cross_attention = MultiHeadAttention(dim, heads)
        self.ffn = feed_forward(dim, units)
        self.dropout = nn.Dropout(dropout)
        self.self_norm = nn.LayerNorm(dim)
        self.cross_norm = nn.LayerNorm(dim)
        self.ffn_norm = nn.LayerNorm(dim)

    def forward(self, x, memory, target_mask, source_mask):
        x = self.self_norm(x + self.dropout(self.self_attention(x, x, x, target_mask)))
        x = self.cross_norm(x + self.dropout(self.cross_attention(x, memory, memory, source_mask)))
        return self.ffn_norm(x + self.dropout(self.ffn(x)))


class Transformer(nn.Module):
    def __init__(self, vocab_size, layers=2, dim=256, heads=8, units=512, dropout=0.1):
        super().__init__()
        self.scale = math.sqrt(dim)
        self.source_embedding = nn.Embedding(vocab_size, dim, padding_idx=PAD)
        self.target_embedding = nn.Embedding(vocab_size, dim, padding_idx=PAD)
        for embedding in (self.source_embedding, self.target_embedding):
            nn.init.normal_(embedding.weight, std=dim ** -0.5)
            with torch.no_grad():
                embedding.weight[PAD].zero_()
        self.position = PositionalEncoding(dim)
        self.dropout = nn.Dropout(dropout)
        self.encoder = nn.ModuleList(EncoderLayer(dim, heads, units, dropout) for _ in range(layers))
        self.decoder = nn.ModuleList(DecoderLayer(dim, heads, units, dropout) for _ in range(layers))
        self.project = nn.Linear(dim, vocab_size)

    def encode(self, source, mask):
        memory = self.dropout(self.position(self.source_embedding(source) * self.scale))
        for layer in self.encoder:
            memory = layer(memory, mask)
        return memory

    def decode(self, target, memory, source_mask):
        target_mask = causal_padding_mask(target)
        x = self.dropout(self.position(self.target_embedding(target) * self.scale))
        for layer in self.decoder:
            x = layer(x, memory, target_mask, source_mask)
        return x

    def hidden(self, source, target):
        mask = padding_mask(source)
        return self.decode(target, self.encode(source, mask), mask)

    def forward(self, source, target):
        return self.project(self.hidden(source, target))
