"""Tokenizer and embedding bus.

Everything here is derived from fixed seeds (SHAKE-256 expanded into float tables), so there is nothing to
download and every machine produces the same vectors:

* byte tokens 0..255, PAD/BOS/EOS specials, and 4096 hashed sub-word buckets (char bi/tri-grams and words)
* a (VOCAB, D) embedding table whose rows are unit vectors
* deterministic orthonormal projections (QR of a seeded matrix) used as the tied Q/K projection and the
  value-space projection of the attention memory
* sinusoidal positional encodings for sequence embeddings
"""
from __future__ import annotations

import hashlib
import re
import zlib
from functools import lru_cache

import numpy as np

D_MODEL = 128
N_BYTE = 256
PAD, BOS, EOS = 256, 257, 258
N_SPECIAL = 259
N_BUCKETS = 4096
VOCAB_SIZE = N_SPECIAL + N_BUCKETS
EMBED_VERSION = "ai-system/embed/v1"

_WORD = re.compile(rb"[a-z0-9_]+")


def seeded_unit_rows(label: str, rows: int, d: int) -> np.ndarray:
    """rows x d float32 matrix of unit vectors, a pure function of (label, rows, d)."""
    raw = hashlib.shake_256(label.encode()).digest(rows * d * 2)
    u = np.frombuffer(raw, dtype="<u2").astype(np.float32).reshape(rows, d)
    x = (u - 32767.5) / 32768.0
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    return np.ascontiguousarray(x, dtype=np.float32)


@lru_cache(maxsize=8)
def embedding_table(d: int = D_MODEL) -> np.ndarray:
    t = seeded_unit_rows(EMBED_VERSION + "/table", VOCAB_SIZE, d)
    t.setflags(write=False)
    return t


@lru_cache(maxsize=16)
def orthonormal(label: str, d: int = D_MODEL) -> np.ndarray:
    """Deterministic d x d orthonormal matrix (Q of a QR factorisation, signs fixed)."""
    raw = hashlib.shake_256((EMBED_VERSION + "/ortho/" + label).encode()).digest(d * d * 2)
    m = np.frombuffer(raw, dtype="<u2").astype(np.float64).reshape(d, d)
    m = (m - 32767.5) / 32768.0
    q, r = np.linalg.qr(m)
    q = q * np.sign(np.diag(r))
    out = np.ascontiguousarray(q, dtype=np.float32)
    out.setflags(write=False)
    return out


def _bucket(prefix: bytes, gram: bytes) -> int:
    return N_SPECIAL + zlib.crc32(prefix + gram) % N_BUCKETS


class Tokenizer:
    """Byte tokenizer with hashed sub-word ids. encode_bytes/decode_bytes round-trip exactly."""

    def encode_bytes(self, data: bytes | str, bos: bool = True, eos: bool = True) -> np.ndarray:
        b = data.encode("utf-8") if isinstance(data, str) else bytes(data)
        ids = np.frombuffer(b, dtype=np.uint8).astype(np.int32)
        parts = []
        if bos:
            parts.append(np.array([BOS], dtype=np.int32))
        parts.append(ids)
        if eos:
            parts.append(np.array([EOS], dtype=np.int32))
        return np.concatenate(parts)

    def decode_bytes(self, ids) -> bytes:
        a = np.asarray(ids)
        return bytes(a[(a >= 0) & (a < N_BYTE)].astype(np.uint8).tolist())

    def subwords(self, text: str) -> tuple[np.ndarray, np.ndarray]:
        """Sub-word ids and weights for a text (lower-cased): bytes, bi/tri-grams with ^ $ borders, words."""
        s = text.lower().encode("utf-8")[:512]
        padded = b"^" + s + b"$"
        ids: list[int] = list(s)
        w: list[float] = [0.5] * len(s)
        for n, pre in ((2, b"2:"), (3, b"3:")):
            for i in range(len(padded) - n + 1):
                ids.append(_bucket(pre, padded[i : i + n]))
                w.append(1.0)
        for m in _WORD.finditer(s):
            ids.append(_bucket(b"w:", m.group(0)))
            w.append(1.5)
        return np.asarray(ids, dtype=np.int32), np.asarray(w, dtype=np.float32)


_TOK = Tokenizer()


@lru_cache(maxsize=8192)
def _embed_cached(text: str, d: int) -> np.ndarray:
    ids, w = _TOK.subwords(text)
    v = (embedding_table(d)[ids] * w[:, None]).sum(axis=0)
    n = float(np.linalg.norm(v))
    v = v / n if n > 0 else v
    v = np.ascontiguousarray(v, dtype=np.float32)
    v.setflags(write=False)
    return v


def embed_text(text: str | bytes, d: int = D_MODEL) -> np.ndarray:
    """Unit-norm d-vector for a text. Lexical (sub-word hashed), so near-identical strings land close together."""
    if isinstance(text, (bytes, bytearray)):
        text = bytes(text).decode("utf-8", errors="replace")
    return _embed_cached(text, d)


def positional_encoding(length: int, d: int = D_MODEL) -> np.ndarray:
    pos = np.arange(length, dtype=np.float64)[:, None]
    i = np.arange(d // 2, dtype=np.float64)[None, :]
    ang = pos / np.power(10000.0, 2 * i / d)
    pe = np.zeros((length, d), dtype=np.float32)
    pe[:, 0::2] = np.sin(ang)
    pe[:, 1::2] = np.cos(ang)
    return pe


def embed_sequence(ids, d: int = D_MODEL) -> np.ndarray:
    """(L, d) token embeddings + sinusoidal positions."""
    a = np.asarray(ids, dtype=np.int64)
    return embedding_table(d)[a] + positional_encoding(len(a), d)
