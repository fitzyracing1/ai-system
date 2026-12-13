"""Neural core: opcode router, associative attention memory, learned policy classifier, tensor ALU.

All state is numpy tensors.  Nothing here calls an LLM or a network; the "model" is a small set of layers
whose weights are compiled deterministically and (for the classifier) trained online.
"""
from __future__ import annotations

import base64
import hashlib
import math

import numpy as np

from . import tokens as T


class CommandError(Exception):
    """A well-formed, authentic command that cannot be executed (bad arguments, memory full, ...)."""


OPCODES = ("PING", "STATUS", "SET", "GET", "DEL", "LIST", "QUERY", "EVAL", "TRAIN", "INFER", "CHECKPOINT")
UNKNOWN = len(OPCODES)  # extra "reject" class in the router softmax

ALIASES = {
    "PING": ["ping", "pong", "hello", "alive", "heartbeat"],
    "STATUS": ["status", "stat", "stats", "health", "info"],
    "SET": ["set", "put", "store", "write", "remember"],
    "GET": ["get", "fetch", "read", "retrieve", "lookup"],
    "DEL": ["del", "delete", "remove", "rm", "erase", "forget"],
    "LIST": ["list", "ls", "keys", "dir", "enumerate"],
    "QUERY": ["query", "search", "find", "similar", "match", "seek"],
    "EVAL": ["eval", "calc", "compute", "alu", "math"],
    "TRAIN": ["train", "learn", "fit", "update", "teach"],
    "INFER": ["infer", "predict", "classify", "score", "judge"],
    "CHECKPOINT": ["checkpoint", "ckpt", "persist", "backup", "attest"],
}
NEGATIVE_WORDS = [
    "drop", "shutdown", "sudo", "exec", "admin", "root", "kill", "format", "reboot", "xyzzy", "foo", "bar", "test",
    "asdf", "qwerty", "select", "insert", "wget", "curl", "bash", "chmod", "passwd", "ignore", "override", "jailbreak",
    "please", "thanks", "weather", "banana", "lorem", "ipsum", "null", "undefined", "nan", "x", "zz", "a1b2c3",
]


# --------------------------------------------------------------------------------------------- helpers
def _softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    z = z - np.max(z, axis=axis, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=axis, keepdims=True)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def sha256_arrays(arrays: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for name in sorted(arrays):
        a = np.ascontiguousarray(arrays[name])
        h.update(name.encode() + b"\x00" + str(a.dtype).encode() + b"\x00" + repr(a.shape).encode() + b"\x00")
        h.update(a.tobytes())
    return h.hexdigest()


def _variants(word: str) -> set[str]:
    out: set[str] = set()
    if len(word) >= 4:
        for i in range(len(word)):
            out.add(word[:i] + word[i + 1 :])
        for i in range(len(word) - 1):
            out.add(word[:i] + word[i + 1] + word[i] + word[i + 2 :])
    out.discard(word)
    return out


def _garbage(n: int) -> list[str]:
    raw = hashlib.shake_256(b"ai-system/router/garbage").digest(n * 16)
    alphabet = "abcdefghijklmnopqrstuvwxyz0123456789_-./:;!?%$#@"
    out = []
    for i in range(n):
        chunk = raw[i * 16 : (i + 1) * 16]
        length = 2 + chunk[0] % 11
        out.append("".join(alphabet[b % len(alphabet)] for b in chunk[1 : 1 + length]))
    banned = {a for v in ALIASES.values() for a in v}
    return [g for g in out if g not in banned]


# --------------------------------------------------------------------------------------------- router
class RouteResult:
    __slots__ = ("opcode", "confidence", "accepted", "probs", "argmax")

    def __init__(self, opcode, confidence, accepted, probs, argmax):
        self.opcode, self.confidence, self.accepted, self.probs, self.argmax = opcode, confidence, accepted, probs, argmax


class NeuralRouter:
    """softmax(W_route @ x + b_route) over the 11 opcodes plus a learned UNKNOWN class; x = embedded verb token."""

    def __init__(self, W: np.ndarray, b: np.ndarray, threshold: float = 0.75):
        self.W_route = np.ascontiguousarray(W, dtype=np.float32)
        self.b_route = np.ascontiguousarray(b, dtype=np.float32)
        self.threshold = float(threshold)

    @classmethod
    def compile(cls, threshold: float = 0.75, d: int = T.D_MODEL, steps: int = 1500, lr: float = 40.0) -> "NeuralRouter":
        """Compile the router: initialise from class prototypes, then softmax-regression to convergence.

        Training set = every alias (weight 3), typo variants (weight 1), and deterministic garbage tokens mapped
        to UNKNOWN.  Fully deterministic: no RNG state, identical weights on every run.
        """
        words, labels, wts = [], [], []
        owner = {a: op for op, v in ALIASES.items() for a in v}
        for i, op in enumerate(OPCODES):
            for a in ALIASES[op]:
                words.append(a); labels.append(i); wts.append(3.0)
                for v in sorted(_variants(a)):
                    if v not in owner:
                        words.append(v); labels.append(i); wts.append(1.0)
        for g in _garbage(1500) + NEGATIVE_WORDS:
            words.append(g); labels.append(UNKNOWN); wts.append(1.0)
        X = np.stack([T.embed_text(w, d) for w in words]).astype(np.float64)
        y = np.asarray(labels)
        w = np.asarray(wts, dtype=np.float64)
        n_cls = UNKNOWN + 1
        Y = np.eye(n_cls)[y]
        W = np.zeros((n_cls, d))
        for c in range(n_cls):  # prototype init
            m = X[y == c].mean(axis=0)
            W[c] = m / (np.linalg.norm(m) + 1e-9)
        b = np.zeros(n_cls)
        wn = (w / w.sum())[:, None]
        for _ in range(steps):  # full-batch gradient descent on weighted cross-entropy
            P = _softmax(X @ W.T + b)
            G = (P - Y) * wn
            W -= lr * (G.T @ X) + 1e-5 * W
            b -= lr * G.sum(axis=0)
        return cls(W.astype(np.float32), b.astype(np.float32), threshold)

    def forward(self, verb: str) -> np.ndarray:
        x = T.embed_text(verb)
        return _softmax(self.W_route @ x + self.b_route).astype(np.float32)

    def route(self, verb: str) -> RouteResult:
        if not verb or len(verb) > 32:
            p = np.zeros(UNKNOWN + 1, dtype=np.float32); p[UNKNOWN] = 1.0
            return RouteResult(None, 0.0, False, p, UNKNOWN)
        p = self.forward(verb)
        k = int(np.argmax(p))
        best = int(np.argmax(p[:UNKNOWN]))  # confidence is always reported for the best real opcode
        conf = float(p[best])
        ok = k != UNKNOWN and conf >= self.threshold
        return RouteResult(OPCODES[best] if ok else None, conf, ok, p, k)

    def tensors(self) -> dict[str, np.ndarray]:
        return {"W_route": self.W_route, "b_route": self.b_route}


# --------------------------------------------------------------------------------------------- memory
class AttentionMemory:
    """System state as tensors.

    K_mem   (N,D)   float32  key embedding, tied Q/K orthonormal projection of embed(key)
    S_mem   (N,D)   float32  content embedding of key+value in the value-space projection (for QUERY)
    V_mem   (N,VB)  float32  exact byte tensor: byte b is stored as b/255 and decoded with round(x*255)
    K_bytes (N,KB)  uint8    raw key bytes (exact-match lookup is a tensor compare, not a dict)
    K_len/V_len     int32    lengths; active  bool mask
    """

    def __init__(self, capacity: int = 256, key_bytes: int = 64, val_bytes: int = 512, d: int = T.D_MODEL, beta: float = 16.0):
        self.d, self.KB, self.VB, self.beta = d, key_bytes, val_bytes, float(beta)
        self.K_mem = np.zeros((capacity, d), np.float32)
        self.S_mem = np.zeros((capacity, d), np.float32)
        self.V_mem = np.zeros((capacity, val_bytes), np.float32)
        self.K_bytes = np.zeros((capacity, key_bytes), np.uint8)
        self.K_len = np.zeros(capacity, np.int32)
        self.V_len = np.zeros(capacity, np.int32)
        self.active = np.zeros(capacity, np.bool_)
        self.Wqk = T.orthonormal("qk", d)
        self.Wv = T.orthonormal("v", d)

    @property
    def capacity(self) -> int:
        return int(self.active.shape[0])

    @property
    def used(self) -> int:
        return int(self.active.sum())

    def tensors(self) -> dict[str, np.ndarray]:
        return {"K_mem": self.K_mem, "S_mem": self.S_mem, "V_mem": self.V_mem, "K_bytes": self.K_bytes,
                "K_len": self.K_len, "V_len": self.V_len, "active": self.active}

    def load(self, t: dict[str, np.ndarray]) -> None:
        for name, cur in self.tensors().items():
            a = t[name]
            if a.shape != cur.shape or a.dtype != cur.dtype:
                raise ValueError(f"tensor {name}: expected {cur.dtype}{cur.shape}, got {a.dtype}{a.shape}")
            setattr(self, name, np.ascontiguousarray(a).copy())

    # -- encoding
    def _key_row(self, key: bytes) -> np.ndarray:
        row = np.zeros(self.KB, np.uint8)
        row[: len(key)] = np.frombuffer(key, np.uint8)
        return row

    def _check_key(self, key: bytes) -> None:
        if not key or len(key) > self.KB:
            raise CommandError(f"key must be 1..{self.KB} bytes")

    def _find(self, key: bytes) -> int:
        if not key or len(key) > self.KB:
            return -1
        m = self.active & (self.K_len == len(key)) & (self.K_bytes == self._key_row(key)).all(axis=1)
        idx = np.flatnonzero(m)
        return int(idx[0]) if idx.size else -1

    def _k_embed(self, key: bytes) -> np.ndarray:
        return self.Wqk @ T.embed_text(key, self.d)

    def _s_embed_text(self, key: bytes, value: bytes) -> np.ndarray:
        txt = key.decode("utf-8", "replace") + " " + value[:256].decode("utf-8", "replace")
        return self.Wv @ T.embed_text(txt, self.d)

    # -- ops
    def set(self, key: bytes, value: bytes) -> dict:
        self._check_key(key)
        if len(value) > self.VB:
            raise CommandError(f"value must be <= {self.VB} bytes")
        slot = self._find(key)
        created = slot < 0
        if created:
            free = np.flatnonzero(~self.active)
            if not free.size:
                raise CommandError("memory full")
            slot = int(free[0])
        self.K_mem[slot] = self._k_embed(key)
        self.S_mem[slot] = self._s_embed_text(key, value)
        self.V_mem[slot] = 0
        if value:
            self.V_mem[slot, : len(value)] = np.frombuffer(value, np.uint8).astype(np.float32) / 255.0
        self.K_bytes[slot] = self._key_row(key)
        self.K_len[slot], self.V_len[slot], self.active[slot] = len(key), len(value), True
        return {"slot": slot, "created": created, "bytes": len(value)}

    def _value_at(self, slot: int) -> bytes:
        n = int(self.V_len[slot])
        return np.rint(self.V_mem[slot, :n] * 255.0).astype(np.uint8).tobytes()

    def get(self, key: bytes) -> dict:
        slot = self._find(key)
        if slot < 0:
            return {"found": False}
        return {"found": True, "slot": slot, "value": self._value_at(slot)}

    def delete(self, key: bytes) -> dict:
        slot = self._find(key)
        if slot < 0:
            return {"deleted": False}
        for a in (self.K_mem, self.S_mem, self.V_mem, self.K_bytes):
            a[slot] = 0
        self.K_len[slot] = self.V_len[slot] = 0
        self.active[slot] = False
        return {"deleted": True, "slot": slot}

    def keys(self, prefix: bytes = b"") -> list[bytes]:
        out = []
        for s in np.flatnonzero(self.active):
            k = self.K_bytes[s, : self.K_len[s]].tobytes()
            if k.startswith(prefix):
                out.append(k)
        return sorted(out)

    def query(self, text: bytes, k: int = 3) -> dict:
        """Scaled dot-product attention of the query over all active slots.

        q = Wqk e(text);  score_i = max(K_i . q, S_i . (Wv e(text)))   (cosines, all vectors unit norm)
        weights = softmax(beta * score) over active slots;  returns the top-k slots by score.
        """
        k = max(1, min(int(k), 16))
        if not self.active.any():
            return {"matches": [], "attended": 0}
        e = T.embed_text(text, self.d)
        sk = self.K_mem @ (self.Wqk @ e)
        ss = self.S_mem @ (self.Wv @ e)
        score = np.maximum(sk, ss)
        logits = np.where(self.active, self.beta * score, -np.inf)
        w = _softmax(logits)
        order = np.argsort(-np.where(self.active, score, -np.inf), kind="stable")[: min(k, self.used)]
        matches = []
        for s in order:
            val = self._value_at(int(s))
            matches.append({"slot": int(s), "key": self.K_bytes[s, : self.K_len[s]].tobytes(), "score": float(score[s]),
                            "key_sim": float(sk[s]), "content_sim": float(ss[s]), "weight": float(w[s]), "value": val})
        return {"matches": matches, "attended": self.used}

    def bulk_load(self, keys: list[bytes], values: list[bytes]) -> None:
        """Fast loader for benchmarks: assumes unique keys and enough free slots."""
        free = np.flatnonzero(~self.active)[: len(keys)]
        if len(free) < len(keys):
            raise CommandError("memory full")
        for slot, k, v in zip(free, keys, values):
            self.K_mem[slot] = self._k_embed(k)
            self.S_mem[slot] = self._s_embed_text(k, v)
            if v:
                self.V_mem[slot, : len(v)] = np.frombuffer(v, np.uint8).astype(np.float32) / 255.0
            self.K_bytes[slot] = self._key_row(k)
            self.K_len[slot], self.V_len[slot], self.active[slot] = len(k), len(v), True


# --------------------------------------------------------------------------------------------- classifier
POS_LABELS = {b"1", b"alert", b"bad", b"deny", b"anomaly", b"true", b"block"}
NEG_LABELS = {b"0", b"ok", b"good", b"allow", b"normal", b"false", b"pass"}


class PolicyClassifier:
    """Tiny online-trainable MLP: p(alert) = sigmoid(W2 tanh(W1 x + b1) + b2), x = embedded text. Trained by SGD."""

    def __init__(self, hidden: int = 32, d: int = T.D_MODEL):
        self.W1 = T.seeded_unit_rows("ai-system/clf/W1", hidden, d)
        self.b1 = np.zeros(hidden, np.float32)
        self.W2 = (T.seeded_unit_rows("ai-system/clf/W2", 1, hidden) * 0.1).astype(np.float32)
        self.b2 = np.zeros(1, np.float32)

    def tensors(self) -> dict[str, np.ndarray]:
        return {"clf_W1": self.W1, "clf_b1": self.b1, "clf_W2": self.W2, "clf_b2": self.b2}

    def load(self, t: dict[str, np.ndarray]) -> None:
        for name, attr in (("clf_W1", "W1"), ("clf_b1", "b1"), ("clf_W2", "W2"), ("clf_b2", "b2")):
            cur = getattr(self, attr)
            if t[name].shape != cur.shape or t[name].dtype != cur.dtype:
                raise ValueError(f"tensor {name}: shape/dtype mismatch")
            setattr(self, attr, np.ascontiguousarray(t[name]).copy())

    def prob(self, x: np.ndarray) -> float:
        h = np.tanh(self.W1 @ x + self.b1)
        return float(_sigmoid(self.W2[0] @ h + self.b2[0]))

    def _loss(self, X, y) -> float:
        eps = 1e-7
        ps = np.array([self.prob(x) for x in X])
        return float(-np.mean(y * np.log(ps + eps) + (1 - y) * np.log(1 - ps + eps)))

    def sgd_step(self, x: np.ndarray, y: float, lr: float) -> None:
        h = np.tanh(self.W1 @ x + self.b1)
        p = _sigmoid(self.W2[0] @ h + self.b2[0])
        dz = np.float32(p - y)
        dpre = (dz * self.W2[0]) * (1.0 - h * h)
        self.W2 = (self.W2 - lr * dz * h[None, :]).astype(np.float32)
        self.b2 = (self.b2 - lr * dz).astype(np.float32)
        self.W1 = (self.W1 - lr * np.outer(dpre, x)).astype(np.float32)
        self.b1 = (self.b1 - lr * dpre).astype(np.float32)

    def train(self, samples: list[tuple[float, str | bytes]], epochs: int = 30, lr: float = 0.5) -> dict:
        X = [T.embed_text(t) for _, t in samples]
        y = np.array([s[0] for s in samples], dtype=np.float64)
        before = self._loss(X, y)
        steps = 0
        for _ in range(epochs):
            for x, yy in zip(X, y):
                self.sgd_step(x, float(yy), lr)
                steps += 1
        return {"loss_before": before, "loss_after": self._loss(X, y), "steps": steps}

    def infer(self, text: str | bytes, threshold: float = 0.5) -> dict:
        p = self.prob(T.embed_text(text))
        return {"p_alert": p, "label": "alert" if p >= threshold else "ok", "decision": "deny" if p >= threshold else "allow"}


# --------------------------------------------------------------------------------------------- ALU
def _vec(arg: bytes) -> np.ndarray:
    try:
        v = np.array([float(x) for x in arg.decode().replace(" ", ",").split(",") if x != ""], dtype=np.float64)
    except Exception:
        raise CommandError("vectors are comma-separated numbers") from None
    if v.size == 0 or v.size > 1024 or not np.all(np.isfinite(v)):
        raise CommandError("vector must have 1..1024 finite numbers")
    return v


def simhash64(text: bytes) -> str:
    e = T.embed_text(text)
    bits = (e[:64] > 0).astype(np.uint64)
    return format(int((bits << np.arange(64, dtype=np.uint64)).sum()), "016x")


class NeuralALU:
    """Deterministic tensor ops evaluated as forward passes; no eval()/exec(), no I/O."""

    OPS = ("add", "sub", "mul", "dot", "norm", "softmax", "hash")

    def run(self, op: str, args: list[bytes]) -> dict:
        if op in ("add", "sub", "mul"):
            if len(args) != 2:
                raise CommandError(f"{op} needs 2 vectors")
            a, b = _vec(args[0]), _vec(args[1])
            if a.size != b.size and 1 not in (a.size, b.size):
                raise CommandError("shape mismatch")
            r = {"add": a + b, "sub": a - b, "mul": a * b}[op]
            return {"op": op, "result": r.tolist()}
        if op == "dot":
            if len(args) != 2:
                raise CommandError("dot needs 2 vectors")
            a, b = _vec(args[0]), _vec(args[1])
            if a.size != b.size:
                raise CommandError("shape mismatch")
            return {"op": op, "result": float(a @ b)}
        if op == "norm":
            if len(args) != 1:
                raise CommandError("norm needs 1 vector")
            return {"op": op, "result": float(np.linalg.norm(_vec(args[0])))}
        if op == "softmax":
            if len(args) != 1:
                raise CommandError("softmax needs 1 vector")
            return {"op": op, "result": _softmax(_vec(args[0])).tolist()}
        if op == "hash":
            data = b"\x00".join(args)
            return {"op": op, "sha256": hashlib.sha256(data).hexdigest(), "simhash64": simhash64(data)}
        raise CommandError(f"unknown ALU op {op!r}; ops: {', '.join(self.OPS + ('snapshot',))}")


# --------------------------------------------------------------------------------------------- core
DEFAULT_CONFIG = {"d_model": T.D_MODEL, "capacity": 256, "key_bytes": 64, "val_bytes": 512, "hidden": 32,
                  "route_threshold": 0.75, "train_epochs": 30, "train_lr": 0.5, "attn_beta": 16.0}

_ROUTER_CACHE: dict[str, NeuralRouter] = {}


def b64(b: bytes) -> str:
    return base64.b64encode(b).decode()


def _text(b: bytes):
    try:
        return b.decode("utf-8")
    except UnicodeDecodeError:
        return None


class NeuralCore:
    def __init__(self, config: dict | None = None, compile_router: bool = True):
        self.config = dict(DEFAULT_CONFIG)
        self.config.update(config or {})
        c = self.config
        if compile_router:
            thr = float(c["route_threshold"])
            if "r" not in _ROUTER_CACHE:
                _ROUTER_CACHE["r"] = NeuralRouter.compile(thr)
            r = _ROUTER_CACHE["r"]
            self.router = NeuralRouter(r.W_route.copy(), r.b_route.copy(), thr)
        else:
            self.router = NeuralRouter(np.zeros((UNKNOWN + 1, c["d_model"]), np.float32), np.zeros(UNKNOWN + 1, np.float32), c["route_threshold"])
        self.memory = AttentionMemory(c["capacity"], c["key_bytes"], c["val_bytes"], c["d_model"], c["attn_beta"])
        self.clf = PolicyClassifier(c["hidden"], c["d_model"])
        self.alu = NeuralALU()
        self.train_steps = 0

    def tensors(self) -> dict[str, np.ndarray]:
        t = {}
        t.update(self.router.tensors())
        t.update(self.memory.tensors())
        t.update(self.clf.tensors())
        return t

    def load_tensors(self, t: dict[str, np.ndarray]) -> None:
        exp = set(self.tensors())
        if set(t) != exp:
            raise ValueError(f"tensor set mismatch: {sorted(set(t) ^ exp)}")
        for name, cur in self.router.tensors().items():
            if t[name].shape != cur.shape or t[name].dtype != cur.dtype:
                raise ValueError(f"tensor {name}: shape/dtype mismatch")
        self.router.W_route = np.ascontiguousarray(t["W_route"]).copy()
        self.router.b_route = np.ascontiguousarray(t["b_route"]).copy()
        self.memory.load(t)
        self.clf.load(t)

    def tensor_digest(self) -> str:
        return sha256_arrays(self.tensors())

    # -- dispatch of state ops (PING/STATUS/CHECKPOINT live in the node: they need telemetry / identity)
    def execute(self, op: str, args: list[bytes]) -> dict:
        m = self.memory
        if op == "SET":
            if len(args) != 2:
                raise CommandError("SET key value")
            return m.set(args[0], args[1])
        if op == "GET":
            if len(args) != 1:
                raise CommandError("GET key")
            r = m.get(args[0])
            if r["found"]:
                v = r.pop("value")
                r.update(value_b64=b64(v), value_text=_text(v))
            return r
        if op == "DEL":
            if len(args) != 1:
                raise CommandError("DEL key")
            return m.delete(args[0])
        if op == "LIST":
            ks = m.keys(args[0] if args else b"")
            return {"count": len(ks), "keys": [_text(k) if _text(k) is not None else b64(k) for k in ks]}
        if op == "QUERY":
            if not 1 <= len(args) <= 2:
                raise CommandError("QUERY text [k]")
            k = int(args[1]) if len(args) == 2 and args[1].isdigit() else 3
            r = m.query(args[0], k)
            for x in r["matches"]:
                v, key = x.pop("value"), x.pop("key")
                x.update(key=_text(key) if _text(key) is not None else b64(key), value_b64=b64(v), value_text=_text(v))
            return r
        if op == "EVAL":
            if not args:
                raise CommandError("EVAL op args...")
            name = args[0].decode("utf-8", "replace").lower()
            if name == "snapshot":
                return {"op": "snapshot", "tensor_digest": self.tensor_digest(), "slots_used": m.used, "train_steps": self.train_steps}
            return self.alu.run(name, args[1:])
        if op == "TRAIN":
            if len(args) < 2 or len(args) % 2:
                raise CommandError("TRAIN label text [label text ...]")
            samples = []
            for i in range(0, len(args), 2):
                lab = args[i].lower()
                if lab in POS_LABELS:
                    samples.append((1.0, args[i + 1]))
                elif lab in NEG_LABELS:
                    samples.append((0.0, args[i + 1]))
                else:
                    raise CommandError(f"unknown label {args[i]!r} (use 1/0, alert/ok)")
            r = self.clf.train(samples, int(self.config["train_epochs"]), float(self.config["train_lr"]))
            self.train_steps += r["steps"]
            r["train_steps_total"] = self.train_steps
            return r
        if op == "INFER":
            if len(args) != 1:
                raise CommandError("INFER text")
            return self.clf.infer(args[0])
        raise CommandError(f"opcode {op} is not a core op")
