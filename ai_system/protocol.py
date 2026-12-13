"""Signed tensor-frame protocol.

    header   38 B  >B version >B kind >Q src >Q dst >Q seq >Q ref >I payload_len
    payload  payload_len B   (command: verb NUL nargs(u8) {len(u32) bytes}* ;  response: JSON)
    sig      64 B  Ed25519 over DOMAIN || header || payload
    crc32     4 B  over header || payload || sig

src/dst are 8-byte node ids (first 8 bytes of sha256(public key)); the signature binds both, so a captured
frame cannot be re-addressed.  Receivers keep the highest accepted seq per sender; anything <= it is a replay.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import zlib
from dataclasses import dataclass

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

VERSION = 1
DOMAIN = b"aisys/1\x00"
HEADER_FMT = ">BBQQQQI"
HEADER_LEN = struct.calcsize(HEADER_FMT)
SIG_LEN, CRC_LEN = 64, 4
MAX_PAYLOAD = 16 * 1024
KIND_CMD, KIND_RESP = 1, 2


class ProtocolError(Exception):
    counter = "malformed"


class FormatError(ProtocolError):
    counter = "malformed"


class UntrustedError(ProtocolError):
    counter = "untrusted"


class SignatureError(ProtocolError):
    counter = "bad_sig"


class ReplayError(ProtocolError):
    counter = "replay"


class MisaddressedError(ProtocolError):
    counter = "misaddressed"


def node_id_of(public: bytes) -> int:
    return int.from_bytes(hashlib.sha256(public).digest()[:8], "big")


class Identity:
    def __init__(self, seed: bytes, name: str = "", seq: int = 0):
        if len(seed) != 32:
            raise ValueError("seed must be 32 bytes")
        self.seed, self.name, self.seq = seed, name, seq
        self._sk = Ed25519PrivateKey.from_private_bytes(seed)
        self.public = self._sk.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        self.node_id = node_id_of(self.public)

    @classmethod
    def generate(cls, name: str = "") -> "Identity":
        return cls(os.urandom(32), name)

    @classmethod
    def from_label(cls, label: str) -> "Identity":
        """Deterministic identity (tests/demo only)."""
        return cls(hashlib.sha256(b"ai-system/test-identity/" + label.encode()).digest(), label)

    def sign(self, msg: bytes) -> bytes:
        return self._sk.sign(msg)

    def save(self, path) -> None:
        d = {"name": self.name, "private": self.seed.hex(), "public": self.public.hex(), "node_id": f"{self.node_id:016x}", "seq": self.seq}
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(d, f, indent=1)

    @classmethod
    def load(cls, path) -> "Identity":
        with open(path) as f:
            d = json.load(f)
        return cls(bytes.fromhex(d["private"]), d.get("name", ""), int(d.get("seq", 0)))


def verify_sig(public: bytes, msg: bytes, sig: bytes) -> bool:
    try:
        Ed25519PublicKey.from_public_bytes(public).verify(sig, msg)
        return True
    except (InvalidSignature, ValueError):
        return False


@dataclass
class Frame:
    version: int
    kind: int
    src: int
    dst: int
    seq: int
    ref: int
    payload: bytes
    sig: bytes
    signed: bytes  # exactly the bytes covered by the signature


def build_frame(ident: Identity, kind: int, dst: int, seq: int, payload: bytes, ref: int = 0) -> bytes:
    if len(payload) > MAX_PAYLOAD:
        raise ValueError("payload too large")
    header = struct.pack(HEADER_FMT, VERSION, kind, ident.node_id, dst, seq, ref, len(payload))
    sig = ident.sign(DOMAIN + header + payload)
    body = header + payload + sig
    return body + struct.pack(">I", zlib.crc32(body))


def parse_frame(data: bytes) -> Frame:
    """Structure + CRC check only (no trust decisions)."""
    if len(data) < HEADER_LEN + SIG_LEN + CRC_LEN:
        raise FormatError("short frame")
    body, crc = data[:-CRC_LEN], struct.unpack(">I", data[-CRC_LEN:])[0]
    if zlib.crc32(body) != crc:
        raise FormatError("crc mismatch")
    ver, kind, src, dst, seq, ref, n = struct.unpack(HEADER_FMT, body[:HEADER_LEN])
    if ver != VERSION or kind not in (KIND_CMD, KIND_RESP):
        raise FormatError("bad version/kind")
    if n > MAX_PAYLOAD or len(body) != HEADER_LEN + n + SIG_LEN:
        raise FormatError("bad length")
    payload = body[HEADER_LEN : HEADER_LEN + n]
    return Frame(ver, kind, src, dst, seq, ref, payload, body[-SIG_LEN:], DOMAIN + body[:HEADER_LEN] + payload)


def _b(x) -> bytes:
    return x.encode("utf-8") if isinstance(x, str) else bytes(x)


def encode_command(verb: str, args=()) -> bytes:
    v = verb.encode("utf-8")
    if b"\x00" in v:
        raise ValueError("NUL in verb")
    if len(args) > 255:
        raise ValueError("too many args")
    out = [v, b"\x00", bytes([len(args)])]
    for a in args:
        a = _b(a)
        out.append(struct.pack(">I", len(a)))
        out.append(a)
    return b"".join(out)


def decode_command(payload: bytes) -> tuple[str, list[bytes]]:
    try:
        i = payload.index(b"\x00")
        verb = payload[:i].decode("utf-8")
        n = payload[i + 1]
        pos, args = i + 2, []
        for _ in range(n):
            (ln,) = struct.unpack(">I", payload[pos : pos + 4])
            if pos + 4 + ln > len(payload):
                raise ValueError
            args.append(payload[pos + 4 : pos + 4 + ln])
            pos += 4 + ln
        if pos != len(payload):
            raise ValueError
        return verb, args
    except (ValueError, IndexError, struct.error, UnicodeDecodeError):
        raise FormatError("bad command encoding") from None


class Client:
    """A peer: builds signed command frames and verifies signed responses from one node."""

    def __init__(self, ident: Identity, node_public: bytes):
        self.ident, self.node_public = ident, node_public
        self.node_id = node_id_of(node_public)
        self.last_resp_seq = 0
        self.last_request_seq = 0

    def command(self, verb: str, *args) -> bytes:
        self.ident.seq += 1
        self.last_request_seq = self.ident.seq
        return build_frame(self.ident, KIND_CMD, self.node_id, self.ident.seq, encode_command(verb, args))

    def open(self, frame: bytes) -> dict:
        f = parse_frame(frame)
        if f.kind != KIND_RESP or f.src != self.node_id or f.dst != self.ident.node_id:
            raise FormatError("not a response for this client")
        if not verify_sig(self.node_public, f.signed, f.sig):
            raise SignatureError("bad response signature")
        if f.seq <= self.last_resp_seq:
            raise ReplayError("replayed response")
        if f.ref != self.last_request_seq:
            raise FormatError("response does not match the last request")
        self.last_resp_seq = f.seq
        return json.loads(f.payload)
