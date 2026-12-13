""".aisys: a tamper-evident, signed snapshot of the whole live system.

A .aisys file is a zip with exactly two members:

    tensors.npz     every weight / memory tensor (np.savez, no pickle)
    manifest.json   {"manifest": {...}, "signature": hex}

The manifest lists, for every tensor, dtype / shape / sha256 of its bytes, plus sha256 of tensors.npz, the
signer's public key, the aggregate state digest and the non-tensor state (peer trust table, replay sequence
numbers, telemetry, state-chain hash, config).  The Ed25519 signature covers the canonical JSON of the
manifest.  Loading checks: signature, pinned signer (if given), npz hash, tensor-set equality, and per-tensor
hash; any mismatch raises CheckpointError and nothing is returned.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import time
import zipfile

import numpy as np

from .model import sha256_arrays
from .protocol import Identity, verify_sig

FORMAT = "aisys/1"
MAX_BYTES = 1 << 30


class CheckpointError(Exception):
    pass


def _canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def _tensor_hash(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def save(path, tensors: dict[str, np.ndarray], meta: dict, identity: Identity) -> dict:
    buf = io.BytesIO()
    np.savez(buf, **{k: np.ascontiguousarray(v) for k, v in tensors.items()})
    blob = buf.getvalue()
    manifest = {
        "format": FORMAT,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "signer": identity.public.hex(),
        "npz_sha256": hashlib.sha256(blob).hexdigest(),
        "state_digest": sha256_arrays(tensors),
        "tensors": {k: {"dtype": str(v.dtype), "shape": list(v.shape), "sha256": _tensor_hash(v)} for k, v in sorted(tensors.items())},
        "meta": meta,
    }
    sig = identity.sign(b"aisys-manifest/1\x00" + _canon(manifest))
    doc = json.dumps({"manifest": manifest, "signature": sig.hex()}, indent=1, sort_keys=True).encode()
    tmp = f"{path}.tmp{os.getpid()}"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
        z.writestr("manifest.json", doc)
        z.writestr("tensors.npz", blob)
    os.replace(tmp, path)
    return manifest


def load(path, expected_signer: bytes | None = None) -> tuple[dict[str, np.ndarray], dict, dict]:
    """Verify and load. Returns (tensors, meta, manifest)."""
    try:
        with zipfile.ZipFile(path) as z:
            names = sorted(i.filename for i in z.infolist())
            if names != ["manifest.json", "tensors.npz"]:
                raise CheckpointError(f"unexpected members {names}")
            if sum(i.file_size for i in z.infolist()) > MAX_BYTES:
                raise CheckpointError("checkpoint too large")
            doc = json.loads(z.read("manifest.json"))
            blob = z.read("tensors.npz")
    except (zipfile.BadZipFile, json.JSONDecodeError, KeyError, OSError, UnicodeDecodeError) as e:
        raise CheckpointError(f"unreadable checkpoint: {e}") from None
    try:
        manifest, sig = doc["manifest"], bytes.fromhex(doc["signature"])
        signer = bytes.fromhex(manifest["signer"])
        if manifest["format"] != FORMAT:
            raise CheckpointError("unsupported format")
    except (KeyError, TypeError, ValueError):
        raise CheckpointError("malformed manifest") from None
    if not verify_sig(signer, b"aisys-manifest/1\x00" + _canon(manifest), sig):
        raise CheckpointError("manifest signature invalid")
    if expected_signer is not None and signer != expected_signer:
        raise CheckpointError("checkpoint signed by an unexpected key")
    if hashlib.sha256(blob).hexdigest() != manifest["npz_sha256"]:
        raise CheckpointError("tensors.npz hash mismatch (weights tampered)")
    try:
        with np.load(io.BytesIO(blob), allow_pickle=False) as z:
            tensors = {k: z[k] for k in z.files}
    except Exception as e:
        raise CheckpointError(f"cannot read tensors: {e}") from None
    if set(tensors) != set(manifest["tensors"]):
        raise CheckpointError("tensor set differs from manifest")
    for k, spec in manifest["tensors"].items():
        a = tensors[k]
        if str(a.dtype) != spec["dtype"] or list(a.shape) != spec["shape"] or _tensor_hash(a) != spec["sha256"]:
            raise CheckpointError(f"tensor {k} does not match its manifest hash")
    if sha256_arrays(tensors) != manifest["state_digest"]:
        raise CheckpointError("state digest mismatch")
    return tensors, manifest["meta"], manifest


def verify(path, expected_signer: bytes | None = None) -> dict:
    _, _, manifest = load(path, expected_signer)
    return manifest
