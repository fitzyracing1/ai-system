"""python3 -m ai_system <command>

  keygen --out FILE [--name N]            new Ed25519 identity (peer or node)
  init --dir D [--name N] [--capacity N] [--val-bytes N]
                                          create a node dir: identity.json + state.aisys (signed checkpoint)
  trust --dir D --peer FILE               add a peer's public key to the node's trust table
  call --dir D --key FILE VERB [ARG...]   run any command through the signed frame -> forward pass -> signed response
  train --dir D --key FILE LABEL TEXT [LABEL TEXT ...]
  infer --dir D --key FILE TEXT
  query --dir D --key FILE TEXT [K]
  checkpoint --dir D [--out FILE]         write the node's signed .aisys
  verify-checkpoint FILE [--dir D | --pubkey HEX]
  demo [--artifacts DIR]   bench [--quick]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import checkpoint, protocol as P
from .runtime import AISystemNode

ROOT = Path(__file__).resolve().parent.parent


def _load_node(d: str) -> AISystemNode:
    d = Path(d)
    ident = P.Identity.load(d / "identity.json")
    return AISystemNode.load(d / "state.aisys", ident, checkpoint_dir=d / "checkpoints")


def _exchange(node: AISystemNode, key_path: str, verb: str, args: list[str]) -> dict:
    ident = P.Identity.load(key_path)
    client = P.Client(ident, node.identity.public)
    resp = node.handle(client.command(verb, *args))
    ident.save(key_path)  # persist the client's sequence counter
    if resp is None:
        raise SystemExit("node dropped the frame (peer not trusted? run: trust --dir D --peer KEY)")
    return client.open(resp)


def _run(d: str, key: str, verb: str, args: list[str]) -> int:
    node = _load_node(d)
    out = _exchange(node, key, verb, args)
    node.save(Path(d) / "state.aisys")
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0 if out.get("ok") else 2


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ai_system", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("keygen"); s.add_argument("--out", required=True); s.add_argument("--name", default="")
    s = sub.add_parser("init"); s.add_argument("--dir", required=True); s.add_argument("--name", default="node")
    s.add_argument("--capacity", type=int, default=256); s.add_argument("--val-bytes", type=int, default=512)
    s = sub.add_parser("trust"); s.add_argument("--dir", required=True); s.add_argument("--peer", required=True)
    s = sub.add_parser("call"); s.add_argument("--dir", required=True); s.add_argument("--key", required=True)
    s.add_argument("verb"); s.add_argument("args", nargs="*")
    s = sub.add_parser("train"); s.add_argument("--dir", required=True); s.add_argument("--key", required=True); s.add_argument("args", nargs="+")
    s = sub.add_parser("infer"); s.add_argument("--dir", required=True); s.add_argument("--key", required=True); s.add_argument("text")
    s = sub.add_parser("query"); s.add_argument("--dir", required=True); s.add_argument("--key", required=True)
    s.add_argument("text"); s.add_argument("k", nargs="?")
    s = sub.add_parser("checkpoint"); s.add_argument("--dir", required=True); s.add_argument("--out")
    s = sub.add_parser("verify-checkpoint"); s.add_argument("file"); s.add_argument("--dir"); s.add_argument("--pubkey")
    s = sub.add_parser("demo"); s.add_argument("--artifacts", default=str(ROOT / "artifacts"))
    s = sub.add_parser("bench"); s.add_argument("--quick", action="store_true"); s.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)

    if a.cmd == "keygen":
        ident = P.Identity.generate(a.name)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        ident.save(a.out)
        print(f"wrote {a.out}  node_id={ident.node_id:016x}  public={ident.public.hex()}")
        return 0
    if a.cmd == "init":
        d = Path(a.dir)
        d.mkdir(parents=True, exist_ok=True)
        if (d / "identity.json").exists():
            raise SystemExit(f"{d} already initialised")
        ident = P.Identity.generate(a.name)
        ident.save(d / "identity.json")
        node = AISystemNode(ident, {"capacity": a.capacity, "val_bytes": a.val_bytes}, checkpoint_dir=d / "checkpoints")
        node.save(d / "state.aisys")
        print(f"node {a.name} node_id={ident.node_id:016x} public={ident.public.hex()}\nstate: {d / 'state.aisys'}")
        return 0
    if a.cmd == "trust":
        node = _load_node(a.dir)
        peer = P.Identity.load(a.peer)
        nid = node.trust(peer.public, peer.name)
        node.save(Path(a.dir) / "state.aisys")
        print(f"trusted {peer.name or 'peer'} node_id={nid:016x}")
        return 0
    if a.cmd == "call":
        return _run(a.dir, a.key, a.verb, a.args)
    if a.cmd == "train":
        return _run(a.dir, a.key, "TRAIN", a.args)
    if a.cmd == "infer":
        return _run(a.dir, a.key, "INFER", [a.text])
    if a.cmd == "query":
        return _run(a.dir, a.key, "QUERY", [a.text] + ([a.k] if a.k else []))
    if a.cmd == "checkpoint":
        node = _load_node(a.dir)
        out = Path(a.out) if a.out else Path(a.dir) / "checkpoints" / "manual.aisys"
        out.parent.mkdir(parents=True, exist_ok=True)
        m = node.save(out)
        print(f"wrote {out}\nstate_digest={m['state_digest']}\nnpz_sha256={m['npz_sha256']}")
        return 0
    if a.cmd == "verify-checkpoint":
        signer = None
        if a.dir:
            signer = P.Identity.load(Path(a.dir) / "identity.json").public
        elif a.pubkey:
            signer = bytes.fromhex(a.pubkey)
        try:
            m = checkpoint.verify(a.file, signer)
        except checkpoint.CheckpointError as e:
            print(f"INVALID: {e}")
            return 1
        pin = "pinned signer matched" if signer else "signer NOT pinned (self-signed only; pass --dir or --pubkey)"
        print(f"VALID: {len(m['tensors'])} tensors, state_digest={m['state_digest']}\nsigner={m['signer']}  ({pin})")
        return 0
    if a.cmd == "demo":
        from .demo import run_demo
        run_demo(Path(a.artifacts))
        return 0
    if a.cmd == "bench":
        from .bench import run_bench
        run_bench(quick=a.quick, as_json=a.json)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
