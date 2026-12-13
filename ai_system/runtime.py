"""AISystemNode: verifies signed frames, runs them through the neural core, answers with signed frames."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from . import checkpoint, protocol as P
from .model import CommandError, NeuralCore, DEFAULT_CONFIG

TELEMETRY_KEYS = ("forward_passes", "router_confidence", "mem_slots_used", "train_steps", "bad_sig", "untrusted",
                  "replay", "low_confidence", "malformed", "misaddressed", "errors", "frames_ok")
_SAFE_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
GENESIS = hashlib.sha256(b"ai-system/state-chain/genesis").hexdigest()


class AISystemNode:
    def __init__(self, identity: P.Identity, config: dict | None = None, checkpoint_dir=None, core: NeuralCore | None = None):
        self.identity = identity
        self.core = core or NeuralCore(config)
        self.peers: dict[int, dict] = {}  # node_id -> {name, public(hex), last_seq}
        self.tele: dict = {k: 0 for k in TELEMETRY_KEYS}
        self.tele["router_confidence"] = 0.0
        self.tx_seq = 0
        self.state_chain = GENESIS
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None

    # ------------------------------------------------------------------ trust / telemetry
    def trust(self, public: bytes, name: str = "") -> int:
        nid = P.node_id_of(public)
        self.peers.setdefault(nid, {"name": name, "public": public.hex(), "last_seq": 0})
        return nid

    def telemetry(self) -> dict:
        self.tele["mem_slots_used"] = self.core.memory.used
        self.tele["train_steps"] = self.core.train_steps
        return dict(self.tele)

    def state_digest(self) -> str:
        return self.core.tensor_digest()

    # ------------------------------------------------------------------ frame handling
    def handle(self, frame: bytes) -> bytes | None:
        """Returns a signed response frame, or None when the frame is dropped (malformed/untrusted/bad_sig/replay)."""
        try:
            f = P.parse_frame(frame)
            if f.kind != P.KIND_CMD:
                raise P.FormatError("not a command")
            if f.dst != self.identity.node_id:
                raise P.MisaddressedError("not for this node")
            peer = self.peers.get(f.src)
            if peer is None:
                raise P.UntrustedError("unknown sender")
            if not P.verify_sig(bytes.fromhex(peer["public"]), f.signed, f.sig):
                raise P.SignatureError("bad signature")
            if f.seq <= peer["last_seq"]:
                raise P.ReplayError("seq not increasing")
            verb, args = P.decode_command(f.payload)
        except P.ProtocolError as e:
            self.tele[e.counter] += 1
            return None
        peer["last_seq"] = f.seq  # authentic + fresh: consume the sequence number
        body = self._forward(verb, args)
        return self._respond(f, body)

    def _forward(self, verb: str, args: list[bytes]) -> dict:
        route = self.core.router.route(verb)  # forward pass #1: the neural opcode router
        self.tele["forward_passes"] += 1
        self.tele["router_confidence"] = round(route.confidence, 6)
        if not route.accepted:
            self.tele["low_confidence"] += 1
            return {"ok": False, "status": "rejected", "error": "low_confidence", "conf": round(route.confidence, 6)}
        op = route.opcode
        try:
            if op == "PING":
                result = {"pong": True, "node": f"{self.identity.node_id:016x}"}
            elif op == "STATUS":
                result = self._status()
            elif op == "CHECKPOINT":
                result = self._checkpoint(args)
            else:
                result = self.core.execute(op, args)
                if op in ("QUERY", "INFER"):
                    self.tele["forward_passes"] += 1
                if op == "TRAIN":
                    self.tele["forward_passes"] += result["steps"]
                if op in ("SET", "DEL", "TRAIN"):
                    self._advance_chain(op, args, result)
        except CommandError as e:
            self.tele["errors"] += 1
            return {"ok": False, "status": "error", "op": op, "error": str(e), "conf": round(route.confidence, 6)}
        self.tele["frames_ok"] += 1
        return {"ok": True, "status": "ok", "op": op, "conf": round(route.confidence, 6), "result": result}

    def _advance_chain(self, op: str, args: list[bytes], result: dict) -> None:
        h = hashlib.sha256(bytes.fromhex(self.state_chain))
        h.update(op.encode() + b"\x00")
        for a in args:
            h.update(hashlib.sha256(a).digest())
        h.update(json.dumps(result, sort_keys=True, default=str).encode())
        self.state_chain = h.hexdigest()

    def _status(self) -> dict:
        return {"node": f"{self.identity.node_id:016x}", "name": self.identity.name, "capacity": self.core.memory.capacity,
                "peers": len(self.peers), "state_chain": self.state_chain, "tensor_digest": self.state_digest(),
                "telemetry": self.telemetry(), "config": self.core.config}

    def _checkpoint(self, args: list[bytes]) -> dict:
        if self.checkpoint_dir is None:
            raise CommandError("node has no checkpoint directory")
        name = args[0].decode("utf-8", "replace") if args else "node"
        if not _SAFE_NAME.match(name):
            raise CommandError("checkpoint name must match [A-Za-z0-9_.-]{1,64}")
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        path = self.checkpoint_dir / (name + ".aisys")
        m = self.save(path)
        return {"path": str(path), "state_digest": m["state_digest"], "npz_sha256": m["npz_sha256"]}

    def _respond(self, req: P.Frame, body: dict) -> bytes:
        body["t"] = {k: self.telemetry()[k] for k in ("forward_passes", "router_confidence", "mem_slots_used", "train_steps")}
        body["sh"] = self.state_chain[:16]
        self.tx_seq += 1
        return P.build_frame(self.identity, P.KIND_RESP, req.src, self.tx_seq, json.dumps(body, sort_keys=True).encode(), ref=req.seq)

    # ------------------------------------------------------------------ persistence
    def _meta(self) -> dict:
        return {"node_name": self.identity.name, "node_public": self.identity.public.hex(), "config": self.core.config,
                "peers": {f"{k:016x}": v for k, v in self.peers.items()}, "telemetry": self.telemetry(),
                "tx_seq": self.tx_seq, "state_chain": self.state_chain, "train_steps": self.core.train_steps}

    def save(self, path) -> dict:
        return checkpoint.save(path, self.core.tensors(), self._meta(), self.identity)

    @classmethod
    def load(cls, path, identity: P.Identity, checkpoint_dir=None) -> "AISystemNode":
        """Restore a node; the checkpoint must be signed by this node's own key."""
        tensors, meta, manifest = checkpoint.load(path, expected_signer=identity.public)
        cfg = dict(DEFAULT_CONFIG); cfg.update(meta["config"])
        core = NeuralCore(cfg, compile_router=False)
        try:
            core.load_tensors(tensors)
        except ValueError as e:
            raise checkpoint.CheckpointError(str(e)) from None
        core.train_steps = int(meta["train_steps"])
        node = cls(identity, cfg, checkpoint_dir, core=core)
        node.peers = {int(k, 16): dict(v) for k, v in meta["peers"].items()}
        node.tele.update(meta["telemetry"])
        node.tx_seq = int(meta["tx_seq"])
        node.state_chain = meta["state_chain"]
        return node
