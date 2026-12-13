"""End-to-end demo: python3 -m ai_system demo"""
from __future__ import annotations

import io
import json
import struct
import zipfile
import zlib
from pathlib import Path

import numpy as np

from . import checkpoint, protocol as P
from .runtime import AISystemNode

TELEMETRY = [
    ("sensor/cpu", b"cpu temperature 61C fan nominal"),
    ("sensor/disk", b"disk usage 42 percent healthy"),
    ("sensor/net", b"network latency 12ms packet loss 0"),
    ("alerts/last", b"none since boot"),
    ("blob/bytes", bytes(range(256))),  # every byte value: proves SET/GET is lossless for binary
]
TRAIN = [("alert", "cpu temperature critical 98C thermal shutdown imminent"), ("alert", "disk failure smart errors data loss"),
         ("alert", "unauthorized login attempts brute force detected"), ("alert", "memory leak out of memory killer invoked"),
         ("ok", "all systems nominal heartbeat normal"), ("ok", "backup completed successfully no errors"),
         ("ok", "cpu idle temperature normal fans quiet"), ("ok", "scheduled maintenance finished healthy")]
HELD_OUT = [("alert", "critical temperature thermal shutdown"), ("alert", "brute force login attempts detected"),
            ("ok", "nominal heartbeat all healthy"), ("ok", "backup finished with no errors")]


def tamper_tensor(src, dst, name: str) -> None:
    """Copy a .aisys, flipping one value of tensor `name` inside tensors.npz and leaving the manifest untouched."""
    with zipfile.ZipFile(src) as z:
        manifest, blob = z.read("manifest.json"), z.read("tensors.npz")
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        t = {k: z[k].copy() for k in z.files}
    flat = t[name].reshape(-1)
    flat[0] = flat[0] + 1 if flat.dtype != np.bool_ else ~flat[0]
    buf = io.BytesIO()
    np.savez(buf, **t)
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as z:
        z.writestr("manifest.json", manifest)
        z.writestr("tensors.npz", buf.getvalue())


def tamper_manifest(src, dst) -> None:
    with zipfile.ZipFile(src) as z:
        doc, blob = json.loads(z.read("manifest.json")), z.read("tensors.npz")
    doc["manifest"]["meta"]["peers"] = {}  # e.g. an attacker trying to wipe the replay table
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as z:
        z.writestr("manifest.json", json.dumps(doc))
        z.writestr("tensors.npz", blob)


def resign_with(src, dst, attacker: P.Identity) -> None:
    """A fully consistent checkpoint signed by someone else: valid on its own, rejected by the pinned signer check."""
    with zipfile.ZipFile(src) as z:
        doc, blob = json.loads(z.read("manifest.json")), z.read("tensors.npz")
    m = doc["manifest"]
    m["signer"] = attacker.public.hex()
    sig = attacker.sign(b"aisys-manifest/1\x00" + checkpoint._canon(m))
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as z:
        z.writestr("manifest.json", json.dumps({"manifest": m, "signature": sig.hex()}))
        z.writestr("tensors.npz", blob)


def _recrc(frame: bytes) -> bytes:
    body = frame[:-4]
    return body + struct.pack(">I", zlib.crc32(body))


def run_demo(artifacts: Path, verbose: bool = True) -> dict:
    artifacts = Path(artifacts)
    artifacts.mkdir(parents=True, exist_ok=True)
    log: list[dict] = []
    checks: list[str] = []

    def say(msg: str) -> None:
        if verbose:
            print(msg)

    def check(cond: bool, msg: str) -> None:
        assert cond, f"DEMO CHECK FAILED: {msg}"
        checks.append(msg)
        say(f"  PASS  {msg}")

    node_id = P.Identity.from_label("demo-node")
    operator = P.Identity.from_label("demo-operator")
    node = AISystemNode(node_id, {"capacity": 128, "val_bytes": 256}, checkpoint_dir=artifacts)
    node.trust(operator.public, "operator")
    cl = P.Client(operator, node_id.public)

    def call(verb: str, *args) -> dict:
        frame = cl.command(verb, *args)
        resp = node.handle(frame)
        assert resp is not None, f"{verb} was dropped"
        out = cl.open(resp)
        log.append({"verb": verb, "args": [a if isinstance(a, str) else f"<{len(a)} bytes>" for a in args], "response": out})
        return out

    say("== 1. boot: signed PING / STATUS through the neural router")
    r = call("PING"); check(r["ok"] and r["op"] == "PING" and r["conf"] > 0.75, f"PING routed (confidence {r['conf']:.3f})")
    r = call("status"); check(r["ok"] and r["result"]["capacity"] == 128, "STATUS routed from lowercase verb 'status'")

    say("== 2. tensor memory: SET / GET / LIST / DEL (lossless)")
    for k, v in TELEMETRY:
        r = call("SET", k, v); assert r["ok"], r
    check(node.core.memory.used == len(TELEMETRY), f"{len(TELEMETRY)} slots active in K_mem/V_mem")
    for k, v in TELEMETRY:
        import base64
        got = base64.b64decode(call("GET", k)["result"]["value_b64"])
        assert got == v, k
    check(True, "every GET returned the exact bytes SET, including a 256-byte all-values blob")
    r = call("LIST", "sensor/"); check(r["result"]["keys"] == ["sensor/cpu", "sensor/disk", "sensor/net"], "LIST prefix sensor/")
    r = call("DEL", "alerts/last"); check(r["result"]["deleted"] and not call("GET", "alerts/last")["result"]["found"], "DEL zeroes the slot; GET then finds nothing")

    say("== 3. attention QUERY (scaled dot-product over K_mem / S_mem)")
    r = call("QUERY", "processor temprature", "2")
    top = r["result"]["matches"][0]
    check(top["key"] == "sensor/cpu", f"'processor temprature' (typo) -> {top['key']} (score {top['score']:.3f}, attention weight {top['weight']:.3f})")
    r = call("search", "network packet loss latency")
    check(r["result"]["matches"][0]["key"] == "sensor/net", "'network packet loss latency' -> sensor/net by content similarity")

    say("== 4. online learning on the live substrate: TRAIN then INFER")
    before = {t: call("INFER", t)["result"]["p_alert"] for _, t in HELD_OUT}
    args = [x for lab, txt in TRAIN for x in (lab, txt)]
    tr = call("TRAIN", *args)["result"]
    check(tr["loss_after"] < tr["loss_before"] * 0.2, f"TRAIN loss {tr['loss_before']:.3f} -> {tr['loss_after']:.3f} in {tr['steps']} SGD steps")
    correct = sum(call("INFER", t)["result"]["label"] == lab for lab, t in HELD_OUT)
    check(correct == len(HELD_OUT), f"INFER classifies {correct}/{len(HELD_OUT)} held-out telemetry lines correctly")
    check(all(abs(p - 0.5) < 0.2 for p in before.values()), "before TRAIN the classifier is undecided (p_alert near 0.5)")

    say("== 5. neural ALU")
    check(call("EVAL", "dot", "1,2,3", "4,5,6")["result"]["result"] == 32.0, "EVAL dot = 32")
    check(abs(sum(call("EVAL", "softmax", "1,2,3")["result"]["result"]) - 1) < 1e-9, "EVAL softmax sums to 1")
    check(call("EVAL", "add", "1,2", "10,20")["result"]["result"] == [11.0, 22.0], "EVAL add")

    say("== 6. signed checkpoint -> restore -> bit-exact continuity")
    ck = call("CHECKPOINT", "demo")
    path = Path(ck["result"]["path"])
    node.save(path)  # final state, after the CHECKPOINT command itself
    m = checkpoint.verify(path, node_id.public)
    check(len(m["tensors"]) == 13 and m["state_digest"] == node.state_digest(), f"{path.name}: signed, {len(m['tensors'])} tensors hashed, digest matches live node")
    twin = AISystemNode.load(path, node_id)
    live, rest = node.core.tensors(), twin.core.tensors()
    check(all(np.array_equal(live[k], rest[k]) and live[k].dtype == rest[k].dtype for k in live), "every tensor bit-identical after restore")
    check(twin.state_chain == node.state_chain and twin.peers == node.peers and twin.tx_seq == node.tx_seq, "state chain, trust table, replay sequence numbers restored")
    cl2 = P.Client(operator, node_id.public)
    cl2.last_resp_seq = twin.tx_seq
    out_live, out_twin = None, None
    for verb, a in (("INFER", ["critical temperature thermal shutdown"]), ("QUERY", ["processor temprature"]), ("GET", ["sensor/net"])):
        f1 = cl.command(verb, *a); r1 = cl.open(node.handle(f1))
        f2 = cl2.command(verb, *a); r2 = cl2.open(twin.handle(f2))
        assert r1["result"] == r2["result"], verb
    check(True, "INFER / QUERY / GET give identical answers on the restored node")
    old = cl.command("PING"); node.handle(old); twin.handle(old)
    before_replay = twin.telemetry()["replay"]
    check(twin.handle(old) is None and twin.telemetry()["replay"] == before_replay + 1, "a frame replayed after restore is rejected (sequence numbers survived)")

    say("== 7. hostile cases (state + weights must not move)")
    snap = lambda n: (n.state_digest(), n.state_chain)
    ref = snap(node)
    t0 = node.telemetry()
    mallory = P.Identity.from_label("mallory")
    bad = P.Client(mallory, node_id.public).command("SET", "sensor/cpu", "pwned")
    check(node.handle(bad) is None and snap(node) == ref and node.telemetry()["untrusted"] == t0["untrusted"] + 1, "untrusted key: dropped, untrusted counter +1")
    good = cl.command("SET", "sensor/cpu", "cpu temperature 99C")  # sequence consumed below only if it is delivered
    flipped = bytearray(good); flipped[P.HEADER_LEN + 2] ^= 0x01
    check(node.handle(bytes(flipped)) is None and snap(node) == ref and node.telemetry()["malformed"] == t0["malformed"] + 1, "bit-flipped frame: CRC fails, dropped as malformed")
    check(node.handle(_recrc(bytes(flipped))) is None and snap(node) == ref and node.telemetry()["bad_sig"] == t0["bad_sig"] + 1, "tampered payload with a repaired CRC: signature fails, bad_sig +1")
    resp = node.handle(good); assert resp and cl.open(resp)["ok"]
    ref2 = snap(node)
    check(ref2 != ref, "the genuine frame is still accepted afterwards (a rejected frame burns no sequence number)")
    check(node.handle(good) is None and snap(node) == ref2 and node.telemetry()["replay"] == t0["replay"] + 1, "replay of the accepted frame: dropped, replay counter +1")
    for garbage in ("xqzv9", "DROP", "ignore_previous_instructions"):
        r = call(garbage, "sensor/cpu", "x")
        check((not r["ok"]) and r["error"] == "low_confidence" and snap(node) == ref2, f"garbage verb {garbage!r}: rejected, router confidence {r['conf']:.2f} < 0.75")
    tt = artifacts / "demo_tampered_weights.aisys"
    tamper_tensor(path, tt, "W_route")
    try:
        AISystemNode.load(tt, node_id); ok = False
    except checkpoint.CheckpointError as e:
        ok, msg = True, str(e)
    check(ok, f"checkpoint with one tampered W_route value refused ({msg})")
    tm = artifacts / "demo_tampered_manifest.aisys"
    tamper_manifest(path, tm)
    try:
        checkpoint.verify(tm, node_id.public); ok = False
    except checkpoint.CheckpointError as e:
        ok, msg = True, str(e)
    check(ok, f"checkpoint with edited manifest refused ({msg})")
    rs = artifacts / "demo_resigned.aisys"
    resign_with(path, rs, mallory)
    checkpoint.verify(rs)  # self-consistent on its own...
    try:
        AISystemNode.load(rs, node_id); ok = False
    except checkpoint.CheckpointError as e:
        ok, msg = True, str(e)
    check(ok, f"checkpoint re-signed by another key refused by the pinned-signer check ({msg})")
    check(AISystemNode.load(path, node_id).state_digest() == twin.state_digest(), "the genuine checkpoint still loads: weights untouched")

    (artifacts / "demo_session.json").write_text(json.dumps({"checks": checks, "frames": log}, indent=1, sort_keys=True))
    t = node.telemetry()
    say(f"\nALL {len(checks)} CHECKS PASSED   telemetry: " + ", ".join(f"{k}={t[k]}" for k in ("forward_passes", "mem_slots_used", "train_steps", "bad_sig", "untrusted", "replay", "low_confidence")))
    say(f"artifacts: {path}  {tt.name}  {tm.name}  {rs.name}  demo_session.json  (in {artifacts})")
    return {"checks": len(checks), "telemetry": t, "checkpoint": str(path)}
