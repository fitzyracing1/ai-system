import json
import zipfile

import numpy as np
import pytest

from ai_system import checkpoint, protocol as P
from ai_system.demo import resign_with, tamper_manifest, tamper_tensor
from ai_system.runtime import AISystemNode


def populated(rig):
    node, cl, call, nid, op = rig
    call("SET", "sensor/cpu", "cpu temperature 61C")
    call("SET", "blob", bytes(range(100)))
    call("TRAIN", "alert", "disk failure", "ok", "disk healthy")
    call("PING")
    return node, cl, call, nid, op


def test_save_load_bit_exact(rig, tmp_path):
    node, cl, call, nid, op = populated(rig)
    p = tmp_path / "n.aisys"
    node.save(p)
    twin = AISystemNode.load(p, nid)
    a, b = node.core.tensors(), twin.core.tensors()
    assert set(a) == set(b) and len(a) == 13
    assert all(np.array_equal(a[k], b[k]) and a[k].dtype == b[k].dtype for k in a)
    assert twin.state_digest() == node.state_digest() and twin.state_chain == node.state_chain
    assert twin.peers == node.peers and twin.tx_seq == node.tx_seq and twin.core.train_steps == node.core.train_steps
    assert twin.telemetry() == node.telemetry()
    assert twin.core.router.threshold == node.core.router.threshold


def test_restored_node_keeps_working_and_replay_protection(rig, tmp_path):
    node, cl, call, nid, op = populated(rig)
    old = cl.command("PING")
    node.handle(old)
    p = tmp_path / "n.aisys"; node.save(p)
    twin = AISystemNode.load(p, nid)
    assert twin.handle(old) is None and twin.tele["replay"] == 1
    cl.last_resp_seq = twin.tx_seq
    r = cl.open(twin.handle(cl.command("GET", "blob")))
    assert r["ok"] and r["result"]["found"]
    assert cl.open(twin.handle(cl.command("INFER", "disk failure")))["result"]["label"] == "alert"


def test_manifest_contents_and_signature(rig, tmp_path):
    node, cl, call, nid, op = populated(rig)
    p = tmp_path / "n.aisys"; node.save(p)
    with zipfile.ZipFile(p) as z:
        assert sorted(z.namelist()) == ["manifest.json", "tensors.npz"]
        doc = json.loads(z.read("manifest.json"))
    m = doc["manifest"]
    assert m["signer"] == nid.public.hex() and len(doc["signature"]) == 128
    for name in ("W_route", "b_route", "K_mem", "S_mem", "V_mem", "clf_W1", "clf_W2", "active"):
        assert len(m["tensors"][name]["sha256"]) == 64
    assert m["meta"]["peers"] and "telemetry" in m["meta"] and m["meta"]["state_chain"] == node.state_chain
    assert checkpoint.verify(p, nid.public)["state_digest"] == node.state_digest()


@pytest.mark.parametrize("tensor", ["W_route", "K_mem", "V_mem", "clf_W1", "active", "K_len"])
def test_tampered_tensor_detected(rig, tmp_path, tensor):
    node, cl, call, nid, op = populated(rig)
    p, t = tmp_path / "n.aisys", tmp_path / "t.aisys"
    node.save(p)
    tamper_tensor(p, t, tensor)
    with pytest.raises(checkpoint.CheckpointError, match="tamper|hash"):
        AISystemNode.load(t, nid)
    assert AISystemNode.load(p, nid).state_digest() == node.state_digest()


def test_tampered_manifest_and_wrong_signer(rig, tmp_path):
    node, cl, call, nid, op = populated(rig)
    p = tmp_path / "n.aisys"; node.save(p)
    tm = tmp_path / "m.aisys"; tamper_manifest(p, tm)
    with pytest.raises(checkpoint.CheckpointError, match="signature"):
        checkpoint.verify(tm)
    rs = tmp_path / "r.aisys"; resign_with(p, rs, P.Identity.from_label("mallory"))
    checkpoint.verify(rs)  # internally consistent...
    with pytest.raises(checkpoint.CheckpointError, match="unexpected key"):
        AISystemNode.load(rs, nid)  # ...but not our key


def test_corrupt_files(rig, tmp_path):
    node, cl, call, nid, op = populated(rig)
    p = tmp_path / "n.aisys"; node.save(p)
    raw = p.read_bytes()
    for name, data in (("trunc", raw[: len(raw) // 2]), ("junk", b"not a zip"), ("empty", b"")):
        q = tmp_path / name; q.write_bytes(data)
        with pytest.raises(checkpoint.CheckpointError):
            checkpoint.verify(q)
    with pytest.raises(checkpoint.CheckpointError):
        checkpoint.verify(tmp_path / "missing.aisys")
    extra = tmp_path / "extra.aisys"
    with zipfile.ZipFile(p) as zi, zipfile.ZipFile(extra, "w") as zo:
        for n in zi.namelist():
            zo.writestr(n, zi.read(n))
        zo.writestr("evil.py", b"print(1)")
    with pytest.raises(checkpoint.CheckpointError, match="members"):
        checkpoint.verify(extra)
