import base64

import numpy as np
import pytest

from ai_system.model import AttentionMemory, CommandError, NeuralCore


def test_set_get_lossless_all_byte_values():
    m = AttentionMemory(8, 64, 512)
    blob = bytes(range(256)) + bytes(reversed(range(256)))
    m.set(b"blob", blob)
    assert m.get(b"blob")["value"] == blob
    for v in (b"", b"\x00", b"\x00\x00\xff", "héllo ✓".encode()):
        m.set(b"k", v)
        assert m.get(b"k")["value"] == v


def test_state_lives_in_tensors():
    m = AttentionMemory(8, 64, 64)
    m.set(b"alpha", b"one")
    s = m._find(b"alpha")
    assert m.active[s] and m.K_len[s] == 5 and m.V_len[s] == 3
    assert abs(np.linalg.norm(m.K_mem[s]) - 1) < 1e-4
    assert np.rint(m.V_mem[s, :3] * 255).astype(np.uint8).tobytes() == b"one"
    assert m.K_bytes[s, :5].tobytes() == b"alpha"


def test_overwrite_delete_list_and_full():
    m = AttentionMemory(3, 16, 16)
    assert m.set(b"a", b"1")["created"] and not m.set(b"a", b"2")["created"]
    assert m.get(b"a")["value"] == b"2" and m.used == 1
    m.set(b"b/x", b"3"); m.set(b"b/y", b"4")
    with pytest.raises(CommandError):
        m.set(b"c", b"5")
    assert m.keys() == [b"a", b"b/x", b"b/y"] and m.keys(b"b/") == [b"b/x", b"b/y"]
    assert m.delete(b"b/x")["deleted"] and not m.delete(b"nope")["deleted"]
    assert not m.get(b"b/x")["found"] and m.used == 2
    assert not m.K_mem[1].any() and not m.V_mem[1].any()  # slot wiped
    m.set(b"c", b"5")  # freed slot reused


def test_limits():
    m = AttentionMemory(4, 8, 8)
    for k, v in ((b"", b"x"), (b"k" * 9, b"x"), (b"k", b"v" * 9)):
        with pytest.raises(CommandError):
            m.set(k, v)


def test_attention_query_retrieves_closest():
    m = AttentionMemory(16, 64, 64)
    data = {b"sensor/cpu": b"cpu temperature 61C", b"sensor/disk": b"disk usage 42 percent", b"sensor/net": b"network latency 12ms",
            b"user/alice": b"alice@example.com", b"user/bob": b"bob@example.com"}
    for k, v in data.items():
        m.set(k, v)
    for q, want in ((b"cpu temprature", b"sensor/cpu"), (b"disk usage", b"sensor/disk"), (b"latency", b"sensor/net"),
                    (b"alice", b"user/alice"), (b"bob@example", b"user/bob")):
        r = m.query(q, 3)
        assert r["matches"][0]["key"] == want, (q, r["matches"][0]["key"])
        assert r["matches"][0]["value"] == data[want]
    r = m.query(b"cpu temperature", 5)
    scores = [x["score"] for x in r["matches"]]
    assert scores == sorted(scores, reverse=True) and len(r["matches"]) == 5
    assert 0 < sum(x["weight"] for x in r["matches"]) <= 1 + 1e-6 and r["matches"][0]["weight"] > r["matches"][-1]["weight"]


def test_query_ignores_deleted_and_empty():
    m = AttentionMemory(4, 16, 16)
    assert m.query(b"x")["matches"] == []
    m.set(b"only", b"one"); m.set(b"other", b"two"); m.delete(b"only")
    assert [x["key"] for x in m.query(b"only", 3)["matches"]] == [b"other"]


def test_attention_matches_manual_scaled_dot_product():
    m = AttentionMemory(8, 32, 32)
    for i in range(5):
        m.set(f"key{i}".encode(), f"value {i}".encode())
    from ai_system import tokens as T
    e = T.embed_text(b"key3")
    sk = m.K_mem @ (m.Wqk @ e)
    ss = m.S_mem @ (m.Wv @ e)
    score = np.maximum(sk, ss)
    logits = np.where(m.active, 16.0 * score, -np.inf)
    w = np.exp(logits - logits.max()); w /= w.sum()
    r = m.query(b"key3", 5)["matches"]
    for x in r:
        assert abs(x["weight"] - w[x["slot"]]) < 1e-5 and abs(x["score"] - score[x["slot"]]) < 1e-5


def test_core_get_b64_roundtrip():
    c = NeuralCore({"capacity": 8})
    blob = bytes(range(200))
    c.execute("SET", [b"b", blob])
    assert base64.b64decode(c.execute("GET", [b"b"])["value_b64"]) == blob
