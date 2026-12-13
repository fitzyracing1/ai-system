import base64

from ai_system import protocol as P


def test_opcodes_end_to_end(rig):
    node, cl, call, *_ = rig
    assert call("PING")["result"]["pong"]
    assert call("STATUS")["result"]["telemetry"]["frames_ok"] == 1
    call("SET", "sensor/cpu", "cpu temperature 61C")
    call("put", "sensor/net", "latency 12ms")
    assert call("GET", "sensor/cpu")["result"]["value_text"] == "cpu temperature 61C"
    assert call("LIST")["result"]["keys"] == ["sensor/cpu", "sensor/net"]
    assert call("search", "cpu temprature")["result"]["matches"][0]["key"] == "sensor/cpu"
    assert call("DEL", "sensor/net")["result"]["deleted"]
    assert not call("GET", "sensor/net")["result"]["found"]
    assert call("EVAL", "dot", "1,2", "3,4")["result"]["result"] == 11
    r = call("TRAIN", "alert", "disk failure", "ok", "disk healthy")
    assert r["ok"] and r["result"]["steps"] == 60
    assert call("INFER", "disk failure")["result"]["label"] == "alert"


def test_binary_values_survive_the_wire(rig):
    node, cl, call, *_ = rig
    blob = bytes(range(128))
    call("SET", "bin", blob)
    assert base64.b64decode(call("GET", "bin")["result"]["value_b64"]) == blob


def test_low_confidence_rejected_without_state_change(rig):
    node, cl, call, *_ = rig
    call("SET", "k", "v")
    ref = (node.state_digest(), node.state_chain)
    r = call("xqzv9", "k", "pwn")
    assert not r["ok"] and r["error"] == "low_confidence" and r["status"] == "rejected"
    assert (node.state_digest(), node.state_chain) == ref and node.tele["low_confidence"] == 1
    assert call("GET", "k")["result"]["value_text"] == "v"


def test_errors_are_signed_responses_not_state_changes(rig):
    node, cl, call, *_ = rig
    ref = node.state_digest()
    for args in (("SET", "onlykey"), ("SET", "k" * 65, "v"), ("EVAL", "bogus"), ("TRAIN", "maybe", "x")):
        r = call(*args)
        assert not r["ok"] and r["status"] == "error"
    assert node.state_digest() == ref and node.tele["errors"] == 4


def test_state_chain_moves_only_on_mutation(rig):
    node, cl, call, *_ = rig
    h0 = node.state_chain
    call("PING"); call("GET", "x"); call("LIST")
    assert node.state_chain == h0
    call("SET", "x", "1")
    h1 = node.state_chain
    assert h1 != h0
    call("DEL", "x")
    assert node.state_chain not in (h0, h1)


def test_telemetry_counters(rig):
    node, cl, call, *_ = rig
    call("PING"); call("SET", "a", "b"); call("QUERY", "a"); call("INFER", "x"); call("zzzqq")
    t = node.telemetry()
    assert t["forward_passes"] == 7 and t["mem_slots_used"] == 1 and t["low_confidence"] == 1 and t["frames_ok"] == 4
    assert 0 <= t["router_confidence"] <= 1
    r = call("PING")
    assert set(r["t"]) == {"forward_passes", "router_confidence", "mem_slots_used", "train_steps"}


def test_checkpoint_command_writes_signed_file(rig):
    node, cl, call, nid, op = rig
    call("SET", "k", "v")
    r = call("CHECKPOINT", "snap1")
    assert r["ok"] and r["result"]["path"].endswith("snap1.aisys")
    bad = call("CHECKPOINT", "../escape")
    assert not bad["ok"] and "name" in bad["error"]
    assert call("CHECKPOINT", "a/b")["ok"] is False
