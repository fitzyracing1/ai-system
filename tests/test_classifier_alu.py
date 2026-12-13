import pytest

from ai_system.model import CommandError, NeuralCore, PolicyClassifier

TRAIN = [("alert", "cpu temperature critical 98C thermal shutdown imminent"), ("alert", "disk failure smart errors data loss"),
         ("alert", "unauthorized login attempts brute force detected"), ("alert", "memory leak out of memory killer invoked"),
         ("ok", "all systems nominal heartbeat normal"), ("ok", "backup completed successfully no errors"),
         ("ok", "cpu idle temperature normal fans quiet"), ("ok", "scheduled maintenance finished healthy")]
HELD = [("alert", "critical temperature thermal shutdown"), ("alert", "brute force login attempts detected"),
        ("ok", "nominal heartbeat all healthy"), ("ok", "backup finished with no errors")]


def flat():
    return [x for lab, txt in TRAIN for x in (lab.encode(), txt.encode())]


def test_untrained_classifier_is_undecided():
    c = PolicyClassifier()
    for _, t in HELD:
        assert abs(c.infer(t)["p_alert"] - 0.5) < 0.2


def test_train_converges_and_generalises():
    core = NeuralCore({"capacity": 4})
    r = core.execute("TRAIN", flat())
    assert r["loss_after"] < 0.2 * r["loss_before"] and r["steps"] == 8 * 30 and core.train_steps == 240
    for lab, t in HELD:
        assert core.execute("INFER", [t.encode()])["label"] == lab
    for lab, t in TRAIN:
        assert core.execute("INFER", [t.encode()])["label"] == lab


def test_training_is_deterministic_and_changes_weights():
    a, b = NeuralCore({"capacity": 4}), NeuralCore({"capacity": 4})
    w0 = a.clf.W1.copy()
    a.execute("TRAIN", flat()); b.execute("TRAIN", flat())
    assert a.clf.W1.tobytes() == b.clf.W1.tobytes() and a.clf.W1.tobytes() != w0.tobytes()


def test_incremental_train_updates_decision():
    core = NeuralCore({"capacity": 4})
    for _ in range(3):
        core.execute("TRAIN", [b"alert", b"fan speed zero", b"ok", b"fan speed nominal"])
    assert core.execute("INFER", [b"fan speed zero"])["decision"] == "deny"
    assert core.execute("INFER", [b"fan speed nominal"])["decision"] == "allow"


def test_train_bad_args():
    core = NeuralCore({"capacity": 4})
    for args in ([], [b"alert"], [b"maybe", b"x"], [b"1", b"a", b"0"]):
        with pytest.raises(CommandError):
            core.execute("TRAIN", args)


def run(core, *a):
    return core.execute("EVAL", [x.encode() for x in a])


def test_alu_ops():
    c = NeuralCore({"capacity": 4})
    assert run(c, "add", "1,2,3", "4,5,6")["result"] == [5, 7, 9]
    assert run(c, "sub", "5,5", "1,2")["result"] == [4, 3]
    assert run(c, "mul", "2,3", "4,5")["result"] == [8, 15]
    assert run(c, "add", "1,2,3", "10")["result"] == [11, 12, 13]
    assert run(c, "dot", "1,2,3", "4,5,6")["result"] == 32
    assert run(c, "norm", "3,4")["result"] == 5
    sm = run(c, "softmax", "1,2,3")["result"]
    assert abs(sum(sm) - 1) < 1e-12 and sm[2] > sm[1] > sm[0]
    h = run(c, "hash", "hello")
    import hashlib
    assert h["sha256"] == hashlib.sha256(b"hello").hexdigest() and len(h["simhash64"]) == 16
    s = run(c, "snapshot")
    assert s["tensor_digest"] == c.tensor_digest()


def test_alu_rejects_bad_input():
    c = NeuralCore({"capacity": 4})
    for a in (("add", "1,2", "1,2,3"), ("dot", "1"), ("norm", "a,b"), ("pow", "1"), ("add", "nan", "1"), ("softmax",)):
        with pytest.raises(CommandError):
            run(c, *a)
    assert not hasattr(c.alu, "eval")
