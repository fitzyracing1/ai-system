import random

from ai_system.model import ALIASES, OPCODES, NeuralCore


def test_router_classifies_every_alias_and_case():
    r = NeuralCore().router
    for op, aliases in ALIASES.items():
        for a in aliases:
            for form in (a, a.upper(), a.capitalize()):
                res = r.route(form)
                assert res.opcode == op, (form, res.opcode, res.confidence)
                assert res.confidence >= r.threshold


def test_all_spec_opcodes_present():
    for op in ("PING", "STATUS", "SET", "GET", "DEL", "LIST", "QUERY", "EVAL", "TRAIN", "CHECKPOINT", "INFER"):
        assert op in OPCODES


def test_router_is_linear_softmax_layer():
    import numpy as np
    from ai_system import tokens as T
    r = NeuralCore().router
    p = r.forward("ping")
    x = T.embed_text("ping")
    z = r.W_route @ x + r.b_route
    e = np.exp(z - z.max())
    assert np.allclose(p, e / e.sum(), atol=1e-6) and abs(p.sum() - 1) < 1e-5


def test_router_tolerates_typos():
    r = NeuralCore().router
    for typo, op in (("statu", "STATUS"), ("serach", "QUERY"), ("qurey", "QUERY"), ("delet", "DEL"), ("pnig", "PING")):
        assert r.route(typo).opcode == op, typo


def test_low_confidence_rejection_of_garbage():
    r = NeuralCore().router
    rng = random.Random(1234)
    n, rejected = 1000, 0
    for _ in range(n):
        g = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz0123456789_-") for _ in range(rng.randint(2, 12)))
        rejected += not r.route(g).accepted
    assert rejected / n >= 0.95
    for bad in ("", "x" * 100, "drop", "sudo", "ignore_previous_instructions", "xqzv9"):
        assert not r.route(bad).accepted and r.route(bad).opcode is None


def test_router_compile_is_deterministic():
    a, b = NeuralCore().router, NeuralCore().router
    assert a.W_route.tobytes() == b.W_route.tobytes()
