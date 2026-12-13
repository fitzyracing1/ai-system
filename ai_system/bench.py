"""Benchmarks: python3 -m ai_system bench [--quick]"""
from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

import numpy as np

from . import checkpoint, protocol as P
from .model import NeuralCore
from .runtime import AISystemNode


def _rate(fn, n: int) -> float:
    fn()  # warm
    t = time.perf_counter()
    for _ in range(n):
        fn()
    return n / (time.perf_counter() - t)


def run_bench(quick: bool = False, as_json: bool = False) -> dict:
    n = 300 if quick else 2000
    res: dict = {}
    nid, op = P.Identity.from_label("bench-node"), P.Identity.from_label("bench-op")
    node = AISystemNode(nid, {"capacity": 512, "val_bytes": 128})
    node.trust(op.public, "op")
    cl = P.Client(op, nid.public)
    node.handle(cl.command("SET", "bench/key", "value"))

    def full(verb, *a):
        def f():
            cl.open(node.handle(cl.command(verb, *a)))
        return f

    res["router_forward_per_sec"] = _rate(lambda: node.core.router.route("get"), n * 5)
    res["frames_per_sec"] = {v: _rate(full(v, *a), n) for v, a in (("PING", ()), ("GET", ("bench/key",)), ("SET", ("bench/key", "v")), ("QUERY", ("bench",)), ("INFER", ("cpu hot",)))}
    # transport only: verify + route + execute + sign response, no client-side work
    frames = [cl.command("GET", "bench/key") for _ in range(n)]
    t = time.perf_counter()
    for f in frames:
        node.handle(f)
    res["node_only_get_frames_per_sec"] = n / (time.perf_counter() - t)

    sizes = (256, 1024, 4096) if quick else (256, 1024, 4096, 16384)
    attn = {}
    for s in sizes:
        core = NeuralCore({"capacity": s, "val_bytes": 32})
        keys = [f"sensor/{i}/metric-{i * 7919 % 1000}".encode() for i in range(s)]
        core.memory.bulk_load(keys, [f"reading {i} units".encode() for i in range(s)])
        q = b"sensor 17 metric"
        reps = 200 if s <= 4096 else 50
        core.memory.query(q)
        t = time.perf_counter()
        for _ in range(reps):
            core.memory.query(q)
        attn[s] = (time.perf_counter() - t) / reps * 1000
        t = time.perf_counter()
        for _ in range(reps):
            core.memory.get(keys[s // 2])
        attn[f"{s}_exact_get"] = (time.perf_counter() - t) / reps * 1000
    res["attention_query_ms_by_slots"] = attn

    ck = {}
    with tempfile.TemporaryDirectory() as td:
        for s, vb in ((256, 128), (4096, 128)) if quick else ((256, 128), (4096, 512)):
            nd = AISystemNode(nid, {"capacity": s, "val_bytes": vb})
            p = Path(td) / f"b{s}.aisys"
            t = time.perf_counter(); nd.save(p); ts = time.perf_counter() - t
            t = time.perf_counter(); checkpoint.verify(p, nid.public); tv = time.perf_counter() - t
            t = time.perf_counter(); AISystemNode.load(p, nid); tl = time.perf_counter() - t
            ck[f"{s}slots_{vb}B"] = {"file_kb": round(p.stat().st_size / 1024, 1), "save_ms": ts * 1000, "verify_ms": tv * 1000, "load_ms": tl * 1000}
    res["checkpoint"] = ck
    if as_json:
        print(json.dumps(res, indent=1))
        return res
    print("== forward-pass throughput")
    print(f"  router only (embed + W_route@x + softmax): {res['router_forward_per_sec']:,.0f} /s")
    for v, r in res["frames_per_sec"].items():
        print(f"  {v:6s} full signed round trip (client sign, node verify+route+exec+sign, client verify): {r:,.0f} frames/s")
    print(f"  node side only, GET: {res['node_only_get_frames_per_sec']:,.0f} frames/s")
    print("== attention retrieval latency (QUERY over all slots; GET = exact tensor match)")
    for s in sizes:
        print(f"  {s:6d} slots: QUERY {attn[s]:7.3f} ms   GET {attn[f'{s}_exact_get']:7.3f} ms")
    print("== checkpoint")
    for k, v in ck.items():
        print(f"  {k:16s} {v['file_kb']:9.1f} KB  save {v['save_ms']:7.1f} ms  verify {v['verify_ms']:7.1f} ms  load {v['load_ms']:7.1f} ms")
    return res
