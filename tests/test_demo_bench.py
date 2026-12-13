from ai_system.bench import run_bench
from ai_system.demo import run_demo


def test_demo_end_to_end(tmp_path):
    out = run_demo(tmp_path, verbose=False)
    assert out["checks"] >= 30
    t = out["telemetry"]
    assert t["bad_sig"] == 1 and t["untrusted"] == 1 and t["replay"] == 1 and t["low_confidence"] == 3 and t["train_steps"] == 240
    for f in ("demo.aisys", "demo_tampered_weights.aisys", "demo_session.json"):
        assert (tmp_path / f).exists()


def test_bench_quick_runs():
    r = run_bench(quick=True, as_json=True)
    assert r["frames_per_sec"]["PING"] > 50 and r["attention_query_ms_by_slots"][256] > 0
    assert r["checkpoint"]
