import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(*args, check=True):
    p = subprocess.run([sys.executable, "-m", "ai_system", *map(str, args)], cwd=ROOT, capture_output=True, text=True)
    if check:
        assert p.returncode == 0, p.stdout + p.stderr
    return p


def test_full_cli_flow(tmp_path):
    d, key = tmp_path / "node", tmp_path / "op.json"
    run("keygen", "--out", key, "--name", "op")
    run("init", "--dir", d, "--name", "n1", "--capacity", 64, "--val-bytes", 128)
    untrusted = run("call", "--dir", d, "--key", key, "PING", check=False)
    assert untrusted.returncode != 0 and "not trusted" in (untrusted.stdout + untrusted.stderr)
    run("trust", "--dir", d, "--peer", key)
    assert json.loads(run("call", "--dir", d, "--key", key, "PING").stdout)["result"]["pong"]
    run("call", "--dir", d, "--key", key, "SET", "sensor/cpu", "cpu temperature 61C")
    run("call", "--dir", d, "--key", key, "SET", "sensor/net", "latency 12ms")
    assert json.loads(run("call", "--dir", d, "--key", key, "GET", "sensor/cpu").stdout)["result"]["value_text"] == "cpu temperature 61C"
    assert json.loads(run("query", "--dir", d, "--key", key, "cpu temprature").stdout)["result"]["matches"][0]["key"] == "sensor/cpu"
    tr = json.loads(run("train", "--dir", d, "--key", key, "alert", "disk failure smart errors", "ok", "disk healthy no errors").stdout)
    assert tr["result"]["loss_after"] < tr["result"]["loss_before"]
    assert json.loads(run("infer", "--dir", d, "--key", key, "disk failure smart errors").stdout)["result"]["label"] == "alert"
    low = run("call", "--dir", d, "--key", key, "xqzv9", check=False)
    assert low.returncode == 2 and json.loads(low.stdout)["error"] == "low_confidence"
    out = tmp_path / "snap.aisys"
    run("checkpoint", "--dir", d, "--out", out)
    assert "VALID" in run("verify-checkpoint", out, "--dir", d).stdout
    assert json.loads(run("call", "--dir", d, "--key", key, "STATUS").stdout)["result"]["telemetry"]["train_steps"] == 60


def test_verify_checkpoint_detects_tamper(tmp_path):
    from ai_system.demo import tamper_tensor
    d, key = tmp_path / "node", tmp_path / "op.json"
    run("keygen", "--out", key); run("init", "--dir", d)
    good, bad = d / "state.aisys", tmp_path / "bad.aisys"
    assert "VALID" in run("verify-checkpoint", good).stdout
    tamper_tensor(good, bad, "W_route")
    r = run("verify-checkpoint", bad, "--dir", d, check=False)
    assert r.returncode == 1 and "INVALID" in r.stdout


def test_cli_persists_replay_state_between_invocations(tmp_path):
    d, key = tmp_path / "node", tmp_path / "op.json"
    run("keygen", "--out", key); run("init", "--dir", d); run("trust", "--dir", d, "--peer", key)
    run("call", "--dir", d, "--key", key, "PING")
    saved = json.loads(key.read_text()); saved["seq"] = 0; key.write_text(json.dumps(saved))  # rewind the client counter
    r = run("call", "--dir", d, "--key", key, "PING", check=False)
    assert r.returncode != 0  # node remembered seq 1 across processes, so the replay is dropped
