# ai-system — a system on AI

Not an agent. There is no loop, no prompt and no LLM API. The **substrate is a small deterministic neural model**:
commands are routed by a trained softmax layer, state lives in attention-memory tensors, a tiny MLP learns online
inside the same weights, and the whole thing is attested as one signed checkpoint.
Pure Python + numpy + cryptography; no GPU, no downloads. Sibling of Door (radio wave) and wifi-system (Wi-Fi signal).

## Architecture

```
signed frame ──► Node: crc → trusted sender? → Ed25519 verify → per-peer seq > last? ──► (drop + counter on failure)
                     │
                     ▼
        tokens.py   verb ──► hashed sub-word embedding x (D=128, deterministic tables, orthonormal Q/K/V projections)
                     │
                     ▼
        NeuralRouter   p = softmax(W_route @ x + b_route)   12 classes = 11 opcodes + learned UNKNOWN
                     │  confidence < 0.75 or UNKNOWN ──► signed "low_confidence" reply, nothing executes
                     ▼
   ┌────────── PING STATUS CHECKPOINT (node) ───── SET GET DEL LIST QUERY EVAL TRAIN INFER (core) ──────────┐
   │ AttentionMemory  K_mem, S_mem (N×D), V_mem (N×VB exact byte tensor), K_bytes, K_len, V_len, active     │
   │   SET/GET/DEL/LIST: exact tensor match, lossless    QUERY: scaled dot-product attention over slots     │
   │ PolicyClassifier  p(alert)=σ(W2·tanh(W1·x+b1)+b2), SGD in TRAIN, decision in INFER                     │
   │ NeuralALU         add sub mul dot norm softmax hash snapshot (no eval/exec)                            │
   └─────────────────────────────────────────────────────────────────────────────────────────────────────────┘
                     ▼
signed response frame (+ telemetry)      state hash chain advances on SET / DEL / TRAIN
                     ▼
            .aisys = zip{ tensors.npz , manifest.json{ per-tensor sha256, npz sha256, state digest, meta, Ed25519 sig } }
```

| file | what |
|---|---|
| ai_system/tokens.py | byte tokenizer + hashed sub-words, embedding table, orthonormal projections, positional encoding |
| ai_system/model.py | NeuralRouter, AttentionMemory, PolicyClassifier, NeuralALU, NeuralCore |
| ai_system/protocol.py | Ed25519 identities, signed frames (38 B header, 64 B sig, CRC32), command codec, Client |
| ai_system/checkpoint.py | .aisys save / load / verify |
| ai_system/runtime.py | AISystemNode: verify, route, execute, respond, telemetry, save/restore |
| ai_system/cli.py, demo.py, bench.py | CLI, end-to-end demo with hostile cases, benchmarks |

**Router.** W_route/b_route are *compiled*, not hand-coded rules: initialised from class prototypes of the embedded
alias words, then 1500 full-batch gradient steps of softmax regression over aliases, typo variants and 1500 deterministic
garbage tokens (the UNKNOWN class). Same weights on every run. Rejection = argmax is UNKNOWN or best opcode probability < 0.75.

**Memory.** Keys/values are stored as tensors: V_mem holds byte b as b/255 and decodes with round(x·255), so GET returns the
exact bytes (all 256 values tested). QUERY computes q = Wqk·embed(text), score_i = max(K_i·q, S_i·(Wv·embed(text))),
weights = softmax(16·score) over active slots, and returns top-k.

**Checkpoint.** Loading verifies the manifest signature, the pinned signer (a node only restores checkpoints signed by its own key,
so an attacker cannot re-sign a modified one), the npz hash, the tensor set, every tensor's dtype/shape/sha256 and the aggregate digest.
Any mismatch raises CheckpointError and nothing is loaded. The peer trust table, per-peer replay counters, telemetry and state chain
ride in the signed manifest, so replay protection survives a restore.

**Limits.** Embeddings are lexical (hashed n-grams), not learned semantics. Float results are bit-exact on one machine/BLAS; across
machines the compiled router weights may differ in the last ulp (restore always uses the saved tensors, never recompiles).
Not production crypto/key management: identities are plain JSON files (0600).

## Use

```
python3 -m pytest -q                 # 56 tests
python3 -m ai_system demo            # full session -> artifacts/ (gitignored)
python3 -m ai_system bench [--quick]

python3 -m ai_system keygen --out me.json --name me
python3 -m ai_system init --dir node --name n1 --capacity 256
python3 -m ai_system trust --dir node --peer me.json
python3 -m ai_system call  --dir node --key me.json SET sensor/cpu "cpu temperature 61C"
python3 -m ai_system call  --dir node --key me.json GET sensor/cpu
python3 -m ai_system query --dir node --key me.json "cpu temprature" 3
python3 -m ai_system train --dir node --key me.json alert "disk failure" ok "disk healthy"
python3 -m ai_system infer --dir node --key me.json "disk failure"
python3 -m ai_system call  --dir node --key me.json EVAL dot 1,2,3 4,5,6
python3 -m ai_system checkpoint --dir node --out node.aisys
python3 -m ai_system verify-checkpoint node.aisys --dir node
```

Telemetry in every reply: forward_passes, router_confidence, mem_slots_used, train_steps; STATUS adds bad_sig, untrusted, replay,
low_confidence, malformed, misaddressed, errors, frames_ok.
