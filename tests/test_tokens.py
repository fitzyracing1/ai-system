import numpy as np

from ai_system import tokens as T


def test_embedding_table_deterministic_unit_rows():
    t = T.embedding_table()
    assert t.shape == (T.VOCAB_SIZE, T.D_MODEL) and t.dtype == np.float32
    assert np.allclose(np.linalg.norm(t, axis=1), 1.0, atol=1e-5)
    assert T.seeded_unit_rows("ai-system/embed/v1/table", T.VOCAB_SIZE, T.D_MODEL).tobytes() == t.tobytes()


def test_embed_text_deterministic_and_lexical():
    a, b = T.embed_text("sensor temperature"), T.embed_text("sensor temperature")
    assert a.tobytes() == b.tobytes() and abs(np.linalg.norm(a) - 1) < 1e-5
    assert T.embed_text("TEMPERATURE").tobytes() == T.embed_text("temperature").tobytes()  # case-folded
    near, far = float(a @ T.embed_text("sensor temprature")), float(a @ T.embed_text("zzz qqq www"))
    assert near > 0.5 > far + 0.3


def test_tokenizer_roundtrip_exact_for_all_bytes():
    tok = T.Tokenizer()
    data = bytes(range(256))
    ids = tok.encode_bytes(data)
    assert ids[0] == T.BOS and ids[-1] == T.EOS and tok.decode_bytes(ids) == data


def test_orthonormal_projection():
    q = T.orthonormal("qk")
    assert np.allclose(q @ q.T, np.eye(T.D_MODEL), atol=1e-4)
    assert T.orthonormal("qk").tobytes() == T.orthonormal("qk").tobytes()
    assert not np.allclose(T.orthonormal("qk"), T.orthonormal("v"))
    x, y = T.embed_text("alpha"), T.embed_text("alphabet")
    assert abs(float((q @ x) @ (q @ y)) - float(x @ y)) < 1e-4  # cosines preserved


def test_sequence_embedding_positions():
    s = T.embed_sequence([T.BOS, 65, 66, T.EOS])
    assert s.shape == (4, T.D_MODEL)
    assert not np.allclose(T.embed_sequence([65, 65])[0], T.embed_sequence([65, 65])[1])
