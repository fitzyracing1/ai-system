import struct
import zlib

import pytest

from ai_system import protocol as P


def test_command_encoding_roundtrip():
    enc = P.encode_command("SET", [b"k\x00ey", bytes(range(256)), ""])
    assert P.decode_command(enc) == ("SET", [b"k\x00ey", bytes(range(256)), b""])
    for bad in (b"", b"SET", b"SET\x00", b"SET\x00\x01\x00\x00\x00\x09ab", enc + b"x"):
        with pytest.raises(P.FormatError):
            P.decode_command(bad)


def test_frame_roundtrip_and_signature():
    a, b = P.Identity.from_label("a"), P.Identity.from_label("b")
    f = P.parse_frame(P.build_frame(a, P.KIND_CMD, b.node_id, 7, b"payload"))
    assert (f.src, f.dst, f.seq, f.payload) == (a.node_id, b.node_id, 7, b"payload")
    assert P.verify_sig(a.public, f.signed, f.sig) and not P.verify_sig(b.public, f.signed, f.sig)


def test_node_rejects_untrusted_tampered_replay_misaddressed(rig):
    node, cl, call, nid, op = rig
    ref = (node.state_digest(), node.state_chain)
    mallory = P.Identity.from_label("mallory")
    assert node.handle(P.Client(mallory, nid.public).command("SET", "a", "b")) is None
    assert node.tele["untrusted"] == 1
    good = cl.command("SET", "k", "v")
    flipped = bytearray(good); flipped[P.HEADER_LEN + 1] ^= 1
    assert node.handle(bytes(flipped)) is None and node.tele["malformed"] == 1
    body = bytes(flipped)[:-4]
    assert node.handle(body + struct.pack(">I", zlib.crc32(body))) is None and node.tele["bad_sig"] == 1
    assert (node.state_digest(), node.state_chain) == ref
    assert cl.open(node.handle(good))["ok"]
    assert node.handle(good) is None and node.tele["replay"] == 1
    other = P.Identity.from_label("other-node")
    assert node.handle(P.Client(op, other.public).command("PING")) is None and node.tele["misaddressed"] == 1
    assert node.handle(b"junk") is None and node.tele["malformed"] == 2


def test_old_sequence_rejected_after_newer(rig):
    node, cl, call, *_ = rig
    f1, f2 = cl.command("PING"), cl.command("PING")
    assert node.handle(f2) is not None
    assert node.handle(f1) is None and node.tele["replay"] == 1  # out-of-order older seq is a replay


def test_replay_state_is_per_peer(rig):
    node, cl, call, nid, op = rig
    other = P.Identity.from_label("op2")
    node.trust(other.public, "op2")
    c2 = P.Client(other, nid.public)
    for _ in range(5):
        call("PING")
    assert c2.open(node.handle(c2.command("PING")))["ok"]  # seq 1 for peer 2 is fine though peer 1 is at 5


def test_response_signed_and_client_checks(rig):
    node, cl, call, nid, op = rig
    resp = node.handle(cl.command("PING"))
    assert cl.open(resp)["ok"]
    with pytest.raises(P.ReplayError):
        cl.open(resp)
    fake = P.Client(op, P.Identity.from_label("not-the-node").public)
    resp2 = node.handle(cl.command("PING"))
    with pytest.raises(P.FormatError):
        fake.open(resp2)
    tampered = bytearray(node.handle(cl.command("PING")))
    tampered[P.HEADER_LEN] ^= 0x20
    body = bytes(tampered)[:-4]
    with pytest.raises(P.SignatureError):
        cl.open(body + struct.pack(">I", zlib.crc32(body)))


def test_identity_file_roundtrip(tmp_path):
    a = P.Identity.generate("x")
    a.seq = 9
    a.save(tmp_path / "k.json")
    b = P.Identity.load(tmp_path / "k.json")
    assert (b.public, b.seq, b.name) == (a.public, 9, "x") and (tmp_path / "k.json").stat().st_mode & 0o077 == 0
