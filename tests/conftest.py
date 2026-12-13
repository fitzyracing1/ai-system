import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from ai_system import protocol as P
from ai_system.runtime import AISystemNode


@pytest.fixture()
def rig(tmp_path):
    nid, op = P.Identity.from_label("t-node"), P.Identity.from_label("t-op")
    node = AISystemNode(nid, {"capacity": 64, "val_bytes": 128}, checkpoint_dir=tmp_path / "ck")
    node.trust(op.public, "op")
    cl = P.Client(op, nid.public)

    def call(verb, *args):
        resp = node.handle(cl.command(verb, *args))
        assert resp is not None
        return cl.open(resp)

    return node, cl, call, nid, op
