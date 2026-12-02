"""Load sash/server.py on CPU for unit tests.

The server only touches the GPU engine through the ``sash.engine`` module and through
``init_engine()``, which tests never call. ``load_server()`` executes a fresh copy
of the server with ``sash.engine`` replaced by a small CPU stand-in and returns the module
namespace, so every test can patch globals (``_executor``, ``_state``, ...)
without leaking them into other tests.
"""
import importlib.util
from pathlib import Path
import sys
import types

import torch

ROOT = Path(__file__).resolve().parents[1]
SERVER_PATH = ROOT / "sash" / "server.py"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class Req:
    """Same two cursors as sash.engine.Req."""

    def __init__(self):
        self.pos = 0
        self.rope_pos = 0


class GraphExecutor:
    """Placeholder; server.py only names the class at import time."""


def _load_weights(path):
    raise RuntimeError("server_harness does not load model weights")


def fake_engine() -> types.ModuleType:
    module = types.ModuleType("sash.engine")
    module.GraphExecutor = GraphExecutor
    module.Req = Req
    module.MODEL_PATH = "/model/test-checkpoint"
    module.DEVICE = "cpu"
    module.DTYPE = torch.float32
    module.ATTENTION_BACKEND = "test"
    module.MTP_ROLLBACK = True
    module.FUSED_DECODE_NSPLIT = 32
    module.load_weights = _load_weights
    module._gumbel_argmax = lambda logits: logits.argmax(-1)
    return module


def load_server() -> dict:
    """Execute a fresh copy of server.py and return its globals."""
    import sash

    previous_module = sys.modules.get("sash.engine")
    previous_attr = getattr(sash, "engine", None)
    fake = fake_engine()
    sys.modules["sash.engine"] = fake
    sash.engine = fake
    try:
        spec = importlib.util.spec_from_file_location("server_under_test", SERVER_PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        if previous_module is None:
            sys.modules.pop("sash.engine", None)
        else:
            sys.modules["sash.engine"] = previous_module
        if previous_attr is None:
            del sash.engine
        else:
            sash.engine = previous_attr
    return vars(module)
