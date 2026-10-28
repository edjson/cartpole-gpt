import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

CKPT = os.path.join(ROOT, "models", "44fa9c62_step216696", "checkpoint_epoch1_step216696.pt")
LEGACY_ONNX = os.path.join(ROOT, "tests", "legacy", "ref", "cartpole_transformer_legacy.onnx")
_ORIGINAL_ARCHIVE = "/home/ediso/transformer_control/dataset_cartpole/picklefolder_test_indistr/batch_test_0_50.pkl"
_STAND_IN = os.path.join(ROOT, "data", "archive_stand_in", "batch_test_0_50.pkl")


def _archived_pickle():
    """The archived 25 ms test batch (ctx 50, no noise, legacy 5-tuple pickle).
    The original tree was deleted on 2026-10-27; when it is absent a stand-in
    with the same format is generated once with expert.EnergyLQRExpert
    (which reproduces the old generator bit for bit) and kept under data/."""
    if os.path.exists(_ORIGINAL_ARCHIVE):
        return _ORIGINAL_ARCHIVE
    if not os.path.exists(_STAND_IN):
        import pickle
        import expert
        import plant
        rng = np.random.default_rng(2026)
        n = 3000
        systems = plant.sample_systems(n, "id", rng)
        ics = expert.sample_ics(n, rng)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        xs, ys, _ = expert.generate("lqr", systems, ics, 560, 50, 0.0, dev)
        os.makedirs(os.path.dirname(_STAND_IN), exist_ok=True)
        with open(_STAND_IN, "wb") as f:
            pickle.dump((xs.cpu(), ys.cpu()) + tuple(np.asarray(v, dtype=np.float64) for v in systems), f)
    return _STAND_IN


ARCHIVED_PICKLE = _archived_pickle()


@pytest.fixture(scope="session")
def ckpt_path():
    if not os.path.exists(CKPT):
        pytest.skip("checkpoint 216696 not present")
    return CKPT


@pytest.fixture(scope="session")
def legacy_onnx_path():
    if not os.path.exists(LEGACY_ONNX):
        pytest.skip("legacy onnx not present")
    return LEGACY_ONNX


@pytest.fixture(scope="session")
def model216696(ckpt_path):
    import model
    torch.manual_seed(0)
    return model.load_checkpoint(ckpt_path, device="cpu")


@pytest.fixture(scope="session")
def legacy_model216696(ckpt_path):
    from tests.legacy import legacy_models
    lm = legacy_models()
    m = lm.TransformerModel(n_dims=5, n_positions=1024, n_embd=256, n_layer=12, n_head=8)
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = {k.replace("module.", "", 1): v for k, v in ck["model_state_dict"].items()}
    m.load_state_dict(sd)
    return m.eval()


@pytest.fixture(scope="session")
def rng():
    return np.random.default_rng(12345)
