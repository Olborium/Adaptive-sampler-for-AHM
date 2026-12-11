"""Shared dataset/checkpoint I/O for the minimal V1 training tools."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from model import CrossingNet


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def save_checkpoint(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def load_data(path):
    """Keep the supplied partitions; do not randomly split related fields."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        required = {"x", "K", "M", "ids", "groups", "split", "epsilon", "L",
                    "T", "gd_depth", "oracle_contract"}
        if not required.issubset(archive.files):
            raise ValueError(f"Missing dataset fields: {required-set(archive.files)}")
        data = {key: archive[key].copy() for key in required}
    x = data["x"] = np.asarray(data["x"], dtype=np.float64)
    n = len(x)
    if x.ndim != 3 or x.shape[2] != 3 or x.shape[1] < 4 or not np.isfinite(x).all():
        raise ValueError("Expected finite coordinates [records, sites, 3]")
    for key in ("K", "M", "ids", "groups", "split"):
        if data[key].shape != (n,):
            raise ValueError(f"Invalid shape for {key}")
    k, m = data["K"], data["M"]
    if not (np.isfinite(k).all() and np.all(k == np.floor(k)) and
            np.all(m == 16) and np.all((k >= 0) & (k <= m))):
        raise ValueError("Require integer counts 0 <= K <= M and fixed M=16")
    splits = ("train", "validation", "test")
    if not np.isin(data["split"], splits).all():
        raise ValueError("Unknown partition name")
    for split in splits:
        if not np.any(data["split"] == split):
            raise ValueError(f"Empty {split} partition")
    for key in ("ids", "groups"):
        sets = [set(data[key][data["split"] == s].tolist()) for s in splits]
        if any(sets[i] & sets[j] for i in range(3) for j in range(i)):
            raise ValueError(f"Train/validation/test leakage in {key}")
    for key in ("epsilon", "L", "T", "gd_depth"):
        if data[key].ndim != 0 or not np.isfinite(data[key]) or float(data[key]) <= 0:
            raise ValueError(f"Invalid {key}")
    contract = str(data["oracle_contract"].item())
    if contract not in ("training_reference_v1", "gauge_covariant_finite_depth"):
        raise ValueError("Unknown label-set identifier")
    data["provenance"] = dict(data_sha256=sha256(path), T=float(data["T"]),
        guide=float(data["epsilon"]), gd_depth=float(data["gd_depth"]),
        oracle_contract=contract, probe_count=16)
    return data


def load_model(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("format") != "AHM_NN_V1":
        raise ValueError("Only V1 checkpoints are supported")
    model = CrossingNet(saved["nx"], saved["L"], saved["rms"])
    model.load_state_dict(saved["model"], strict=True)
    model.eval()
    return model, saved


def binomial_loss(logits, counts, trials):
    """Per-probe negative log likelihood; keep failures without class balancing."""
    return (counts * torch.nn.functional.softplus(-logits) +
            (trials-counts) * torch.nn.functional.softplus(logits)).sum() / trials.sum()
