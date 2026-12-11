"""Evaluate a selected checkpoint on one fixed held-out partition, without fitting."""
from pathlib import Path
import argparse
import os
import subprocess
import tempfile

import numpy as np
import torch
from scipy.stats import rankdata

from common import ROOT, binomial_loss, load_data, load_model, sha256, write_json
from validate_nn import gauge_transform

HERE = Path(__file__).resolve().parent


def prediction_metrics(logits, counts, trials):
    probability = torch.sigmoid(torch.from_numpy(logits)).numpy()
    positive = counts > 0
    npos, nneg = int(positive.sum()), int((~positive).sum())
    auc = float((rankdata(probability)[positive].sum()-npos*(npos+1)/2)/(npos*nneg)) if npos and nneg else None
    bands = []
    for ids in np.array_split(np.argsort(probability, kind="stable"), min(10, len(probability))):
        bands.append(dict(records=len(ids), mean_prediction=float(probability[ids].mean()),
            observed_fraction=float(counts[ids].sum()/trials[ids].sum()), hits=int(counts[ids].sum())))
    return dict(records=len(counts), hit_records=npos, detected_hit_auc=auc,
        loss_per_trial=float(binomial_loss(torch.from_numpy(logits),
            torch.from_numpy(counts), torch.from_numpy(trials))), calibration=bands,
        note="Descriptive held-out metrics; correlated fields do not supply independent-binomial error bars.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT/"weights/T0.1_guide0.02/best.pt")
    parser.add_argument("--data", type=Path, default=HERE/"data/guide0.02.npz")
    parser.add_argument("--partition", choices=("validation", "test"), default="validation")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--cxx", default=os.environ.get("CXX", "c++"))
    args = parser.parse_args()
    if not 1 <= args.threads <= 5:
        raise ValueError("Use 1--5 CPU threads")
    torch.set_num_threads(args.threads)
    data = load_data(args.data)
    model, saved = load_model(args.checkpoint)
    if (model.nx, model.length) != (data["x"].shape[1], float(data["L"])):
        raise ValueError("Model/dataset geometry mismatch")
    ids = np.flatnonzero(data["split"] == args.partition)
    x = torch.from_numpy(data["x"][ids])
    with torch.no_grad():
        logits = torch.cat([model(batch) for batch in x.split(64)]).numpy()
        check = x[:16]
        expected = model(check).numpy()
        alpha = (.7 * torch.sin(torch.arange(model.nx, dtype=torch.float64)))[None, :].expand(len(check), -1)
        rotated = model(gauge_transform(check, alpha, model.length)).numpy()
        shifted = model(torch.roll(check, 17, 1)).numpy()
    np.testing.assert_allclose(rotated, expected, atol=1e-10, rtol=1e-8)
    np.testing.assert_allclose(shifted, expected, atol=1e-10, rtol=1e-8)
    with tempfile.TemporaryDirectory(prefix="ahm_nn_validate_") as temp:
        temp = Path(temp)
        model.export_native(temp/"model.txt")
        check.numpy().tofile(temp/"fields.f64")
        subprocess.run([args.cxx, "-O2", "-std=c++17", str(ROOT/"network.cpp"),
                        str(ROOT/"infer.cpp"), "-o", str(temp/"infer")], check=True)
        native = np.fromstring(subprocess.check_output([str(temp/"infer"),
            str(temp/"model.txt"), str(temp/"fields.f64")], text=True), sep="\n")
    np.testing.assert_allclose(native, expected, atol=1e-10, rtol=1e-8)
    result = prediction_metrics(logits, data["K"][ids].astype(float), data["M"][ids].astype(float))
    result.update(partition=args.partition, checkpoint_sha256=sha256(args.checkpoint),
        provenance=data["provenance"], checkpoint_label_set=saved.get("provenance", {}).get("label_set",
            saved.get("provenance", {}).get("oracle_contract", "not recorded")),
        export_checks=dict(fields=len(check), native_max_error=float(np.max(np.abs(native-expected))),
            gauge_max_error=float(np.max(np.abs(rotated-expected))),
            translation_max_error=float(np.max(np.abs(shifted-expected)))),
        scope="Predictor validation only, not equilibrium mixing, TST rate or GD-depth validation.")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print(f"{args.partition}: loss={result['loss_per_trial']:.8g}, AUC={result['detected_hit_auc']}")


if __name__ == "__main__":
    main()
