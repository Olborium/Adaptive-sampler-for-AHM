"""Fit the V1 predictor on labelled fields; test outcomes never select a model."""
from pathlib import Path
import argparse
import json
import math
import signal
import time

import numpy as np
import torch

from common import (CrossingNet, binomial_loss, load_data, load_model,
                    save_checkpoint, sha256, write_json)

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE/"data/guide0.02.npz")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=HERE/"settings.json")
    parser.add_argument("--epochs", type=int, help="Override total epoch limit, including resumed epochs")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--warm-start", type=Path, help="Initialize weights; start a new optimizer")
    choice.add_argument("--resume", action="store_true", help="Continue this output's latest completed epoch")
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    required = {"seed", "epochs", "patience", "batch", "threads", "learning_rate",
                "weight_decay", "gradient_clip"}
    if set(cfg) != required:
        raise ValueError("Unexpected or missing training settings")
    if not all(isinstance(cfg[k], int) and cfg[k] > 0 for k in
               ("epochs", "patience", "batch", "threads")) or not 1 <= cfg["threads"] <= 5:
        raise ValueError("Positive integer budgets and 1--5 threads required")
    if not isinstance(cfg["seed"], int) or cfg["seed"] < 0:
        raise ValueError("Seed must be a nonnegative integer")
    if not all(math.isfinite(cfg[k]) and cfg[k] > 0 for k in
               ("learning_rate", "gradient_clip")) or not math.isfinite(cfg["weight_decay"]) or cfg["weight_decay"] < 0:
        raise ValueError("Invalid optimizer settings")
    torch.set_num_threads(cfg["threads"])
    torch.set_num_interop_threads(1)
    torch.manual_seed(cfg["seed"])
    data = load_data(args.data)
    x = torch.from_numpy(data["x"])
    k = torch.as_tensor(data["K"], dtype=torch.float64)
    m = torch.as_tensor(data["M"], dtype=torch.float64)
    train = torch.from_numpy(np.flatnonzero(data["split"] == "train"))
    validation = torch.from_numpy(np.flatnonzero(data["split"] == "validation"))
    if not k[train].sum() > 0 or not k[validation].sum() > 0:
        raise ValueError("Training and validation need crossing evidence")
    # The baseline normalization and output bias use training records only.
    rms = float(torch.sqrt(x[train, :, :2].square().sum(-1).mean()))
    if not math.isfinite(rms) or rms <= 0:
        raise ValueError("Invalid training RMS")
    model = CrossingNet(x.shape[1], float(data["L"]), rms)
    baseline_p = float((k[train].sum()+.5)/(m[train].sum()+1))
    with torch.no_grad():
        model.head2.bias.fill_(math.log(baseline_p/(1-baseline_p)))
    parent = None
    if args.warm_start:
        initial, _ = load_model(args.warm_start)
        if (initial.nx, initial.length) != (model.nx, model.length):
            raise ValueError("Warm-start geometry mismatch")
        model.rms = initial.rms
        model.load_state_dict(initial.state_dict())
        parent = sha256(args.warm_start)
    if not args.resume and args.out.exists() and any(args.out.iterdir()):
        raise ValueError("Use a new output directory, or --resume")
    args.out.mkdir(parents=True, exist_ok=True)
    decay = [p for name, p in model.named_parameters() if not name.endswith("bias")]
    biases = [p for name, p in model.named_parameters() if name.endswith("bias")]
    optimizer = torch.optim.AdamW([
        dict(params=decay, weight_decay=cfg["weight_decay"]),
        dict(params=biases, weight_decay=0)], lr=cfg["learning_rate"],
        betas=(.9, .999), eps=1e-8)
    first, stale, best_epoch = 0, 0, 0
    best_loss, best_model = float("inf"), None
    history = []
    if args.resume:
        old = torch.load(args.out/"latest.pt", map_location="cpu", weights_only=True)
        contract = {key: value for key, value in cfg.items() if key != "epochs"}
        if old["provenance"] != data["provenance"] or old["config"] != contract:
            raise ValueError("Resume data or training settings changed")
        if old["implementation_sha256"] != implementation_hashes():
            raise ValueError("Resume implementation changed")
        model.rms = old["rms"]
        model.load_state_dict(old["model"])
        optimizer.load_state_dict(old["optimizer"])
        torch.set_rng_state(old["rng"])
        first, stale = old["epoch"], old["stale"]
        best_epoch, best_loss, best_model = old["best_epoch"], old["best_loss"], old["best_model"]
        history, parent = old["history"], old["warm_start_sha256"]
    stop = False

    def request_stop(*_):
        nonlocal stop
        stop = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, request_stop)
    status = "epoch_limit"
    for epoch in range(first, cfg["epochs"]):
        if stop or stale >= cfg["patience"]:
            status = "interrupted" if stop else "early_stopping"
            break
        started = time.monotonic()
        model.train()
        total = 0.
        perm = train[torch.randperm(len(train))]
        for ids in perm.split(cfg["batch"]):
            optimizer.zero_grad(set_to_none=True)
            loss = binomial_loss(model(x[ids]), k[ids], m[ids])
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach()) * float(m[ids].sum())
        model.eval()
        with torch.no_grad():
            val_loss = sum(float(binomial_loss(model(x[ids]), k[ids], m[ids])) * float(m[ids].sum())
                           for ids in validation.split(cfg["batch"])) / float(m[validation].sum())
        if not math.isfinite(val_loss):
            raise RuntimeError("Nonfinite validation loss")
        history.append(dict(epoch=epoch+1, train_loss=total/float(m[train].sum()),
                            validation_loss=val_loss, seconds=time.monotonic()-started))
        if val_loss < best_loss:
            best_loss, best_epoch, stale = val_loss, epoch+1, 0
            best_model = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
        else:
            stale += 1
        # One authoritative file holds current and best weights plus optimizer/RNG.
        # A stopped process resumes from the last fully committed epoch.
        save_checkpoint(args.out/"latest.pt", dict(format="AHM_NN_V1", model=model.state_dict(),
            optimizer=optimizer.state_dict(), rng=torch.get_rng_state(), nx=model.nx,
            L=model.length, rms=model.rms, epoch=epoch+1, stale=stale,
            best_model=best_model, best_epoch=best_epoch, best_loss=best_loss,
            history=history, provenance=data["provenance"], warm_start_sha256=parent,
            config={key: value for key, value in cfg.items() if key != "epochs"},
            implementation_sha256=implementation_hashes()))
        write_json(args.out/"history.json", history)
        print(json.dumps(history[-1]), flush=True)
    if best_model is None:
        raise RuntimeError("No completed epoch; no selected model available")
    if stop:
        status = "interrupted"
    elif stale >= cfg["patience"]:
        status = "early_stopping"
    model.load_state_dict(best_model)
    save_checkpoint(args.out/"best.pt", dict(format="AHM_NN_V1", model=best_model, nx=model.nx, L=model.length,
        rms=model.rms, epoch=best_epoch, provenance=data["provenance"],
        warm_start_sha256=parent))
    model.export_native(args.out/"model.txt")
    with torch.no_grad():
        baseline = float(binomial_loss(torch.full_like(k[validation],
            math.log(baseline_p/(1-baseline_p))), k[validation], m[validation]))
    write_json(args.out/"fit.json", dict(status=status, config=cfg, epochs=len(history),
        best_epoch=best_epoch, best_validation=best_loss, constant_baseline_validation=baseline,
        rms=model.rms, provenance=data["provenance"], warm_start_sha256=parent,
        partitions={s: int(np.sum(data["split"] == s)) for s in ("train", "validation", "test")},
        test_used_for_selection=False))


def implementation_hashes():
    return {name: sha256(path) for name, path in (
        ("train.py", HERE/"train.py"), ("common.py", HERE/"common.py"),
        ("model.py", HERE.parent/"model.py"))}


if __name__ == "__main__":
    main()
