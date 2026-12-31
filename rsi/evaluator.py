"""Locked, single-candidate worker. Invoke as python -m rsi.evaluator."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import sys
import time
import traceback
from pathlib import Path

for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from . import diagnostics
from .config import DEFAULT, load_config, read_json, sha256_file, validate_seeds
from .data import MODALITIES, feature_dims, load_splits, manifest
from .metrics import aggregate, msa_metrics, objective
from .sandbox import load_recipe, protected_hashes, restrict_cpu_worker, static_check

INPUTS = (*MODALITIES, "mask")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def as_tensors(part, device):
    return {k: torch.as_tensor(part[k], device=device) for k in (*INPUTS, "label")}


def forward(model, data, idx, drop=None):
    inputs = [data[k][idx] for k in INPUTS]
    if drop:
        inputs[INPUTS.index(drop)] = torch.zeros_like(inputs[INPUTS.index(drop)])
    out = model(*inputs)
    if (
        not isinstance(out, dict)
        or not isinstance(out.get("pred"), torch.Tensor)
        or out["pred"].shape != (len(idx),)
    ):
        raise ValueError("Expected a dictionary with pred of shape (batch,)")
    return out


@torch.inference_mode()
def predict(model, data, bs, drop=None):
    model.eval()
    idx = torch.arange(len(data["label"]), device=data["label"].device)
    values = torch.cat([forward(model, data, i, drop)["pred"].clone() for i in idx.split(bs)])
    if not torch.isfinite(values).all():
        raise FloatingPointError("Nonfinite predictions")
    return values.cpu().to(torch.float64).numpy()


def train_one(code, dims, data, tensors, ev, seed, device):
    started = time.monotonic()
    seed_all(seed)
    # Each seed receives a fresh namespace. No candidate sees a validation label.
    recipe = load_recipe(code)
    cfg = copy.deepcopy(recipe.CONFIG)
    bs = min(512, max(4, int(cfg["batch_size"])))
    epochs = min(int(cfg["epochs"]), ev["max_epochs"])
    patience = max(1, int(cfg["patience"]))
    clip = float(cfg["grad_clip"])
    if epochs < 1 or not math.isfinite(clip) or clip <= 0:
        raise ValueError("Invalid epochs or grad_clip")
    cfg.update(batch_size=bs, epochs=epochs, patience=patience)
    logged_cfg = copy.deepcopy(cfg)
    model = recipe.build_model(dict(dims), cfg)
    if not isinstance(model, torch.nn.Module):
        raise TypeError("build_model must return nn.Module")
    params = list(torch.nn.Module.parameters(model))
    count = sum(p.numel() for p in params)
    if count > ev["max_params"] or not count:
        raise ValueError(f"Parameter count {count} outside 1..{ev['max_params']}")
    model.to(device)
    if hasattr(recipe, "build_optimizer"):
        opt = recipe.build_optimizer(model, cfg)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    if not isinstance(opt, torch.optim.Optimizer):
        raise TypeError("Invalid optimizer")
    n = len(data["train"]["label"])
    scheduler = (
        recipe.build_scheduler(opt, cfg, math.ceil(n / bs), epochs)
        if hasattr(recipe, "build_scheduler")
        else None
    )
    generator = torch.Generator(device="cpu").manual_seed(seed)
    best_score, best_epoch, state = -math.inf, 0, None
    trace = []
    reason = "epochs"
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        timed_out = False
        for idx in torch.randperm(n, generator=generator).split(bs):
            if time.monotonic() - started > ev["time_limit_per_seed"]:
                timed_out = True
                break
            idx = idx.to(device)
            opt.zero_grad(set_to_none=True)
            out = forward(model, tensors["train"], idx)
            loss = recipe.compute_loss(out, tensors["train"]["label"][idx], cfg, epoch)
            if not torch.is_tensor(loss) or loss.ndim != 0:
                raise ValueError("Expected scalar loss")
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, clip, error_if_nonfinite=True)
            opt.step()
            if scheduler is not None:
                scheduler.step()
            total += loss.detach().item() * len(idx)
        if timed_out:
            reason = "time_limit"
            break
        valid = msa_metrics(predict(model, tensors["valid"], bs), data["valid"]["label"])
        score = objective(valid, ev["objective"])
        trace.append({"epoch": epoch, "loss": total / n, "score": score})
        if score > best_score:
            best_score, best_epoch = score, epoch
            state = copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= patience:
            reason = "patience"
            break
    if state is None:
        raise TimeoutError("No epoch finished before the time limit")
    model.load_state_dict(state)
    pred = predict(model, tensors["valid"], bs)
    valid = msa_metrics(pred, data["valid"]["label"])
    if not math.isclose(objective(valid, ev["objective"]), best_score, abs_tol=1e-6):
        raise ValueError("Restored model changed validation score. Check stochastic inference.")
    train = msa_metrics(predict(model, tensors["train"], bs), data["train"]["label"])
    drops = {k: predict(model, tensors["valid"], bs, k) for k in MODALITIES}
    result = {
        "seed": seed,
        "score": best_score,
        "valid": valid,
        "train": train,
        "best_epoch": best_epoch,
        "epochs_run": len(trace),
        "trace": trace,
        "stop_reason": reason,
        "valid_pred": pred.tolist(),
        "ablation_pred": {name: p.tolist() for name, p in drops.items()},
    }
    if "test" in tensors:
        ptest = predict(model, tensors["test"], bs)
        result["test"] = msa_metrics(ptest, data["test"]["label"])
        result["test_score"] = objective(result["test"], ev["objective"])
        result["test_pred"] = ptest.tolist()
    result["seconds"] = time.monotonic() - started
    return result, (pred, drops), count, logged_cfg


def check_final_access(run, recipe, config, seeds):
    if run is None:
        raise PermissionError("Use final_test.py with a sealed run")
    run = Path(run).resolve()
    summary = read_json(run / "summary.json")
    if summary["status"] != "complete" or not summary["protected_files_intact"]:
        raise PermissionError("Search is incomplete or invalid")
    for filename, digest in summary["sealed"].items():
        if sha256_file(run / filename) != digest:
            raise PermissionError(f"Run was modified: {filename}")
    if protected_hashes() != read_json(run / "protected_hashes.json"):
        raise PermissionError("Evaluator version differs from search")
    if Path(config).resolve() != (run / "config.yaml").resolve():
        raise PermissionError("Use the original run configuration")
    if set(seeds) & set(load_config(config)["eval"]["seeds"]):
        raise PermissionError("Test seeds must be fresh")
    selected = read_json(run / "selection.json")
    if selected["summary_sha256"] != sha256_file(run / "summary.json"):
        raise PermissionError("Summary changed after final selection")
    entries = [json.loads(s) for s in (run / "archive.jsonl").read_text().splitlines()]
    if len(entries) != load_config(config)["loop"]["iterations"] + 1:
        raise PermissionError("Search budget has not been completed")
    eligible = {
        f"nodes/{n['id']:04d}/recipe.py": n["artifacts"]["recipe.py"]
        for n in entries
        if n["status"] in ("accepted", "rejected")
    }
    if selected["seeds"] != seeds:
        raise PermissionError("Final seeds differ from the sealed selection")
    for name, digest in selected["recipes"].items():
        if (
            eligible.get(name) == digest
            and Path(recipe).resolve() == (run / name).resolve()
            and sha256_file(recipe) == digest
        ):
            return
    raise PermissionError("Recipe is not in the final selection")


def evaluate(args):
    cfg = load_config(args.config, args.set)
    ev = cfg["eval"]
    seeds = ev["seeds"] if args.seeds is None else args.seeds
    validate_seeds(seeds)
    splits = ["train", "valid"]
    if args.final_test:
        if args.set:
            raise PermissionError("No configuration changes allowed for final evaluation")
        check_final_access(args.run, args.recipe, args.config, seeds)
        splits.append("test")
    code = Path(args.recipe).read_text(encoding="utf-8")
    ok, reason = static_check(code)
    if not ok:
        raise ValueError(reason)
    path = cfg["data"]["path"]
    info = manifest(path)
    if "manifest_sha256" in cfg["data"]:
        digest = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()
        if digest != cfg["data"]["manifest_sha256"]:
            raise ValueError("Dataset changed after launch")
    data = load_splits(path, splits)
    dims = feature_dims(data)
    device = ev["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() and not ev.get("require_isolation") else "cpu"
    device = torch.device(device)
    if device.type != "cpu" and ev.get("require_isolation"):
        raise ValueError("Required OS worker isolation is supported on CPU only")
    torch.set_num_threads(ev.get("threads", 1))
    tensors = {k: as_tensors(s, device) for k, s in data.items()}
    # Preload optimizer internals before locking access to the interpreter's libraries.
    import torch._dynamo as _dynamo  # noqa: F401

    # PyTorch pre-generates a remote-module template and registers an atexit
    # cleanup hook. The candidate cannot use distributed APIs. Release that
    # temporary directory now, before the filesystem becomes read-only.
    remote = sys.modules.get("torch.distributed.nn.jit.instantiator")
    tmp = getattr(remote, "_TEMP_DIR", None)
    if tmp is not None and device.type == "cpu":
        tmp.cleanup()
    confinement = (
        restrict_cpu_worker(ev.get("require_isolation", False))
        if device.type == "cpu"
        else "process-only"
    )
    rows, predictions = [], []
    params = recipe_config = None
    for seed in seeds:
        row, pred, count, rcfg = train_one(code, dims, data, tensors, ev, seed, device)
        if rows and (count != params or rcfg != recipe_config):
            raise ValueError("Recipe architecture or CONFIG varies between seeds")
        params, recipe_config = count, rcfg
        rows.append(row)
        predictions.append(pred)
    valid = [r["valid"] for r in rows]
    scores = [r["score"] for r in rows]
    output = {
        "status": "ok",
        "objective": ev["objective"],
        "seeds": seeds,
        "score_mean": float(np.mean(scores)),
        "score_std": float(np.std(scores)),
        "scores": scores,
        "valid_mean": aggregate(valid),
        "valid_std": aggregate(valid, np.std),
        "n_params": params,
        "recipe_config": recipe_config,
        "diagnostics": diagnostics.summarize(data["train"], data["valid"], rows, predictions),
        "per_seed": rows,
        "device": str(device),
        "isolation": confinement,
        "loaded_splits": splits,
        "dataset_kind": info["kind"],
        "source_sha256": info["source_sha256"],
        "recipe_sha256": hashlib.sha256(code.encode()).hexdigest(),
    }
    for key in ("valid", "test"):
        if key in data:
            output[key + "_labels"] = data[key]["label"].tolist()
            output[key + "_groups"] = data[key]["group"].tolist()
    if args.final_test:
        test = [r["test"] for r in rows]
        ts = [r["test_score"] for r in rows]
        output.update(
            test_mean=aggregate(test),
            test_std=aggregate(test, np.std),
            test_score_mean=float(np.mean(ts)),
            test_score_std=float(np.std(ts)),
        )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--config", default=DEFAULT)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--set", nargs="*")
    parser.add_argument("--final-test", action="store_true")
    parser.add_argument("--run")
    args = parser.parse_args()
    start = time.monotonic()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("w", encoding="utf-8") as f:
        try:
            with threadpool_limits(limits=1):
                result = evaluate(args)
            result["eval_time"] = time.monotonic() - start
            payload = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
        except BaseException as exc:
            payload = json.dumps(
                {
                    "status": "error",
                    "error_type": type(exc).__name__,
                    "error": traceback.format_exc()[-3000:],
                    "eval_time": time.monotonic() - start,
                }
            )
        f.write(payload + "\n")


if __name__ == "__main__":
    main()
