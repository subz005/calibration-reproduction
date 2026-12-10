"""Train ResNets and cache their validation and test logits.

    python -m src.train                           # every run, main result first
    python -m src.train --configs c100_r56        # one config, all its seeds
    python -m src.train --smoke                   # tiny synthetic run of everything

Running it again skips finished runs and resumes interrupted ones.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.config import ORDER, load_config, smoke_config
from src.data import augment, channel_stats, load_dataset
from src.models import resnet


def lr_at(epoch, cfg):
    """Step schedule: 10x drops at 50% and 75% of training, the paper's proportions."""
    if epoch < cfg.warmup_epochs:
        return cfg.lr * 0.1
    return cfg.lr * 0.1 ** ((epoch >= cfg.epochs * 0.5) + (epoch >= cfg.epochs * 0.75))


def _replace(path, write):
    """Write to a temporary file first, so a killed session never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        write(f)
    os.replace(tmp, path)


def _require_same(saved, cfg, path):
    if saved != cfg.settings():
        raise RuntimeError(f"{path} was made with different settings. Delete it, or give the config a new name.")


@torch.no_grad()
def _logits(model, x, normalise):
    model.eval()
    return torch.cat([model(normalise(b)).float().cpu() for b in x.split(1000)]).numpy()


def run(cfg, seed, root, deadline=None):
    """Train one model and return its logits file, or None if the deadline stopped it early."""
    root = Path(root)
    out = root / "logits" / f"{cfg.name}_s{seed}.npz"
    ckpt_path = root / "checkpoints" / f"{cfg.name}_s{seed}.pt"
    if out.exists():
        with np.load(out) as d:
            _require_same(json.loads(str(d["settings"])), cfg, out)
        return out
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True) if ckpt_path.exists() else None
    if ckpt:
        _require_same(ckpt["settings"], cfg, ckpt_path)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(seed)
    data = load_dataset(cfg.dataset, cfg.n_val, seed)
    mean, std = (s.to(dev) for s in channel_stats(data.x_train))
    x_train, y_train = data.x_train.to(dev), data.y_train.to(dev)

    def normalise(x):
        return (x.to(dev).float() / 255 - mean) / std

    model = resnet(cfg.depth, data.num_classes).to(dev)
    opt = torch.optim.SGD(model.parameters(), cfg.lr, cfg.momentum, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler(dev.type, enabled=amp)
    rng = torch.Generator(dev).manual_seed(seed)
    start, history = 0, []
    if ckpt:
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        scaler.load_state_dict(ckpt["scaler"])
        rng.set_state(ckpt["rng"])
        start, history = ckpt["epoch"], ckpt["history"]
        print(f"{cfg.name} seed {seed}: resuming after epoch {start}", flush=True)

    for epoch in range(start, cfg.epochs):
        began = time.time()
        for group in opt.param_groups:
            group["lr"] = lr_at(epoch, cfg)
        model.train()
        loss_sum = torch.zeros((), device=dev)
        right = torch.zeros((), device=dev)
        for idx in torch.randperm(len(x_train), generator=rng, device=dev).split(cfg.batch_size):
            x, y = augment(normalise(x_train[idx]), rng), y_train[idx]
            with torch.autocast(dev.type, enabled=amp):
                z = model(x)
                loss = F.cross_entropy(z, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            loss_sum += loss.detach() * len(idx)
            right += (z.argmax(1) == y).sum()
        mean_loss, accuracy = loss_sum.item() / len(x_train), right.item() / len(x_train)
        if not math.isfinite(mean_loss):
            raise RuntimeError(f"{cfg.name} seed {seed}: training diverged at epoch {epoch + 1}")
        history.append([mean_loss, accuracy])
        print(f"{cfg.name} seed {seed} epoch {epoch + 1}/{cfg.epochs} loss {mean_loss:.3f} "
              f"train acc {accuracy:.3f} ({time.time() - began:.0f}s)", flush=True)

        done = epoch + 1
        stopping = deadline is not None and time.time() >= deadline and done < cfg.epochs
        if stopping or done % cfg.checkpoint_every == 0 or done == cfg.epochs:
            state = {
                "settings": cfg.settings(), "epoch": done, "history": history, "model": model.state_dict(),
                "opt": opt.state_dict(), "scaler": scaler.state_dict(), "rng": rng.get_state(),
            }
            _replace(ckpt_path, lambda f: torch.save(state, f))
        if stopping:
            print(f"{cfg.name} seed {seed}: time limit reached, saved after epoch {done}", flush=True)
            return None

    arrays = {
        "logits_val": _logits(model, data.x_val, normalise), "labels_val": data.y_val.numpy(),
        "logits_test": _logits(model, data.x_test, normalise), "labels_test": data.y_test.numpy(),
        "val_idx": data.val_idx, "history": np.array(history), "settings": json.dumps(cfg.settings()),
    }
    if not all(np.isfinite(arrays[k]).all() for k in ("logits_val", "logits_test")):
        raise RuntimeError(f"{cfg.name} seed {seed}: training diverged, logits are not finite")
    _replace(out, lambda f: np.savez_compressed(f, **arrays))
    return out


def list_jobs(configs, seeds):
    return [(c, s) for c in configs for s in (load_config(c).seeds if seeds is None else seeds)]


def shard(jobs, spec):
    """'0/2' is every second job starting from the first, for running one process per GPU."""
    i, n = map(int, spec.split("/"))
    if not 0 <= i < n:
        raise ValueError(f"bad shard {spec!r}")
    return jobs[i::n]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--configs", nargs="+", default=ORDER, choices=ORDER)
    p.add_argument("--seeds", nargs="+", type=int, help="default: the seeds in each config")
    p.add_argument("--shard", default="0/1", help="i/n: run every n-th job, starting at i")
    p.add_argument("--max-hours", type=float, help="save and stop cleanly after this long")
    p.add_argument("--smoke", action="store_true", help="tiny synthetic run into results_smoke/")
    a = p.parse_args()
    deadline = time.time() + a.max_hours * 3600 if a.max_hours else None
    root = "results_smoke" if a.smoke else "results"
    for name, seed in shard(list_jobs(a.configs, a.seeds), a.shard):
        cfg = load_config(name)
        if a.smoke:
            cfg = smoke_config(cfg)
            if a.seeds is None and seed not in cfg.seeds:
                continue
        if run(cfg, seed, root, deadline) is None or (deadline and time.time() >= deadline):
            print("Time limit reached. Run the same command again to continue.")
            return
    print("All requested runs are finished.")


if __name__ == "__main__":
    main()
