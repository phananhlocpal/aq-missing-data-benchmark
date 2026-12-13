"""Training and evaluation shared by every pipeline.

Loss: MAE on the observed future values of the target channels (standardized units).
Selection: checkpoint with the lowest validation sMAE on natural histories (no outage simulated on validation).
sMAE: per-target mean absolute error in train-standard-deviation units, averaged over targets (macro).
"""

import random
import time

import numpy as np
import torch

from .augment import sample_removal
from .scenarios import removal


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)


class Tensors:
    """Whole series on the device; windows are gathered by index (no DataLoader)."""

    def __init__(self, series, device):
        self.s = series
        self.device = device
        self.z = torch.from_numpy(series.z).to(device)
        self.cal = torch.from_numpy(series.calendar).to(device)
        self.tid = torch.from_numpy(series.target_ids).to(device)

    def batch(self, origins):
        o = torch.as_tensor(origins, device=self.device)
        win = o[:, None] - 96 + torch.arange(96, device=self.device)[None, :]
        lab = o[:, None] + torch.arange(self.s.horizon, device=self.device)[None, :]
        x = self.z[win]
        y = self.z[lab][:, :, self.tid]
        return x, ~torch.isnan(x), self.cal[win], y, ~torch.isnan(y)


def masked_mae(pred, y, ym):
    err = torch.where(ym, (pred - torch.nan_to_num(y)).abs(), torch.zeros_like(pred))
    return err.sum() / ym.sum().clamp_min(1)


@torch.no_grad()
def val_smae(model, tens, origins, batch):
    model.eval()
    nt = len(tens.s.targets)
    abs_sum, cnt = torch.zeros(nt, device=tens.device), torch.zeros(nt, device=tens.device)
    for i in range(0, len(origins), batch):
        x, m, cal, y, ym = tens.batch(origins[i:i + batch])
        pred = model(x, m, cal)[0][:, :, tens.tid]
        abs_sum += torch.where(ym, (pred - torch.nan_to_num(y)).abs(), 0.0).sum((0, 1))
        cnt += ym.sum((0, 1))
    use = cnt > 0
    return float((abs_sum[use] / cnt[use]).mean())


def fit(model, series, train_cfg, aug_cfg, device, out, seed, max_batches=None, aug_sampler="cpu", eval_batch=256):
    tens = Tensors(series, device)
    params = [p for p in model.parameters() if p.requires_grad]
    groups = model.param_groups(train_cfg["learning_rate"]) if hasattr(model, "param_groups") else [
        {"params": params, "lr": train_cfg["learning_rate"]}]
    opt = torch.optim.Adam(groups, weight_decay=train_cfg["weight_decay"])
    epochs = train_cfg["epochs"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    tr, va = series.origins("train"), series.origins("val")
    if max_batches:  # smoke tests only
        va = va[: 4 * train_cfg["batch_size"]]
    gen = torch.Generator().manual_seed(seed)
    # "cpu": the training-time outages are drawn from the CPU generator that also shuffles the batches;
    # "device": a separate generator on the training device (same distributions, much faster on GPU)
    aug_gen = gen if aug_sampler == "cpu" else torch.Generator(device=device).manual_seed(seed + 7919)
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    history, best, best_epoch, start = [], float("inf"), 0, time.time()
    c = len(series.columns)
    for epoch in range(1, epochs + 1):
        model.train()
        order = tr[torch.randperm(len(tr), generator=gen).numpy()]
        total, steps = 0.0, 0
        for i in range(0, len(order), train_cfg["batch_size"]):
            x, m, cal, y, ym = tens.batch(order[i:i + train_cfg["batch_size"]])
            if aug_cfg is not None:
                m = m & ~sample_removal(len(x), c, aug_cfg, aug_gen, device).to(device)
            pred = model(x, m, cal)[0][:, :, tens.tid]
            loss = masked_mae(pred, y, ym)
            if not torch.isfinite(loss):
                print(f"epoch {epoch} step {steps + 1} NON-FINITE loss {loss.item()}", flush=True)
                return {"history": history, "best_epoch": best_epoch, "best_val_smae": best,
                        "training_seconds": time.time() - start, "diverged": True, "diverged_epoch": epoch}
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, train_cfg["clip_grad_norm"])
            opt.step()
            total, steps = total + float(loss), steps + 1
            if max_batches and steps >= max_batches:
                break
        sched.step()
        score = val_smae(model, tens, va, eval_batch)
        history.append({"epoch": epoch, "train_loss": total / max(steps, 1), "val_smae": score})
        print(f"epoch {epoch} train {total / max(steps, 1):.4f} val sMAE {score:.4f}", flush=True)
        state = {k: v for k, v in model.state_dict().items()}
        if score < best:
            best, best_epoch = score, epoch
            torch.save(state, out / "checkpoints" / "best.pth")
    return {"history": history, "best_epoch": best_epoch, "best_val_smae": best, "training_seconds": time.time() - start}


@torch.no_grad()
def evaluate(model, series, split, scenario_names, device, batch=256, max_origins=None):
    """Per scenario: per-origin, per-target sums of |e| and e^2 (standardized), label counts, scored targets,
    plus the imputation error on removed-but-truly-observed target input entries (the window the forecaster
    receives versus the truth). Real-outage subsets are derived later from ``age0`` of the natural scenario."""
    model.eval()
    tens = Tensors(series, device)
    origins = series.origins(split)
    if max_origins:
        origins = origins[:max_origins]
    tid = series.target_ids
    out = {}
    for name in scenario_names:
        acc = {k: [] for k in ("abs", "sq", "count", "score", "imp_abs", "imp_count", "signed")}
        for i in range(0, len(origins), batch):
            o = origins[i:i + batch]
            x, m, cal, y, ym = tens.batch(o)
            rem_np, score_np = removal(series, name, o)
            rem = torch.from_numpy(rem_np).to(device)
            truth_obs = m.clone()
            m = m & ~rem
            pred, shown = model(x, m, cal)
            pred = pred[:, :, tens.tid]
            valid = ym & torch.from_numpy(score_np).to(device)[:, None, :]
            e = torch.where(valid, pred - torch.nan_to_num(y), torch.zeros_like(pred))
            acc["abs"].append(e.abs().sum(1).cpu().numpy().astype(np.float32))
            acc["sq"].append((e ** 2).sum(1).cpu().numpy().astype(np.float32))
            acc["signed"].append(e.sum(1).cpu().numpy().astype(np.float32))
            acc["count"].append(valid.sum(1).cpu().numpy().astype(np.int16))
            acc["score"].append(score_np)
            hidden = (rem & truth_obs)[:, :, tens.tid]
            if shown is not None:
                ie = torch.where(hidden, (shown[:, :, tens.tid] - torch.nan_to_num(x[:, :, tens.tid])).abs(), 0.0)
                acc["imp_abs"].append(ie.sum(1).cpu().numpy().astype(np.float32))
            else:
                acc["imp_abs"].append(np.full((len(o), len(tid)), np.nan, np.float32))
            acc["imp_count"].append(hidden.sum(1).cpu().numpy().astype(np.int16))
        arrays = {k: np.concatenate(v) for k, v in acc.items()}
        if name == "natural":
            arrays["age0"] = series.age[origins - 1][:, tid].astype(np.int32)  # hours since last real obs at origin
        arrays["origins"] = origins
        out[name] = arrays
    return out


def summarize(arrays, series):
    """sMAE (macro over targets), PM2.5 MAE / RMSE in ug/m3 (macro over PM2.5 targets), imputation sMAE."""
    a, sq, n = arrays["abs"].sum(0), arrays["sq"].sum(0), arrays["count"].sum(0).astype(np.float64)
    use = n > 0
    scale = series.scale[series.target_ids]
    pm = np.array([v == "PM2.5" for v in series.target_variables()]) & use
    ia = np.nan if np.isnan(arrays["imp_abs"]).all() else float(arrays["imp_abs"].sum())
    ic = arrays["imp_count"].sum()
    return {
        "smae": float((a[use] / n[use]).mean()) if use.any() else None,
        "bias_z": float((arrays["signed"].sum(0)[use] / n[use]).mean()) if use.any() else None,
        "pm25_mae": float((a[pm] / n[pm] * scale[pm]).mean()) if pm.any() else None,
        "pm25_rmse": float((np.sqrt(sq[pm] / n[pm]) * scale[pm]).mean()) if pm.any() else None,
        "labels": int(n.sum()),
        "imputation_smae": float(ia / ic) if ic > 0 and np.isfinite(ia) else None,
    }
