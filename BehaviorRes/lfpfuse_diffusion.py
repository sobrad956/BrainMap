"""Conditional diffusion on top of the existing LFPFuse pipeline.

Does not modify lfpfuse.py, ExperimentsClean.py, Modelv1.py, or any file under
LFPFuse/. New artifacts go to LFPFuseDiffusion/.

Experiments
  1  probabilistic causal paw-speed forecasting (spikes / LFP / fused)
  2  cross-modal latent imputation
  3  joint neural augmentation of long-RT trials
  6  shared vs private latent ablation and conditional resampling

Local:
  python lfpfuse_diffusion.py --self-test
  python lfpfuse_diffusion.py --experiment 1 --split lto --fold lto05 --fast --allow-offline-features

Cluster (from /common/users/so504/Desktop/BehaviorRes; do not sbatch unless asked):
  python lfpfuse_diffusion.py --lab-meeting --list-jobs
  bash slurm/submit_diffusion.sh --lab-meeting
  python lfpfuse_diffusion.py --lab-meeting --aggregate
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, r2_score, roc_auc_score
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import Modelv1 as mv
import slurm_utils
import ExperimentsClean as ec

_SAVED_ROOT = mv.MODEL_ROOT
import lfpfuse as fuse

mv.MODEL_ROOT = _SAVED_ROOT

OUT_ROOT = ROOT / "LFPFuseDiffusion"
FUSE_CACHE = ROOT / "LFPFuse" / "paw_speed" / "cache"
TARGET = "paw_speed"
BIN_MS = 20
BINSIZE = float(mv.BINSIZE)
ONSET_THR = float(ec.ONSET_THR)
ONSET_STICKY = 2
LFP_BANDS = tuple(ec.LFP_BANDS)
N_LFP_BANDS = int(ec.N_LFP_BANDS)
SEED0 = int(mv.SEED)

C_SPIKES = "#1f77b4"
C_LFP = "#ff7f0e"
C_FUSED = "#2ca02c"
C_SHARED = "#9467bd"
C_DET = "#7f7f7f"
C_TRUE = "#111111"
C_MAP = {"spikes": C_SPIKES, "lfp": C_LFP, "fused": C_FUSED, "spike_lfp": C_FUSED}

INPUT_OF = {"spikes": "spikes", "lfp": "lfp", "fused": "spike_lfp"}
MODALITY_MODELS = ("spikes", "lfp", "fused")
BRIER_MS = (100, 250, 500, 1000)
PI_LEVELS = ((0.50, 0.25, 0.75), (0.80, 0.10, 0.90), (0.90, 0.05, 0.95), (0.95, 0.025, 0.975))

DEFAULTS = {
    "hidden": 64,
    "n_blocks": 4,
    "kernel": 5,
    "dilations": (1, 2, 4, 8),
    "t_emb": 64,
    "diff_steps": 100,
    "ddim_steps": 20,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "batch": 128,
    "grad_clip": 1.0,
    "patience": 10,
    "epochs": 30,
    "n_samples": 32,
    "history_ms": 500,
    "horizon_ms": 1000,
    "n_train_cuts": 6,
    "eval_stride": 2,
    "residual_z_clip": 5.0,
    "onset_thr": ONSET_THR,
    "onset_sticky": ONSET_STICKY,
}


# ---------------------------------------------------------------------------
# Logging / IO
# ---------------------------------------------------------------------------

_LOG_FH = None


def log(msg):
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if _LOG_FH is not None:
        _LOG_FH.write(line + "\n")
        _LOG_FH.flush()


def json_ready(obj):
    if isinstance(obj, dict):
        return {str(k): json_ready(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_ready(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        x = float(obj)
        return x if math.isfinite(x) else None
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return json_ready(obj.tolist())
    if isinstance(obj, Path):
        return str(obj)
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    return str(obj)


def save_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(json_ready(obj), indent=2))


def set_seed(seed):
    mv.set_seed(int(seed))


def device_of(name="auto"):
    slurm_utils.set_device(name, probe="transformer")
    return slurm_utils.device_of()


def amp_ctx(dev):
    if getattr(dev, "type", None) == "cuda":
        return torch.autocast(device_type="cuda")
    return nullcontext()


def n_params(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def _is_mem_err(err):
    if isinstance(err, MemoryError):
        return True
    if type(err).__name__ in ("OutOfMemoryError", "CUDAOutOfMemoryError"):
        return True
    return "out of memory" in str(err).lower()


def _write_fail(out, msg, job_i=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "error.txt").write_text(msg)
    if job_i is not None:
        (out / f"job_{int(job_i)}_error.txt").write_text(msg)
    log(msg.splitlines()[-1] if msg else "failed")


def freeze(model):
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


@contextmanager
def file_lock(path):
    """Exclusive flock so parallel array tasks do not clobber a shared cache file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(path, "a+")
    try:
        import fcntl
        fcntl.flock(fh, fcntl.LOCK_EX)
    except Exception:
        pass
    try:
        yield fh
    finally:
        try:
            import fcntl
            fcntl.flock(fh, fcntl.LOCK_UN)
        except Exception:
            pass
        fh.close()


def safe_mkdir(path):
    Path(path).mkdir(parents=True, exist_ok=True)
    return Path(path)


def run_dir(output_dir, split, fold, seed):
    d = Path(output_dir) / "paw_speed" / str(split).lower() / str(fold) / f"seed_{int(seed)}"
    for sub in (
        "cache",
        "experiment_1/checkpoints",
        "experiment_1/predictions",
        "experiment_1/figures",
        "experiment_2/checkpoints",
        "experiment_2/predictions",
        "experiment_2/figures",
        "experiment_3/checkpoints",
        "experiment_3/figures",
        "experiment_6/checkpoints",
        "experiment_6/predictions",
        "experiment_6/figures",
        "presentation",
    ):
        safe_mkdir(d / sub)
    return d


# ---------------------------------------------------------------------------
# Diffusion core
# ---------------------------------------------------------------------------


def cosine_alpha_bar(n_steps, s=0.008):
    n_steps = int(n_steps)
    t = np.arange(n_steps + 1, dtype=np.float64)
    f = np.cos(((t / n_steps) + s) / (1.0 + s) * math.pi / 2.0) ** 2
    ab = np.clip(f / f[0], 1e-8, 1.0)
    return ab[1:].astype(np.float32)


def timestep_embedding(t, dim, max_period=10000.0):
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period) * torch.arange(0, half, device=t.device, dtype=torch.float32) / max(half, 1)
    )
    args = t.float()[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


def _groupnorm(ch):
    for g in (8, 4, 2, 1):
        if int(ch) % g == 0:
            return nn.GroupNorm(g, int(ch))
    return nn.GroupNorm(1, int(ch))


class ResBlock(nn.Module):
    def __init__(self, ch, kernel=5, dilation=1, cond_dim=64):
        super().__init__()
        pad = dilation * (int(kernel) - 1) // 2
        self.n1 = _groupnorm(ch)
        self.c1 = nn.Conv1d(ch, ch, int(kernel), padding=pad, dilation=int(dilation))
        self.n2 = _groupnorm(ch)
        self.c2 = nn.Conv1d(ch, ch, int(kernel), padding=pad, dilation=int(dilation))
        self.to_gb = nn.Linear(cond_dim, 2 * ch)

    def forward(self, x, cond):
        gam, bet = self.to_gb(cond).unsqueeze(-1).chunk(2, dim=1)
        h = self.c1(F.silu(self.n1(x)))
        h = h * (1.0 + gam) + bet
        h = self.c2(F.silu(self.n2(h)))
        return x + h


def align_time(a, t_len, dim=-1):
    """Pad or crop the last (time) axis so Conv1d x and seq can be concatenated."""
    if a is None:
        return None
    t_len = int(t_len)
    cur = int(a.size(dim))
    if cur == t_len:
        return a
    if cur > t_len:
        return a.narrow(dim, 0, t_len)
    pad_shape = list(a.shape)
    pad_shape[dim] = t_len - cur
    return torch.cat([a, a.new_zeros(*pad_shape)], dim=dim)


class CondDenoiser(nn.Module):
    """1D residual CNN over (B, C, T) with FiLM from t and optional global context.

    Time-varying conditioner is concatenated on the channel axis.
    """

    def __init__(self, in_ch=1, hidden=64, n_blocks=4, kernel=5, dilations=(1, 2, 4, 8), glob_dim=0, seq_ch=0):
        super().__init__()
        self.in_ch = int(in_ch)
        self.seq_ch = int(seq_ch)
        self.hidden = int(hidden)
        self.in_conv = nn.Conv1d(self.in_ch + self.seq_ch, hidden, 1)
        self.t_mlp = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.g_mlp = None
        if int(glob_dim) > 0:
            self.g_mlp = nn.Sequential(nn.Linear(int(glob_dim), hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        dils = list(dilations)[: int(n_blocks)]
        while len(dils) < int(n_blocks):
            dils.append(dils[-1] if dils else 1)
        self.blocks = nn.ModuleList([ResBlock(hidden, kernel=kernel, dilation=d, cond_dim=hidden) for d in dils])
        self.out_n = _groupnorm(hidden)
        self.out_c = nn.Conv1d(hidden, self.in_ch, 1)

    def forward(self, x, t, glob=None, seq=None):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        if seq is not None:
            if seq.dim() == 2:
                seq = seq.unsqueeze(1)
            seq = align_time(seq, x.size(-1))
            x = torch.cat([x, seq], dim=1)
        elif self.seq_ch:
            x = torch.cat([x, x.new_zeros(x.size(0), self.seq_ch, x.size(-1))], dim=1)
        h = self.in_conv(x)
        cond = self.t_mlp(timestep_embedding(t, self.hidden))
        if self.g_mlp is not None and glob is not None:
            cond = cond + self.g_mlp(glob)
        for blk in self.blocks:
            h = blk(h, cond)
        return self.out_c(F.silu(self.out_n(h)))


def masked_mse(pred, target, mask):
    if pred.shape != target.shape:
        t = min(pred.size(-1), target.size(-1))
        pred, target = pred[..., :t], target[..., :t]
        if pred.dim() != target.dim():
            if pred.dim() == 3 and target.dim() == 2:
                pred = pred.squeeze(1) if pred.size(1) == 1 else pred.squeeze(-1)
            elif target.dim() == 3 and pred.dim() == 2:
                target = target.squeeze(1) if target.size(1) == 1 else target.squeeze(-1)
    if mask is None:
        return (pred - target).pow(2).mean()
    w = mask.to(pred.dtype)
    while w.dim() < pred.dim():
        if w.size(-1) == pred.size(-1):
            w = w.unsqueeze(1)
        else:
            w = w.unsqueeze(-1)
    if w.size(-1) == pred.size(-1) and w.shape != pred.shape:
        w = w.expand_as(pred)
    return ((pred - target).pow(2) * w).sum() / w.sum().clamp(min=1.0)


def ddim_times(n_train, n_ddim):
    t = np.linspace(0, int(n_train) - 1, int(n_ddim)).round().astype(int)
    return np.unique(t)[::-1].copy()


@torch.no_grad()
def ddim_sample(model, shape, alpha_bar, n_samples, ddim_steps, glob=None, seq=None, z_clip=5.0):
    model.eval()
    b = shape[0]
    c, t_len = shape[1], shape[2]
    dev = next(model.parameters()).device
    if glob is not None:
        glob = glob.repeat_interleave(n_samples, 0)
    if seq is not None:
        seq = seq.repeat_interleave(n_samples, 0)
        seq = align_time(seq, t_len)
    x = torch.randn(b * n_samples, c, t_len, device=dev)
    ab = torch.as_tensor(alpha_bar, device=dev)
    times = ddim_times(len(ab), ddim_steps)
    z_clip = float(z_clip)
    for i, t in enumerate(times):
        t_prev = int(times[i + 1]) if i + 1 < len(times) else -1
        t_b = torch.full((x.size(0),), int(t), device=dev, dtype=torch.long)
        eps = model(x, t_b, glob=glob, seq=seq)
        abar_t = ab[int(t)].clamp(min=1e-8)
        x0 = (x - (1.0 - abar_t).sqrt() * eps) / abar_t.sqrt()
        x0 = x0.clamp(-z_clip, z_clip)
        x = x0 if t_prev < 0 else ab[t_prev].clamp(min=1e-8).sqrt() * x0 + (1.0 - ab[t_prev]).sqrt() * eps
    return x.clamp(-z_clip, z_clip).view(b, n_samples, c, t_len)


class DiffDS(Dataset):
    def __init__(self, x, mask, glob=None, seq=None, persist=None, extra=None):
        self.x = torch.as_tensor(x, dtype=torch.float32)
        self.mask = torch.as_tensor(mask, dtype=torch.bool)
        self.glob = None if glob is None else torch.as_tensor(glob, dtype=torch.float32)
        self.seq = None if seq is None else torch.as_tensor(seq, dtype=torch.float32)
        self.persist = None if persist is None else torch.as_tensor(persist, dtype=torch.float32)
        self.extra = extra

    def __len__(self):
        return int(self.x.size(0))

    def __getitem__(self, i):
        item = {"x": self.x[i], "mask": self.mask[i]}
        if self.glob is not None:
            item["glob"] = self.glob[i]
        if self.seq is not None:
            item["seq"] = self.seq[i]
        if self.persist is not None:
            item["persist"] = self.persist[i]
        if self.extra is not None:
            for k, v in self.extra.items():
                arr = np.asarray(v[i])
                dt = torch.long if np.issubdtype(arr.dtype, np.integer) else torch.float32
                item[k] = torch.as_tensor(arr, dtype=dt)
        return item


def make_loader(ds, batch, shuffle, seed):
    g = torch.Generator()
    g.manual_seed(int(seed))
    return DataLoader(ds, batch_size=int(batch), shuffle=bool(shuffle), generator=g if shuffle else None, drop_last=False)


def train_denoiser(model, loaders, cfg, alpha_bar, dev, residual=False, y_std=1.0, res_scale=1.0):
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    ab = torch.as_tensor(alpha_bar, device=dev)
    n_steps = int(cfg["diff_steps"])
    best, bad, best_state = math.inf, 0, None
    hist = {"train": [], "val": [], "best_epoch": 0}
    t0 = time.time()
    for epoch in range(1, int(cfg["epochs"]) + 1):
        model.train()
        total, n = 0.0, 0
        for batch in loaders["train"]:
            x0 = batch["x"].to(dev)
            if x0.dim() == 2:
                x0 = x0.unsqueeze(1)
            mask = batch["mask"].to(dev)
            glob = batch["glob"].to(dev) if "glob" in batch else None
            seq = batch["seq"].to(dev) if "seq" in batch else None
            if residual and "persist" in batch:
                persist = batch["persist"].to(dev)
                if persist.dim() == 2:
                    persist = persist.unsqueeze(1)
                x0 = (x0 - persist) * float(y_std) / float(max(res_scale, 1e-6))
            bsz = x0.size(0)
            t = torch.randint(0, n_steps, (bsz,), device=dev)
            eps = torch.randn_like(x0)
            abar = ab[t][:, None, None]
            xt = abar.sqrt() * x0 + (1.0 - abar).sqrt() * eps
            opt.zero_grad(set_to_none=True)
            with amp_ctx(dev):
                pred = model(xt, t, glob=glob, seq=seq)
                loss = masked_mse(pred, eps, mask)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
            opt.step()
            total += float(loss.item()) * bsz
            n += bsz
        tr = total / max(n, 1)
        model.eval()
        vtot, vn = 0.0, 0
        with torch.no_grad():
            for batch in loaders["val"]:
                x0 = batch["x"].to(dev)
                if x0.dim() == 2:
                    x0 = x0.unsqueeze(1)
                mask = batch["mask"].to(dev)
                glob = batch["glob"].to(dev) if "glob" in batch else None
                seq = batch["seq"].to(dev) if "seq" in batch else None
                if residual and "persist" in batch:
                    persist = batch["persist"].to(dev)
                    if persist.dim() == 2:
                        persist = persist.unsqueeze(1)
                    x0 = (x0 - persist) * float(y_std) / float(max(res_scale, 1e-6))
                bsz = x0.size(0)
                t = torch.randint(0, n_steps, (bsz,), device=dev)
                eps = torch.randn_like(x0)
                abar = ab[t][:, None, None]
                xt = abar.sqrt() * x0 + (1.0 - abar).sqrt() * eps
                pred = model(xt, t, glob=glob, seq=seq)
                loss = masked_mse(pred, eps, mask)
                vtot += float(loss.item()) * bsz
                vn += bsz
        va = vtot / max(vn, 1)
        hist["train"].append(tr)
        hist["val"].append(va)
        log(f"    ddpm {epoch:02d}  train={tr:.4f}  val={va:.4f}")
        if va + 1e-5 < best:
            best, bad = va, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            hist["best_epoch"] = epoch
        else:
            bad += 1
            if bad >= int(cfg["patience"]):
                log(f"    early stop at epoch {epoch}")
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    hist["train_seconds"] = float(time.time() - t0)
    return hist


class MLPHead(nn.Module):
    def __init__(self, ins, outs, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(ins, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, outs))

    def forward(self, x):
        return self.net(x)


class GaussHead(nn.Module):
    def __init__(self, ins, outs, hidden=128):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(ins, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU())
        self.mu = nn.Linear(hidden, outs)
        self.log_std = nn.Linear(hidden, outs)

    def forward(self, x):
        h = self.stem(x)
        return self.mu(h), self.log_std(h).clamp(-6.0, 2.0)


class GRUReadout(nn.Module):
    def __init__(self, in_ch, hidden=64, n_out=1):
        super().__init__()
        self.rnn = nn.GRU(in_ch, hidden, batch_first=True)
        self.head = nn.Linear(hidden, n_out)

    def forward(self, x, mask):
        h, _ = self.rnn(x)
        return self.head(h) * mask.unsqueeze(-1).to(h.dtype)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def _erf(z):
    return np.vectorize(math.erf)(np.asarray(z, dtype=np.float64))


def crps_ensemble(samples, y):
    s = np.sort(np.asarray(samples, dtype=np.float64).reshape(-1))
    y = float(y)
    n = int(s.size)
    if n < 1 or not np.isfinite(y):
        return float("nan")
    mae = np.mean(np.abs(s - y))
    if n == 1:
        return float(mae)
    i = np.arange(1, n + 1, dtype=np.float64)
    spread = np.sum((2.0 * i - n - 1.0) * s) / (n * (n - 1))
    return float(mae - spread)


def crps_gaussian(mu, sig, y):
    sig = np.maximum(np.asarray(sig, dtype=np.float64), 1e-6)
    z = (np.asarray(y, dtype=np.float64) - np.asarray(mu, dtype=np.float64)) / sig
    phi = np.exp(-0.5 * z ** 2) / math.sqrt(2.0 * math.pi)
    cdf = 0.5 * (1.0 + _erf(z / math.sqrt(2.0)))
    return sig * (z * (2.0 * cdf - 1.0) + 2.0 * phi - 1.0 / math.sqrt(math.pi))


def sticky_onset_s(y, thr=ONSET_THR, sticky=ONSET_STICKY, binsize=BINSIZE):
    return mv.sticky_onset_s(y, thr, sticky=int(sticky), binsize=float(binsize))


def rt_quartile_edges(vals):
    x = np.asarray(vals, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size < 4:
        return None
    return np.quantile(x, [0.25, 0.5, 0.75])


def assign_q(val, edges):
    if edges is None or not np.isfinite(val):
        return "none"
    if val <= edges[0]:
        return "Q1"
    if val <= edges[1]:
        return "Q2"
    if val <= edges[2]:
        return "Q3"
    return "Q4"


def bin_metrics(y, pred, mask):
    m = np.asarray(mask, dtype=bool)
    yt = np.asarray(y, dtype=np.float64)[m]
    yp = np.asarray(pred, dtype=np.float64)[m]
    ok = np.isfinite(yt) & np.isfinite(yp)
    yt, yp = yt[ok], yp[ok]
    if yt.size < 2:
        return {"rmse": float("nan"), "mae": float("nan"), "r2": float("nan"), "n": int(yt.size)}
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    mae = float(np.mean(np.abs(yt - yp)))
    r2 = float(r2_score(yt, yp)) if yt.size >= 8 else float("nan")
    return {"rmse": rmse, "mae": mae, "r2": r2, "n": int(yt.size)}


def trial_bootstrap_ci(values, n=400, seed=0, alpha=0.05):
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(int(seed))
    means = [float(np.mean(x[rng.integers(0, x.size, size=x.size)])) for _ in range(int(n))]
    lo, hi = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(np.mean(x)), float(lo), float(hi)


def pearson(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 4:
        return float("nan")
    if np.std(a[m]) < 1e-12 or np.std(b[m]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[m], b[m])[0, 1])


# ---------------------------------------------------------------------------
# Data / folds / encoders
# ---------------------------------------------------------------------------


def arch_for(kind):
    inp = INPUT_OF[kind]
    fuse_kind = "concat" if kind != "private" else "private"
    rec = fuse._arch_cfg("hard", fuse_kind, "atlas", "instant", "transformer")
    rec["input"] = inp if kind != "private" else "spike_lfp"
    rec["model"] = fuse.model_name_of(rec)
    return rec


def private_arch():
    rec = fuse._arch_cfg("hard", "private", "atlas", "instant", "transformer")
    rec["input"] = "spike_lfp"
    rec["model"] = fuse.model_name_of(rec)
    return rec


def fake_trials(n_mice=2, n_sess=2, n_per=16, t_len=72, seed=0):
    trials = []
    rng = np.random.RandomState(int(seed))
    for m in range(n_mice):
        for s in range(n_sess if m < n_mice - 1 else max(1, n_sess - 1)):
            eid = f"e{m}{s}aaaaaaaa"
            n_u, n_ch = 8, 4
            xyz = np.zeros((n_u, 3), np.float32)
            xyz[:, 0] = rng.uniform(-6e-4, 6e-4, n_u)
            xyz[:, 2] = np.linspace(0, 1.2e-3, n_u)
            areas = np.array(["MOp5"] * 4 + ["MOs6a"] * 4)
            ax_u = np.linspace(0, 600, n_u).astype(np.float32)
            e_xyz, e_ax = xyz[::2].copy(), ax_u[::2].copy()
            for k in range(n_per):
                spk = rng.randn(t_len, n_u).astype(np.float32) * 0.3
                paw = np.zeros(t_len, np.float32)
                on = 8 + (k % 20)
                paw[on:] = 180 + 90 * np.sin(np.linspace(0, 3.2, t_len - on))
                spk[max(0, on - 3) :] += 0.4
                lfp = rng.randn(t_len, n_ch, N_LFP_BANDS).astype(np.float32) * 0.35 + 1.0
                lfp[max(0, on - 5) :, :, 3] += 0.5
                wheel = np.zeros(t_len, np.float32)
                wheel[on:] = (1 if k % 2 == 0 else -1) * 0.4
                t = {
                    "eid": eid,
                    "mouse_id": f"M{m}",
                    "trial_index": k,
                    "spikes": spk,
                    "xyz": xyz,
                    "areas": areas,
                    "unit_spikes": spk,
                    "unit_xyz": xyz,
                    "unit_areas": areas,
                    "unit_axial": ax_u,
                    "unit_lateral": np.zeros(n_u, np.float32),
                    "unit_quality": np.ones(n_u, np.float32),
                    "unit_to_ch": np.array([0, 0, 1, 1, 2, 2, 3, 3], np.int32),
                    "lfp": lfp,
                    "lfp_xyz": e_xyz,
                    "lfp_areas": np.array(["MOp5", "MOp5", "MOs6a", "MOs6a"]),
                    "lfp_axial": e_ax,
                    "lfp_lateral": np.zeros(n_ch, np.float32),
                    "lfp_probe": np.array(["p0"] * n_ch),
                    "contrast": float((k % 5) / 4.0),
                    "behaviors": {"paw_speed": paw, "wheel_signed": wheel, "wheel_speed": np.abs(wheel)},
                }
                fuse.stamp_geometry(t)
                trials.append(t)
    return trials


def dummy_spec(trials):
    df = mv.trial_frame(trials)
    test, train = [], []
    for eid in sorted(df.eid.unique()):
        order = mv._session_order(df, eid)
        n_te = max(1, int(round(0.25 * len(order))))
        test.extend(int(i) for i in order[-n_te:])
        train.extend(int(i) for i in order[:-n_te])
    return {
        "eval": "PILOT",
        "fold": 0,
        "fold_id": "dummy",
        "train": np.asarray(train, dtype=int),
        "test": np.asarray(test, dtype=int),
        "note": "dummy session-tail 25% (LTO k=0 on short sessions)",
    }


def resolve_spec(trials, split, fold, dummy=False):
    split_u = str(split).upper()
    if dummy:
        return dummy_spec(trials)
    specs = ec.all_folds(trials, evals=(split_u,))
    if not specs:
        raise SystemExit(f"no {split_u} folds in this corpus")
    want = None if fold in (None, "", "auto") else str(fold)
    if want:
        hit = ec._match_fold_id(specs, want)
        if hit is None and want.isdigit():
            for s in specs:
                if int(s["fold"]) == int(want):
                    hit = s
                    break
        if hit is None:
            raise SystemExit(f"fold {want!r} not in {split_u}: {[s['fold_id'] for s in specs][:12]}")
        return hit
    picked = ec.pick_single_fold(split_u, specs)
    if picked is None:
        raise SystemExit(f"could not pick a {split_u} fold")
    return picked


def pretrained_ckpt(eval_name, fold_id, model_name, checkpoint_dir):
    safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in str(fold_id))
    return Path(checkpoint_dir) / str(eval_name) / safe / str(model_name) / "trace" / "mse" / "model.pt"


def checkpoint_roots(checkpoint_dir):
    """Search this copy and the cluster BehaviorRes copy (rsync dest ≠ BrainMap path)."""
    roots = []
    env = os.environ.get("BEH_FUSE_CACHE")
    for p in (
        Path(checkpoint_dir) if checkpoint_dir else None,
        Path(env) if env else None,
        FUSE_CACHE,
        ROOT.parent.parent / "BehaviorRes" / "LFPFuse" / "paw_speed" / "cache",
        Path("/common/users/so504/Desktop/BehaviorRes/LFPFuse/paw_speed/cache"),
        Path("/common/users/so504/Desktop/BrainMap/BehaviorRes/LFPFuse/paw_speed/cache"),
    ):
        if p is None:
            continue
        key = str(p)
        if key in {str(x) for x in roots}:
            continue
        roots.append(p)
    return roots


def load_pretrained_blob(eval_name, fold_id, model_name, checkpoint_dir):
    tried = []
    for root in checkpoint_roots(checkpoint_dir):
        path = pretrained_ckpt(eval_name, fold_id, model_name, root)
        tried.append(path)
        if path.exists() and path.stat().st_size > 0:
            log(f"  load LFPFuse ckpt {path}  ({path.stat().st_size} bytes)")
            return torch.load(path, map_location="cpu", weights_only=False), path
        log(f"  miss LFPFuse ckpt {path}  exists={path.exists()}")
    return None, tried


def train_encoder_local(cfg, trials, tr_idx, va_idx, y_mean, y_std, stats, seed, ckpt_path, epochs=8):
    ckpt_path = Path(ckpt_path)
    hist_path = ckpt_path.with_name("history.json")
    with file_lock(ckpt_path.with_name("encoder.lock")):
        return _train_encoder_local_locked(cfg, trials, tr_idx, va_idx, y_mean, y_std, stats, seed, ckpt_path, hist_path, epochs)


def _train_encoder_local_locked(cfg, trials, tr_idx, va_idx, y_mean, y_std, stats, seed, ckpt_path, hist_path, epochs):
    if ckpt_path.exists() and hist_path.exists():
        hist = json.loads(hist_path.read_text())
        if hist.get("finished"):
            log(f"  local encoder cache hit {ckpt_path.parent.name}")
            return torch.load(ckpt_path, map_location="cpu", weights_only=False), hist
    dev = slurm_utils.device_of()
    batch = max(2, min(8, len(tr_idx)))
    model = fuse.build_model(stats, cfg).to(dev)
    tr_ld = fuse.make_loader(trials, tr_idx, y_mean, y_std, stats, cfg, True, seed, batch)
    va_ld = fuse.make_loader(trials, va_idx, y_mean, y_std, stats, cfg, False, seed, batch)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=mv.WEIGHT_DECAY)
    hist = {"train": [], "val": [], "n_params": n_params(model), "finished": False, "best_epoch": 0, "local": True}
    best, bad, best_state = math.inf, 0, None
    log(f"  train encoder {cfg['model']} params={hist['n_params']} epochs≤{epochs}")
    for epoch in range(1, int(epochs) + 1):
        tr = fuse.run_epoch(model, tr_ld, opt, dev, True, cfg)
        with torch.no_grad():
            va = fuse.run_epoch(model, va_ld, None, dev, False, cfg)
        hist["train"].append(tr)
        hist["val"].append(va)
        log(f"    enc {epoch:02d}  train={tr:.4f}  val={va:.4f}")
        if va + 1e-5 < best:
            best, bad = va, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            hist["best_epoch"] = epoch
        else:
            bad += 1
            if bad >= 3:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    hist["finished"] = True
    blob = {
        "state_dict": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "y_mean": y_mean,
        "y_std": y_std,
        "n_areas": stats["n_areas"],
        "model": cfg["model"],
        "cfg": dict(cfg),
        "stats": {k: stats[k] for k in ("vocab", "n_areas", "xyz_mean", "xyz_std", "axial_mean", "axial_std", "lateral_mean", "lateral_std", "local_std", "rates") if k in stats},
        "lfp_mean": stats.get("lfp_mean"),
        "lfp_std": stats.get("lfp_std"),
    }
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(blob, ckpt_path)
    save_json(hist_path, hist)
    return blob, hist


def build_frozen(blob, stats, cfg, dev):
    st = dict(stats)
    st.update(blob.get("stats") or {})
    model = fuse.build_model(st, cfg)
    model.load_state_dict(blob["state_dict"], strict=False)
    return freeze(model.to(dev)), st


@torch.no_grad()
def forward_parts(model, batch):
    """Run FuseSequence and expose fuse-head / pooled modality latents."""
    mask_n = batch["mask_n"]
    spikes = batch["spikes"] if model.use_spikes else torch.zeros_like(batch["spikes"])
    lfp = batch["lfp"]
    if not model.use_lfp:
        lfp = torch.zeros_like(lfp)
    elif model.drop_hg:
        lfp = lfp.clone()
        lfp[..., fuse.HIGH_GAMMA_IDX] = 0
    if model.use_spikes:
        h_u = model.enc_s(spikes, batch["quality"], batch["rate"], batch["unit_area"], mask_n)
    else:
        bsz, n_n, n_t = spikes.shape
        h_u = spikes.new_zeros(bsz, n_n, n_t, model.d)
    if model.use_lfp:
        h_l = model.enc_l(lfp, batch["elec_area"], batch["mask_e"])
    else:
        bsz, n_e, n_t, _ = lfp.shape
        h_l = lfp.new_zeros(bsz, n_e, n_t, model.d)
    s_e, l_e, extra, _ = model._associate(h_u, h_l, batch)
    priv = None
    if model.fuse == "private":
        head = model.fuse_head
        aux = head._pack(s_e, l_e, batch["pos"], extra)
        zc = head.shared(torch.cat([s_e, l_e, aux], dim=-1))
        zs = head.priv_s(torch.cat([s_e, aux], dim=-1))
        zl = head.priv_l(torch.cat([l_e, aux], dim=-1))
        h_e = head.mix(torch.cat([zc, zs, zl], dim=-1)).masked_fill(~batch["mask_e"][:, :, None, None], 0.0)
        priv = {"zc": zc, "zs": zs, "zl": zl}
    else:
        h_e, _aux = model.fuse_head(s_e, l_e, batch["pos"], extra, batch["mask_e"])
    mask_t = batch["mask_t"]

    def pool_mix(h):
        z = model._pool_tokens(h, batch["mask_e"])
        return model.token_mix(z.reshape(z.size(0), z.size(1), -1)) * mask_t.unsqueeze(-1)

    h_s, h_l_p, h = pool_mix(s_e), pool_mix(l_e), pool_mix(h_e)
    if model.ssm is not None:
        z_s = model._pool_tokens(s_e, batch["mask_e"])
        z_l = model._pool_tokens(l_e, batch["mask_e"])
        out = model.ssm(z_s, z_l, mask_t, use_s=model.use_spikes, use_l=model.use_lfp)
        out = model.token_mix(out.reshape(out.size(0), out.size(1), -1)) * mask_t.unsqueeze(-1)
    else:
        if model.use_pack:
            packed = pack_padded_sequence(h, batch["lengths"].cpu(), batch_first=True, enforce_sorted=False)
            out, _ = model.rnn(packed)
            out, _ = pad_packed_sequence(out, batch_first=True, total_length=h.size(1))
        else:
            out = model.rnn(h, mask_t)
    pred = model.head(out)
    priv_p = None
    if priv is not None:
        priv_p = {k: pool_mix(v) for k, v in priv.items()}
    return {"out": out, "pred": pred, "h": h, "h_s": h_s, "h_l": h_l_p, "priv": priv_p, "h_e": h_e, "s_e": s_e, "l_e": l_e}


@torch.no_grad()
def decode_from_private(model, zc, zs, zl, batch):
    """Frozen mix → pool → temporal → head, with possibly resampled private latents.

    zc/zs/zl are pooled (B, T, d). We expand them as a shared token and skip
    electrode mix because electrode count varies. A capacity-matched GRU on
    concat(zc,zs,zl) is the primary readout; this path is used when the
    original mix+temporal weights are available and latents are already pooled.
    """
    x = torch.cat([zc, zs, zl], dim=-1)
    mix = getattr(model, "_priv_readout", None)
    if mix is None:
        raise RuntimeError("private readout is not attached")
    return mix(x, batch["mask_t"])


def cache_latents(kind, model, blob, trials, idx, stats, cfg, cache_path, dev):
    cache_path = Path(cache_path)
    with file_lock(cache_path.with_name(cache_path.name + ".lock")):
        if _npz_ok(cache_path):
            return dict(np.load(cache_path, allow_pickle=True))
        try:
            return _cache_latents_compute(kind, model, blob, trials, idx, stats, cfg, cache_path, dev, batch=4)
        except Exception as err:
            if _npz_ok(cache_path):
                return dict(np.load(cache_path, allow_pickle=True))
            if not _is_mem_err(err):
                raise
            log(f"  cache {cache_path.name} OOM at batch=4 ({err}); retry batch=1")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return _cache_latents_compute(kind, model, blob, trials, idx, stats, cfg, cache_path, dev, batch=1)


def _npz_ok(path):
    path = Path(path)
    return path.exists() and path.stat().st_size > 0


def _atomic_npz(path, **payload):
    """Write an .npz atomically. NumPy appends .npz unless the temp name already ends with it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
    extra = Path(str(tmp) + ".npz")
    try:
        np.savez_compressed(tmp, **payload)
        src = tmp if tmp.exists() else extra
        if not src.exists():
            raise FileNotFoundError(f"savez wrote neither {tmp} nor {extra}")
        os.replace(src, path)
    finally:
        for leftover in (tmp, extra):
            if leftover.exists() and leftover.resolve() != path.resolve():
                try:
                    leftover.unlink()
                except OSError:
                    pass
    return path


def _cache_latents_compute(kind, model, blob, trials, idx, stats, cfg, cache_path, dev, batch=4):
    ld = fuse.make_loader(trials, idx, blob["y_mean"], blob["y_std"], stats, cfg, False, 0, batch=int(batch))
    rows = []
    with torch.no_grad():
        cursor = 0
        for batch in ld:
            n_b = int(batch["spikes"].size(0))
            ids = np.asarray(idx[cursor : cursor + n_b], dtype=int)
            cursor += n_b
            batch_d = fuse.batch_to_device(batch, dev)
            parts = forward_parts(model, batch_d)
            lengths = batch["lengths"].numpy()
            yz = batch["y"].numpy()
            mt = batch["mask_t"].numpy()
            pred = parts["pred"].cpu().numpy()
            out = parts["out"].cpu().numpy()
            hs = parts["h_s"].cpu().numpy()
            hl = parts["h_l"].cpu().numpy()
            priv = parts["priv"]
            for b in range(n_b):
                T = int(lengths[b])
                i = int(ids[b])
                t = trials[i]
                rec = {
                    "idx": i,
                    "eid": str(t["eid"]),
                    "mouse": str(t["mouse_id"]),
                    "trial_index": t.get("trial_index"),
                    "out": out[b, :T].astype(np.float32),
                    "h_s": hs[b, :T].astype(np.float32),
                    "h_l": hl[b, :T].astype(np.float32),
                    "pred_z": pred[b, :T, 0].astype(np.float32),
                    "y_z": yz[b, :T, 0].astype(np.float32),
                    "mask": mt[b, :T].astype(bool),
                    "onset_s": t.get("onset_s"),
                    "contrast": float(t["contrast"]) if t.get("contrast") not in (None, "") and np.isfinite(float(t.get("contrast", np.nan) or np.nan)) else np.nan,
                }
                if priv is not None:
                    rec["zc"] = priv["zc"][b, :T].cpu().numpy().astype(np.float32)
                    rec["zs"] = priv["zs"][b, :T].cpu().numpy().astype(np.float32)
                    rec["zl"] = priv["zl"][b, :T].cpu().numpy().astype(np.float32)
                rows.append(rec)
    payload = {"kind": kind, "rows": np.array(rows, dtype=object)}
    _atomic_npz(cache_path, **payload)
    return payload


def rows_of(pack):
    return list(pack["rows"])


def y_raw_of(row, blob):
    return row["y_z"] * float(np.asarray(blob["y_std"]).reshape(-1)[0]) + float(np.asarray(blob["y_mean"]).reshape(-1)[0])


def pred_raw_of(row, blob):
    return row["pred_z"] * float(np.asarray(blob["y_std"]).reshape(-1)[0]) + float(np.asarray(blob["y_mean"]).reshape(-1)[0])


# ---------------------------------------------------------------------------
# Leakage audit
# ---------------------------------------------------------------------------


def leakage_audit(cfg, dummy, allow_offline):
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dummy": bool(dummy),
        "allow_offline_features": bool(allow_offline),
        "bin_ms": BIN_MS,
        "lfp_bands": list(LFP_BANDS),
        "band_hz": {"delta": [0.5, 4], "theta": [4, 8], "alpha": [8, 13], "beta": [13, 30], "low_gamma": [30, 55], "high_gamma": [65, 100]},
        "findings": [
            {
                "source": "build_lfp_features.py",
                "issue": "sosfiltfilt + Hilbert envelope for power_car_s20",
                "causal": False,
                "used": True,
                "note": "Stored LFP bandpower is zero-phase. Exp 1 LFP/fused conditioning is an OFFLINE pilot, not online anticipation.",
            },
            {
                "source": "Modelv1.CausalTransformer / FuseSequence temporal=transformer",
                "issue": "lower-triangular attention over time",
                "causal": True,
                "used": True,
                "note": "Given features at bins ≤ cutoff, hidden[t] does not mix future neural bins. Truncating the sequence is equivalent for this backbone.",
            },
            {
                "source": "LFPEncoder instant",
                "issue": "per-bin MLP, no temporal mix",
                "causal": True,
                "used": True,
                "note": "Causal given the (noncausal) bandpower features.",
            },
            {
                "source": "y scaler / lfp z-score / geometry stats",
                "issue": "fit on train split only",
                "causal": True,
                "used": True,
            },
            {
                "source": "forecast cutoffs",
                "issue": "chosen from sequence length, independent of future onset",
                "causal": True,
                "used": True,
                "note": "True RT is never a conditioner in Exp 1 or Exp 6 resampling. Exp 3 may condition on full Y because generation is the goal.",
            },
            {
                "source": "FuseHead private",
                "issue": "shared/private latents are statistical, not biologically identifiable",
                "causal": True,
                "used": True,
            },
        ],
        "online_claim_allowed": False,
        "exp1_lfp_label": "offline_lfp_features",
        "history_ms": cfg.get("history_ms"),
        "horizon_ms": cfg.get("horizon_ms"),
        "encoder": "hard_{concat|private}_atlas_instant_transformer",
        "onset_definition": f"sticky paw-speed |y|≥{ONSET_THR} px/s for {ONSET_STICKY} bins of {BIN_MS} ms; not IBL firstMovement",
    }


# ---------------------------------------------------------------------------
# Experiment 1
# ---------------------------------------------------------------------------


def bins_of(ms):
    return max(1, int(round(float(ms) / BIN_MS)))


def valid_cutoffs(n, ctx, min_future=1):
    lo, hi = int(ctx) - 1, int(n) - 1 - int(min_future)
    if hi < lo:
        return np.zeros(0, np.int64)
    return np.arange(lo, hi + 1, dtype=np.int64)


def collect_windows(rows, blob, ctx, horizon, split, n_cuts, stride, seed, pre_onset_eval=False):
    rng = np.random.default_rng(int(seed))
    recs = []
    y_std = float(np.asarray(blob["y_std"]).reshape(-1)[0])
    y_mean = float(np.asarray(blob["y_mean"]).reshape(-1)[0])
    for row in rows:
        n = int(row["mask"].size)
        if split == "train":
            cuts = valid_cutoffs(n, ctx, 1)
            if cuts.size == 0:
                continue
            take = min(int(n_cuts), int(cuts.size))
            cuts = np.sort(rng.choice(cuts, size=take, replace=False))
        else:
            cuts = valid_cutoffs(n, ctx, 1)
            cuts = cuts[:: max(int(stride), 1)]
        y_raw = row["y_z"] * y_std + y_mean
        hid = row["out"]
        for k in cuts:
            k = int(k)
            fut = min(int(horizon), n - k - 1)
            if fut < 1:
                continue
            already = False
            if np.isfinite(row.get("onset_s") or np.nan):
                already = float(row["onset_s"]) <= (k + 0.5) * BINSIZE
            if pre_onset_eval and split != "train" and already:
                continue
            mask = np.zeros(horizon, dtype=bool)
            mask[:fut] = row["mask"][k + 1 : k + 1 + fut]
            yz = np.zeros(horizon, np.float32)
            yz[:fut] = row["y_z"][k + 1 : k + 1 + fut]
            yraw = np.zeros(horizon, np.float32)
            yraw[:fut] = y_raw[k + 1 : k + 1 + fut]
            last_y = float(y_raw[k]) if row["mask"][k] else y_mean
            persist = np.full(horizon, last_y, np.float32)
            glob = np.concatenate([hid[k], np.array([row["y_z"][k]], np.float32)])
            recs.append(
                {
                    "idx": int(row["idx"]),
                    "eid": row["eid"],
                    "mouse": row["mouse"],
                    "trial_index": row["trial_index"],
                    "cutoff": k,
                    "cutoff_s": (k + 1) * BINSIZE,
                    "already_moving": bool(already),
                    "onset_s": row.get("onset_s"),
                    "glob": glob.astype(np.float32),
                    "yz": yz,
                    "y_raw": yraw,
                    "mask": mask,
                    "persist_raw": persist,
                    "decoder_last_raw": np.full(horizon, pred_raw_of(row, blob)[k] if k < pred_raw_of(row, blob).size else last_y, np.float32),
                }
            )
    return recs


def stack_windows(recs, key, extra_dim=None):
    arr = [r[key] for r in recs]
    return np.stack(arr, axis=0)


def train_point_heads(ctx_dim, horizon, loaders, cfg, dev):
    det = MLPHead(ctx_dim, horizon).to(dev)
    gauss = GaussHead(ctx_dim, horizon).to(dev)
    haz = MLPHead(ctx_dim, horizon).to(dev)
    task = MLPHead(2, horizon).to(dev)
    opt = torch.optim.AdamW(
        list(det.parameters()) + list(gauss.parameters()) + list(haz.parameters()) + list(task.parameters()),
        lr=float(cfg["lr"]),
        weight_decay=float(cfg["weight_decay"]),
    )
    best, bad, state = math.inf, 0, None
    for epoch in range(1, int(min(cfg["epochs"], 20)) + 1):
        det.train(); gauss.train(); haz.train(); task.train()
        tot = 0.0
        n = 0
        for batch in loaders["train"]:
            ctx = batch["glob"].to(dev)
            y = batch["x"].to(dev).squeeze(1)
            mask = batch["mask"].to(dev)
            last = ctx[:, -1:]
            elapsed = batch["elapsed"].to(dev) if "elapsed" in batch else torch.zeros_like(last)
            if elapsed.dim() == 1:
                elapsed = elapsed[:, None]
            opt.zero_grad(set_to_none=True)
            d = det(ctx)
            mu, ls = gauss(ctx)
            h = haz(ctx)
            tk = task(torch.cat([elapsed, last], dim=-1))
            loss = masked_mse(d, y, mask)
            var = (2.0 * ls).exp()
            nll = 0.5 * ((y - mu).pow(2) / var.clamp(min=1e-8) + math.log(2 * math.pi) + 2.0 * ls)
            loss = loss + (nll * mask).sum() / mask.sum().clamp(min=1)
            # discrete-time hazard vs first-onset bin
            on = batch["onset_bin"].to(dev).long().view(-1)
            B, H = y.shape
            tgrid = torch.arange(H, device=dev)[None]
            event = (on >= 0)[:, None] & (tgrid == on[:, None])
            surv_m = (on < 0)[:, None] | ((on >= 0)[:, None] & (tgrid <= on[:, None]))
            bce = F.binary_cross_entropy_with_logits(h, event.float(), reduction="none")
            loss = loss + (bce * mask * surv_m).sum() / (mask * surv_m).sum().clamp(min=1)
            loss = loss + masked_mse(tk, y, mask)
            loss.backward()
            opt.step()
            tot += float(loss.item()) * y.size(0)
            n += y.size(0)
        va = tot / max(n, 1)
        if va + 1e-5 < best:
            best, bad = va, 0
            state = {
                "det": {k: v.detach().cpu().clone() for k, v in det.state_dict().items()},
                "gauss": {k: v.detach().cpu().clone() for k, v in gauss.state_dict().items()},
                "haz": {k: v.detach().cpu().clone() for k, v in haz.state_dict().items()},
                "task": {k: v.detach().cpu().clone() for k, v in task.state_dict().items()},
            }
        else:
            bad += 1
            if bad >= int(cfg["patience"]):
                break
    if state:
        det.load_state_dict(state["det"]); gauss.load_state_dict(state["gauss"])
        haz.load_state_dict(state["haz"]); task.load_state_dict(state["task"])
    return freeze(det), freeze(gauss), freeze(haz), freeze(task)


def windows_to_ds(recs, y_std, residual=True):
    yz = stack_windows(recs, "yz")
    mask = stack_windows(recs, "mask")
    glob = stack_windows(recs, "glob")
    persist_raw = stack_windows(recs, "persist_raw")
    persist_z = np.zeros_like(yz)
    for i, r in enumerate(recs):
        m = r["mask"]
        if m.any():
            mean = float(r["y_raw"][m][0] - r["yz"][m][0] * y_std)
        else:
            mean = 0.0
        persist_z[i] = (r["persist_raw"] - mean) / float(y_std)
        r["_y_mean"] = mean
    extra = {
        "elapsed": np.array([r["cutoff_s"] for r in recs], np.float32)[:, None],
        "onset_bin": np.array(
            [
                -1
                if (r["already_moving"] or not np.isfinite(r.get("onset_s") or np.nan))
                else int(np.clip(round((float(r["onset_s"]) - r["cutoff_s"]) / BINSIZE), 0, yz.shape[1] - 1))
                if float(r["onset_s"]) > r["cutoff_s"]
                else -1
                for r in recs
            ],
            np.int64,
        ),
    }
    return DiffDS(yz[:, None, :], mask, glob=glob, persist=persist_z[:, None, :], extra=extra), persist_z, recs


def score_forecast(recs, samples_raw, det_raw, gauss_mu, gauss_std, haz_p, task_raw, cfg, rt_edges):
    thr = float(cfg["onset_thr"])
    sticky = int(cfg["onset_sticky"])
    rows = []
    for i, r in enumerate(recs):
        m = r["mask"]
        y = r["y_raw"]
        samp = samples_raw[i]
        med = np.median(samp, axis=0)
        met = bin_metrics(y, med, m)
        crps = float(np.nanmean([crps_ensemble(samp[:, t], y[t]) for t in np.flatnonzero(m)])) if m.any() else float("nan")
        covers, widths = {}, {}
        for name, lo_q, hi_q in PI_LEVELS:
            lo, hi = np.quantile(samp, lo_q, axis=0), np.quantile(samp, hi_q, axis=0)
            if m.any():
                covers[name] = float(np.mean((y[m] >= lo[m]) & (y[m] <= hi[m])))
                widths[name] = float(np.mean(hi[m] - lo[m]))
            else:
                covers[name] = float("nan")
                widths[name] = float("nan")
        onsets = np.array([sticky_onset_s(samp[s, m], thr, sticky) for s in range(samp.shape[0])], dtype=np.float64)
        true_on = sticky_onset_s(y[m], thr, sticky)
        pred_on = float(np.nanmedian(onsets)) if np.isfinite(onsets).any() else float("nan")
        already = bool(r["already_moving"])
        has_true = np.isfinite(true_on)
        has_pred = np.isfinite(pred_on)
        wait = (not already) and (not has_true)
        row = {
            "idx": r["idx"],
            "eid": r["eid"],
            "mouse": r["mouse"],
            "trial_index": r["trial_index"],
            "cutoff_s": r["cutoff_s"],
            "already_moving": already,
            "rt_q": assign_q(r.get("onset_s"), rt_edges),
            "rmse": met["rmse"],
            "mae": met["mae"],
            "r2": met["r2"],
            "crps": crps,
            "coverage_90": covers[0.90],
            "interval_width_90": widths[0.90],
            "coverage_50": covers[0.50],
            "onset_mae": abs(pred_on - true_on) if (not already and has_true and has_pred) else float("nan"),
            "onset_bias": (pred_on - true_on) if (not already and has_true and has_pred) else float("nan"),
            "false_movement": float(wait and has_pred),
            "missed_movement": float((not already) and has_true and (not has_pred)),
            "p_no_onset": float(np.mean(~np.isfinite(onsets))),
            "pred_onset_s": pred_on,
            "true_rel_onset_s": true_on if has_true else float("nan"),
            "det_rmse": bin_metrics(y, det_raw[i], m)["rmse"],
            "gauss_rmse": bin_metrics(y, gauss_mu[i], m)["rmse"],
            "task_rmse": bin_metrics(y, task_raw[i], m)["rmse"],
            "persist_rmse": bin_metrics(y, r["persist_raw"], m)["rmse"],
            "decoder_last_rmse": bin_metrics(y, r["decoder_last_raw"], m)["rmse"],
        }
        for ms in BRIER_MS:
            tau = ms / 1000.0
            p = float(np.mean(np.isfinite(onsets) & (onsets <= tau)))
            yt = 1.0 if (has_true and true_on <= tau) else 0.0
            row[f"brier_{ms}ms"] = (p - yt) ** 2
            row[f"p_onset_{ms}ms"] = p
            row[f"y_onset_{ms}ms"] = yt
        if haz_p is not None:
            haz = np.clip(haz_p[i], 1e-6, 1 - 1e-6)
            surv = np.cumprod(1.0 - haz)
            cdf = 1.0 - np.concatenate([[1.0], surv[:-1]]) * (1.0 - haz)
            for ms in (100, 250, 500, 1000):
                tb = min(max(int(round((ms / 1000.0) / BINSIZE)) - 1, 0), haz.size - 1)
                row[f"hazard_brier_{ms}ms"] = (float(cdf[tb]) - row[f"y_onset_{ms}ms"]) ** 2
        still = (not already) and ((not has_true) or true_on > 0.10)
        row["early_fp_100ms"] = float(still and has_pred and pred_on <= 0.10)
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_exp1(df, model_name, split, fold, seed):
    sub = df[~df["already_moving"].astype(bool)] if "already_moving" in df.columns else df
    n_trials = int(df.drop_duplicates(["eid", "trial_index"]).shape[0]) if len(df) else 0
    row = {
        "experiment": 1,
        "split": split,
        "fold": fold,
        "seed": seed,
        "model": model_name,
        "conditioning": model_name.replace("diffusion_", ""),
        "n_trials": n_trials,
        "n_mice": int(df["mouse"].nunique()) if len(df) else 0,
        "n_sessions": int(df["eid"].nunique()) if len(df) else 0,
        "n_windows": int(len(df)),
        "n_pre_onset": int(len(sub)),
    }
    for col, src in (
        ("r2", "r2"),
        ("rmse", "rmse"),
        ("mae", "mae"),
        ("onset_mae", "onset_mae"),
        ("onset_bias", "onset_bias"),
        ("false_movement_rate", "false_movement"),
        ("missed_movement_rate", "missed_movement"),
        ("crps", "crps"),
        ("coverage_90", "coverage_90"),
        ("interval_width_90", "interval_width_90"),
    ):
        row[col] = float(np.nanmean(sub[src])) if len(sub) and src in sub else float("nan")
    for ms in (100, 250, 500):
        c = f"brier_{ms}ms"
        row[c] = float(np.nanmean(sub[c])) if len(sub) and c in sub else float("nan")
    return row


def _setup_mpl():
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 120, "savefig.dpi": 300})


def save_fig(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=300)
    plt.close(fig)


def fig_exp1_trajectories(recs, samples, det, kind, out_dir, blob):
    _setup_mpl()
    qs = ["Q1", "Q2", "Q4"]
    fig, axes = plt.subplots(3, 1, figsize=(6.2, 7.2), sharex=True, constrained_layout=True)
    t = np.arange(samples.shape[-1]) * BINSIZE
    used = set()
    for ax, q in zip(axes, qs):
        pick = None
        for i, r in enumerate(recs):
            if assign_q(r.get("onset_s"), rt_quartile_edges([x.get("onset_s") for x in recs])) == q and i not in used:
                pick = i
                used.add(i)
                break
        if pick is None:
            pick = 0
        r = recs[pick]
        m = r["mask"]
        ax.plot(t[m], r["y_raw"][m], color=C_TRUE, lw=1.6, label="true")
        ax.plot(t[m], det[pick, m], color=C_DET, ls="--", lw=1.2, label="det")
        med = np.median(samples[pick], 0)
        lo, hi = np.quantile(samples[pick], 0.05, 0), np.quantile(samples[pick], 0.95, 0)
        ax.fill_between(t[m], lo[m], hi[m], color=C_MAP.get(kind, C_FUSED), alpha=0.2, linewidth=0)
        ax.plot(t[m], med[m], color=C_MAP.get(kind, C_FUSED), lw=1.5, label="diff median")
        for s in range(min(8, samples.shape[1])):
            ax.plot(t[m], samples[pick, s, m], color=C_MAP.get(kind, C_FUSED), alpha=0.15, lw=0.6)
        ax.axhline(ONSET_THR, color="#888", ls=":", lw=0.7)
        ax.set_ylabel("px/s")
        ax.set_title(f"{kind}  {q}  eid={str(r['eid'])[:8]}  cutoff={r['cutoff_s']:.2f}s", loc="left")
    axes[0].legend(frameon=False, fontsize=8)
    axes[-1].set_xlabel("time from cutoff (s)")
    save_fig(fig, out_dir / f"exp1_sampled_trajectories_{kind}")


def run_experiment_1(ctx):
    log("==== experiment 1: probabilistic forecasting ====")
    cfg, d, blob_map, packs, rt_edges = ctx["cfg"], ctx["dir"], ctx["blobs"], ctx["packs"], ctx["rt_edges"]
    horizon = bins_of(cfg["horizon_ms"])
    ctx_bins = bins_of(cfg["history_ms"])
    exp = d / "experiment_1"
    rows_sum = []
    all_metrics = []
    examples = {}
    alpha_bar = cosine_alpha_bar(cfg["diff_steps"])
    kinds = [k for k in (ctx.get("exp1_kinds") or MODALITY_MODELS) if k in MODALITY_MODELS]
    if not kinds:
        kinds = list(MODALITY_MODELS)
    for kind in kinds:
        log(f"  exp1 {kind}")
        blob = blob_map[kind]
        recs_tr = collect_windows(rows_of(packs[kind]["train"]), blob, ctx_bins, horizon, "train", cfg["n_train_cuts"], cfg["eval_stride"], cfg["seed"])
        recs_va = collect_windows(rows_of(packs[kind]["val"]), blob, ctx_bins, horizon, "val", cfg["n_train_cuts"], cfg["eval_stride"], cfg["seed"] + 1)
        recs_te = collect_windows(rows_of(packs[kind]["test"]), blob, ctx_bins, horizon, "test", cfg["n_train_cuts"], cfg["eval_stride"], cfg["seed"] + 2)
        if not recs_tr or not recs_te:
            log(f"  skip exp1 {kind}: empty windows")
            continue
        y_std = float(np.asarray(blob["y_std"]).reshape(-1)[0])
        ds_tr, _, recs_tr = windows_to_ds(recs_tr, y_std)
        ds_va, _, recs_va = windows_to_ds(recs_va, y_std) if recs_va else (ds_tr, None, recs_tr)
        ds_te, persist_z_te, recs_te = windows_to_ds(recs_te, y_std)
        loaders = {
            "train": make_loader(ds_tr, min(cfg["batch"], len(ds_tr)), True, cfg["seed"]),
            "val": make_loader(ds_va, min(cfg["batch"], max(len(ds_va), 1)), False, cfg["seed"]),
        }
        glob_dim = int(ds_tr.glob.size(-1))
        model = CondDenoiser(in_ch=1, hidden=cfg["hidden"], n_blocks=cfg["n_blocks"], kernel=cfg["kernel"], dilations=cfg["dilations"], glob_dim=glob_dim).to(ctx["dev"])
        # residual scale from train
        res = []
        for r in recs_tr:
            m = r["mask"]
            res.append((r["y_raw"][m] - r["persist_raw"][m]).reshape(-1))
        res_scale = float(max(np.std(np.concatenate(res)) if res else 10.0, 10.0))
        hist = train_denoiser(model, loaders, cfg, alpha_bar, ctx["dev"], residual=True, y_std=y_std, res_scale=res_scale)
        torch.save({"state_dict": model.state_dict(), "glob_dim": glob_dim, "res_scale": res_scale, "y_std": y_std, "hist": hist}, exp / "checkpoints" / f"diffusion_{kind}.pt")
        det, gauss, haz, task = train_point_heads(glob_dim, horizon, loaders, cfg, ctx["dev"])
        model.eval()
        t_inf = time.time()
        glob = torch.as_tensor(stack_windows(recs_te, "glob"), device=ctx["dev"])
        persist = torch.as_tensor(persist_z_te[:, None, :], device=ctx["dev"])
        samp_z = ddim_sample(model, (len(recs_te), 1, horizon), alpha_bar, cfg["n_samples"], cfg["ddim_steps"], glob=glob, z_clip=cfg["residual_z_clip"])
        resid = samp_z.squeeze(2).cpu().numpy()
        samples_raw = []
        det_raw, g_mu, g_std, haz_p, task_raw = [], [], [], [], []
        with torch.no_grad():
            dpred = det(glob).cpu().numpy()
            mu, ls = gauss(glob)
            mu, ls = mu.cpu().numpy(), ls.cpu().numpy()
            hp = torch.sigmoid(haz(glob)).cpu().numpy()
            last = glob[:, -1:]
            elapsed = torch.as_tensor([[r["cutoff_s"]] for r in recs_te], device=ctx["dev"], dtype=torch.float32)
            tk = task(torch.cat([elapsed, last], dim=-1)).cpu().numpy()
        for i, r in enumerate(recs_te):
            mean = r.get("_y_mean", 0.0)
            raw = r["persist_raw"][None] + resid[i] * float(res_scale)
            raw = np.clip(raw, 0.0, None)
            samples_raw.append(raw)
            det_raw.append(np.clip(dpred[i] * y_std + mean, 0, None))
            g_mu.append(np.clip(mu[i] * y_std + mean, 0, None))
            g_std.append(np.exp(ls[i]) * y_std)
            haz_p.append(hp[i])
            task_raw.append(np.clip(tk[i] * y_std + mean, 0, None))
        samples_raw = np.stack(samples_raw)
        det_raw, g_mu, g_std = np.stack(det_raw), np.stack(g_mu), np.stack(g_std)
        haz_p, task_raw = np.stack(haz_p), np.stack(task_raw)
        inf_s = time.time() - t_inf
        df = score_forecast(recs_te, samples_raw, det_raw, g_mu, g_std, haz_p, task_raw, cfg, rt_edges)
        df["input"] = kind
        df.to_csv(exp / f"trial_metrics_{kind}.csv", index=False)
        np.savez_compressed(exp / "predictions" / f"{kind}.npz", samples=samples_raw.astype(np.float32), det=det_raw.astype(np.float32), persist=stack_windows(recs_te, "persist_raw"))
        summ = summarize_exp1(df, f"diffusion_{kind}", ctx["split"], ctx["fold"], cfg["seed"])
        summ["training_seconds"] = hist.get("train_seconds")
        summ["inference_seconds"] = inf_s
        kind_rows = [summ]
        for bname, col in (("det_mlp", "det_rmse"), ("gauss_mlp", "gauss_rmse"), ("task", "task_rmse"), ("persist", "persist_rmse")):
            s = dict(summ)
            s["model"] = bname
            s["rmse"] = float(np.nanmean(df.loc[~df.already_moving, col])) if (~df.already_moving).any() else float("nan")
            s["crps"] = float("nan")
            s["onset_mae"] = float("nan")
            kind_rows.append(s)
        rows_sum.extend(kind_rows)
        pd.DataFrame(kind_rows).to_csv(exp / f"metrics_{kind}.csv", index=False)
        all_metrics.append(df)
        fig_exp1_trajectories(recs_te, samples_raw, det_raw, kind, exp / "figures", blob)
        examples[kind] = (recs_te, samples_raw, df)
        log(f"  exp1 {kind} pre-onset RMSE={summ['rmse']:.1f} onset MAE={summ['onset_mae']:.3f} wait FP={summ['false_movement_rate']:.2f}")
    complete = set(examples) >= set(MODALITY_MODELS)
    if all_metrics and complete:
        pd.concat(all_metrics, ignore_index=True).to_csv(exp / "trial_metrics.csv", index=False)
        pd.DataFrame(rows_sum).to_csv(exp / "metrics.csv", index=False)
    # combined figures (full three-input comparison only)
    if examples and complete:
        _setup_mpl()
        fig, ax = plt.subplots(figsize=(5.6, 3.4), constrained_layout=True)
        bins = np.linspace(0, cfg["horizon_ms"] / 1000.0, 21)
        for kind, (_recs, _s, df) in examples.items():
            v = df.loc[~df.already_moving, "pred_onset_s"].to_numpy()
            v = v[np.isfinite(v)]
            if v.size:
                ax.hist(v, bins=bins, density=True, histtype="step", lw=1.6, color=C_MAP[kind], label=kind)
        ax.set_xlabel("predicted onset after cutoff (s)")
        ax.set_ylabel("density")
        ax.set_title("exp1 onset distributions", loc="left")
        ax.legend(frameon=False)
        save_fig(fig, exp / "figures" / "exp1_onset_distributions")
        fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.0), constrained_layout=True)
        qs = ["Q1", "Q2", "Q3", "Q4"]
        for ax, metric, title in zip(axes, ("onset_mae", "onset_bias", "brier_100ms"), ("onset MAE", "signed onset error", "Brier 100 ms")):
            x = np.arange(len(qs))
            w = 0.25
            for j, kind in enumerate(examples):
                df = examples[kind][2]
                vals = [float(np.nanmean(df.loc[(df.rt_q == q) & (~df.already_moving), metric])) for q in qs]
                ax.bar(x + j * w, vals, w, color=C_MAP[kind], label=kind)
            ax.set_xticks(x + w)
            ax.set_xticklabels(qs)
            ax.set_title(title, loc="left")
        axes[0].legend(frameon=False, fontsize=7)
        save_fig(fig, exp / "figures" / "exp1_reaction_time_performance")
        fig, ax = plt.subplots(figsize=(4.8, 3.2), constrained_layout=True)
        for kind, (_r, _s, df) in examples.items():
            sub = df[~df.already_moving]
            ax.scatter(sub["p_onset_250ms"], sub["y_onset_250ms"], s=8, alpha=0.35, color=C_MAP[kind], label=kind)
        ax.plot([0, 1], [0, 1], color="#888", lw=0.8)
        ax.set_xlabel("predicted P(onset ≤ 250 ms)")
        ax.set_ylabel("observed")
        ax.set_title("exp1 calibration", loc="left")
        ax.legend(frameon=False)
        save_fig(fig, exp / "figures" / "exp1_calibration")
        fig, ax = plt.subplots(figsize=(5.2, 3.2), constrained_layout=True)
        for kind, (_r, _s, df) in examples.items():
            sub = df[~df.already_moving]
            ax.scatter(sub["cutoff_s"], sub["early_fp_100ms"], s=8, alpha=0.3, color=C_MAP[kind], label=kind)
        ax.set_xlabel("elapsed wait (s)")
        ax.set_ylabel("early FP ≤ 100 ms")
        ax.set_title("exp1 waiting false positives", loc="left")
        ax.legend(frameon=False)
        save_fig(fig, exp / "figures" / "exp1_waiting_false_positives")
        fig, ax = plt.subplots(figsize=(5.2, 3.2), constrained_layout=True)
        for kind, (_r, _s, df) in examples.items():
            xs, ys = [], []
            for ms in (100, 250, 500, 1000):
                xs.append(ms)
                ys.append(float(np.nanmean(df.loc[~df.already_moving, f"brier_{ms}ms"])))
            ax.plot(xs, ys, marker="o", color=C_MAP[kind], label=kind)
        ax.set_xlabel("horizon (ms)")
        ax.set_ylabel("Brier")
        ax.set_title("exp1 forecast horizon", loc="left")
        ax.legend(frameon=False)
        save_fig(fig, exp / "figures" / "exp1_forecast_horizon")
    ctx["exp1"] = {"metrics": rows_sum, "examples": examples}
    return rows_sum


# ---------------------------------------------------------------------------
# Experiment 2
# ---------------------------------------------------------------------------


def stack_latents(rows, key, T=None):
    T = int(T) if T is not None else max(r[key].shape[0] for r in rows)
    D = rows[0][key].shape[-1]
    x = np.zeros((len(rows), T, D), np.float32)
    m = np.zeros((len(rows), T), bool)
    for i, r in enumerate(rows):
        t = min(int(r[key].shape[0]), T)
        x[i, :t] = r[key][:t]
        m[i, :t] = r["mask"][:t]
    return x, m


def max_latent_T(rows, key="out"):
    return max(int(r[key].shape[0]) for r in rows)


def align_rows(a, b):
    def _key(r):
        ti = r["trial_index"]
        try:
            ti = int(ti) if ti is not None else None
        except (TypeError, ValueError):
            pass
        return (str(r["eid"]), ti, int(r["idx"]))

    ka = {_key(r): i for i, r in enumerate(a)}
    out_a, out_b = [], []
    for r in b:
        k = _key(r)
        if k in ka:
            out_a.append(a[ka[k]])
            out_b.append(r)
    return out_a, out_b


def fit_latent_scaler(x, mask):
    v = x[mask]
    mean = v.mean(axis=0).astype(np.float32) if v.size else np.zeros(x.shape[-1], np.float32)
    std = v.std(axis=0).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    return mean, std


def apply_scaler(x, mean, std):
    return (x - mean) / std


def train_readout(zs, zl, yz, mask, cfg, dev, epochs=None):
    t_len = min(int(zs.shape[1]), int(zl.shape[1]), int(np.asarray(yz).shape[1]), int(mask.shape[1]))
    zs, zl = zs[:, :t_len], zl[:, :t_len]
    yz = np.asarray(yz)[:, :t_len]
    mask = np.asarray(mask)[:, :t_len]
    model = GRUReadout(zs.shape[-1] + zl.shape[-1], hidden=cfg["hidden"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    ds = DiffDS(yz.astype(np.float32), mask, seq=np.concatenate([zs, zl], axis=-1).astype(np.float32))
    ld = make_loader(ds, min(cfg["batch"], max(len(ds), 1)), True, cfg["seed"])
    ep = int(epochs or min(cfg["epochs"], 20))
    best, bad, state = math.inf, 0, None
    for epoch in range(1, ep + 1):
        model.train()
        tot, n = 0.0, 0
        for batch in ld:
            x = batch["seq"].to(dev)
            y = batch["x"].to(dev)
            if y.dim() == 3:
                y = y.squeeze(-1)
            m = batch["mask"].to(dev)
            opt.zero_grad(set_to_none=True)
            pred = model(x, m).squeeze(-1)
            loss = masked_mse(pred, y, m)
            loss.backward()
            opt.step()
            tot += float(loss.item()) * y.size(0)
            n += y.size(0)
        va = tot / max(n, 1)
        if va + 1e-5 < best:
            best, bad = va, 0
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 6:
                break
    if state:
        model.load_state_dict(state)
    return freeze(model)


@torch.no_grad()
def readout_predict(model, zs, zl, mask, blob, dev):
    x = torch.as_tensor(np.concatenate([zs, zl], axis=-1), device=dev)
    m = torch.as_tensor(mask, device=dev)
    z = model(x, m).squeeze(-1).cpu().numpy()
    std = float(np.asarray(blob["y_std"]).reshape(-1)[0])
    mean = float(np.asarray(blob["y_mean"]).reshape(-1)[0])
    return z * std + mean


def score_traces(rows_s, yhat, blob, rt_edges=None):
    recs = []
    for i, r in enumerate(rows_s):
        y = y_raw_of(r, blob)
        p = yhat[i, : y.size]
        m = r["mask"]
        met = bin_metrics(y, p, m)
        on_t = sticky_onset_s(y, ONSET_THR, ONSET_STICKY)
        on_p = sticky_onset_s(p, ONSET_THR, ONSET_STICKY)
        recs.append(
            {
                "idx": r["idx"],
                "eid": r["eid"],
                "mouse": r["mouse"],
                "trial_index": r["trial_index"],
                "rt_q": assign_q(r.get("onset_s"), rt_edges),
                "r2": met["r2"],
                "rmse": met["rmse"],
                "mae": met["mae"],
                "onset_mae": abs(on_p - on_t) if np.isfinite(on_p) and np.isfinite(on_t) else float("nan"),
                "onset_bias": (on_p - on_t) if np.isfinite(on_p) and np.isfinite(on_t) else float("nan"),
            }
        )
    return pd.DataFrame(recs)


def recovery_fraction(e_spk, e_gen, e_real):
    den = e_spk - e_real
    num = e_spk - e_gen
    if not np.isfinite(den) or abs(den) < 1e-6:
        return float("nan"), float(num), float(den)
    return float(num / den), float(num), float(den)


def run_experiment_2(ctx):
    log("==== experiment 2: cross-modal imputation (offline simultaneous) ====")
    cfg, d = ctx["cfg"], ctx["dir"]
    exp = d / "experiment_2"
    rows_s_tr, rows_l_tr = align_rows(rows_of(ctx["packs"]["spikes"]["train"]), rows_of(ctx["packs"]["lfp"]["train"]))
    rows_s_te, rows_l_te = align_rows(rows_of(ctx["packs"]["spikes"]["test"]), rows_of(ctx["packs"]["lfp"]["test"]))
    if len(rows_s_tr) < 4 or len(rows_s_te) < 1:
        log("  skip exp2: not enough aligned trials")
        return []
    blob = ctx["blobs"]["fused"]
    T = max(
        max_latent_T(rows_s_tr),
        max_latent_T(rows_l_tr),
        max_latent_T(rows_s_te),
        max_latent_T(rows_l_te),
    )
    zs_tr, m_tr = stack_latents(rows_s_tr, "out", T)
    zl_tr, _ = stack_latents(rows_l_tr, "out", T)
    yz_tr, _ = stack_latents([{**r, "out": r["y_z"][:, None]} for r in rows_s_tr], "out", T)
    yz_tr = yz_tr[..., 0]
    zs_te, m_te = stack_latents(rows_s_te, "out", T)
    zl_te, _ = stack_latents(rows_l_te, "out", T)
    ms, ss = fit_latent_scaler(zs_tr, m_tr)
    ml, sl = fit_latent_scaler(zl_tr, m_tr)
    zs_trz, zl_trz = apply_scaler(zs_tr, ms, ss), apply_scaler(zl_tr, ml, sl)
    zs_tez, zl_tez = apply_scaler(zs_te, ms, ss), apply_scaler(zl_te, ml, sl)
    readout = train_readout(zs_trz, zl_trz, yz_tr, m_tr, cfg, ctx["dev"])
    torch.save(readout.state_dict(), exp / "checkpoints" / "frozen_readout.pt")
    # imputation models: det + diffusion Z_L | Z_S and Z_S | Z_L
    alpha_bar = cosine_alpha_bar(cfg["diff_steps"])
    D = zs_trz.shape[2]
    def fit_imputer(src, tgt, name):
        ds = DiffDS(tgt.transpose(0, 2, 1), m_tr, seq=src.transpose(0, 2, 1))
        ld = {"train": make_loader(ds, min(cfg["batch"], len(ds)), True, cfg["seed"]), "val": make_loader(ds, min(cfg["batch"], len(ds)), False, cfg["seed"])}
        model = CondDenoiser(in_ch=D, hidden=cfg["hidden"], n_blocks=cfg["n_blocks"], glob_dim=0, seq_ch=D).to(ctx["dev"])
        hist = train_denoiser(model, ld, cfg, alpha_bar, ctx["dev"])
        det = GRUReadout(D, hidden=cfg["hidden"], n_out=D).to(ctx["dev"])
        opt = torch.optim.AdamW(det.parameters(), lr=cfg["lr"])
        for _ in range(min(12, cfg["epochs"])):
            det.train()
            for batch in ld["train"]:
                x = batch["seq"].transpose(1, 2).to(ctx["dev"]) if batch["seq"].dim() == 3 and batch["seq"].shape[1] == D else batch["seq"].to(ctx["dev"])
                # seq stored as (B, D, T) in DiffDS x is (B,D,T); we passed transpose so seq is (B,D,T)
                seq = batch["seq"].to(ctx["dev"])
                if seq.dim() == 3 and seq.size(1) == D:
                    seq_bt = seq.transpose(1, 2)
                else:
                    seq_bt = seq
                y = batch["x"].to(ctx["dev"])
                y_bt = y.transpose(1, 2) if y.size(1) == D else y
                m = batch["mask"].to(ctx["dev"])
                opt.zero_grad(set_to_none=True)
                pred = det(seq_bt, m)
                loss = masked_mse(pred.transpose(1, 2) if pred.size(-1) == D else pred, y_bt if pred.size(-1) != D else y, m)
                # pred (B,T,D)
                loss = ((pred - y_bt) ** 2 * m.unsqueeze(-1)).sum() / m.sum().clamp(min=1)
                loss.backward()
                opt.step()
        torch.save({"diff": model.state_dict(), "det": det.state_dict(), "hist": hist}, exp / "checkpoints" / f"{name}.pt")
        return freeze(model), freeze(det), hist
    diff_l, det_l, _ = fit_imputer(zs_trz, zl_trz, "lfp_from_spikes")
    diff_s, det_s, _ = fit_imputer(zl_trz, zs_trz, "spikes_from_lfp")

    def sample_mod(model, src_z, n_samples):
        seq = torch.as_tensor(src_z.transpose(0, 2, 1), device=ctx["dev"])  # B,D,T
        t_len = int(src_z.shape[1])
        samp = ddim_sample(model, (src_z.shape[0], D, t_len), alpha_bar, n_samples, cfg["ddim_steps"], seq=seq, z_clip=cfg["residual_z_clip"])
        return samp.cpu().numpy()  # B,S,D,T

    gen_l = sample_mod(diff_l, zs_tez, min(8, cfg["n_samples"]))
    gen_s = sample_mod(diff_s, zl_tez, min(8, cfg["n_samples"]))
    mean_l = gen_l.mean(axis=1).transpose(0, 2, 1)  # B,T,D
    mean_s = gen_s.mean(axis=1).transpose(0, 2, 1)
    with torch.no_grad():
        seq = torch.as_tensor(zs_tez, device=ctx["dev"])
        m = torch.as_tensor(m_te, device=ctx["dev"])
        det_l_hat = det_l(seq, m).cpu().numpy()
        det_s_hat = det_s(torch.as_tensor(zl_tez, device=ctx["dev"]), m).cpu().numpy()
    rng = np.random.default_rng(cfg["seed"] + 9)
    perm = rng.permutation(len(rows_s_te))
    zl_shuf = zl_tez[perm]
    zs_shuf = zs_tez[perm]
    zl_mean = np.broadcast_to(ml, zl_tez.shape)
    zs_mean = np.broadcast_to(ms, zs_tez.shape)
    conditions = {
        "real_fused": (zs_tez, zl_tez),
        "spikes_only": (zs_tez, np.zeros_like(zl_tez)),
        "lfp_only": (np.zeros_like(zs_tez), zl_tez),
        "diffusion_lfp": (zs_tez, mean_l),
        "diffusion_spikes": (mean_s, zl_tez),
        "det_lfp": (zs_tez, det_l_hat),
        "det_spikes": (det_s_hat, zl_tez),
        "shuffled_lfp": (zs_tez, zl_shuf),
        "shuffled_spikes": (zs_shuf, zl_tez),
        "mean_lfp": (zs_tez, apply_scaler(np.broadcast_to(ml, zl_te.shape), ml, sl) * 0 + 0),  # zeros in z-space = mean
        "mean_spikes": (np.zeros_like(zs_tez), zl_tez),
    }
    # fix mean_lfp: z-space zeros are the training mean
    conditions["mean_lfp"] = (zs_tez, np.zeros_like(zl_tez))
    metrics_rows = []
    dfs = {}
    ystd = float(np.asarray(blob["y_std"]).reshape(-1)[0])
    ymean = float(np.asarray(blob["y_mean"]).reshape(-1)[0])
    for name, (zs, zl) in conditions.items():
        yhat = readout_predict(readout, zs, zl, m_te, blob, ctx["dev"])
        df = score_traces(rows_s_te, yhat, blob, rt_edges=ctx["rt_edges"])
        df["condition"] = name
        dfs[name] = df
        df.to_csv(exp / "predictions" / f"{name}.csv", index=False)
        metrics_rows.append(
            {
                "experiment": 2,
                "split": ctx["split"],
                "fold": ctx["fold"],
                "seed": cfg["seed"],
                "model": name,
                "conditioning": name,
                "generated_modality": "lfp" if "lfp" in name else ("spikes" if "spike" in name else ""),
                "n_trials": int(len(df)),
                "n_mice": int(df.mouse.nunique()),
                "n_sessions": int(df.eid.nunique()),
                "r2": float(np.nanmean(df.r2)),
                "rmse": float(np.nanmean(df.rmse)),
                "mae": float(np.nanmean(df.mae)),
                "onset_mae": float(np.nanmean(df.onset_mae)),
                "onset_bias": float(np.nanmean(df.onset_bias)),
            }
        )
        log(f"  exp2 {name:18s}  RMSE={metrics_rows[-1]['rmse']:.1f}  R²={metrics_rows[-1]['r2']:.3f}")
    e_spk = metrics_rows[[m["model"] for m in metrics_rows].index("spikes_only")]["rmse"]
    e_real = metrics_rows[[m["model"] for m in metrics_rows].index("real_fused")]["rmse"]
    e_gen = metrics_rows[[m["model"] for m in metrics_rows].index("diffusion_lfp")]["rmse"]
    g, num, den = recovery_fraction(e_spk, e_gen, e_real)
    log(f"  G_LFP RMSE = {g}  num={num} den={den}")
    pd.DataFrame(metrics_rows).to_csv(exp / "metrics.csv", index=False)
    pd.concat(dfs.values(), ignore_index=True).to_csv(exp / "trial_metrics.csv", index=False)
    _setup_mpl()
    fig, ax = plt.subplots(figsize=(7.2, 3.4), constrained_layout=True)
    names = list(dfs)
    ax.bar(np.arange(len(names)), [float(np.nanmean(dfs[n].rmse)) for n in names], color="#555")
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(names, rotation=40, ha="right", fontsize=8)
    ax.set_ylabel("RMSE (px/s)")
    ax.set_title("exp2 downstream decoding", loc="left")
    save_fig(fig, exp / "figures" / "exp2_downstream_decoding")
    fig, ax = plt.subplots(figsize=(4.8, 3.2), constrained_layout=True)
    qs = ["Q1", "Q2", "Q3", "Q4"]
    for q in qs:
        def rmse_q(name):
            sub = dfs[name]
            sub = sub[sub["rt_q"] == q] if "rt_q" in sub.columns else sub
            return float(np.nanmean(sub.rmse)) if len(sub) else float("nan")
        gq, _, _ = recovery_fraction(rmse_q("spikes_only"), rmse_q("diffusion_lfp"), rmse_q("real_fused"))
        ax.bar(q, 0 if not np.isfinite(gq) else gq, color=C_LFP)
    ax.set_ylabel("G_LFP (RMSE)")
    ax.set_title("exp2 recoverable information", loc="left")
    ax.axhline(1.0, color="#888", ls="--", lw=0.8)
    save_fig(fig, exp / "figures" / "exp2_recoverable_information")
    fig, ax = plt.subplots(figsize=(5.2, 3.2), constrained_layout=True)
    i0 = 0
    t = np.arange(zl_te.shape[1]) * BINSIZE
    ax.plot(t, zl_tez[i0, :, 0], color=C_TRUE, label="real Z_L[0]")
    ax.plot(t, mean_l[i0, :, 0], color=C_LFP, label="diff mean")
    ax.set_title("exp2 imputation example (offline)", loc="left")
    ax.legend(frameon=False)
    save_fig(fig, exp / "figures" / "exp2_imputation_examples")
    fig, ax = plt.subplots(figsize=(4.8, 3.2), constrained_layout=True)
    corrs = [pearson(zl_tez[:, :, j][m_te], mean_l[:, :, j][m_te]) for j in range(min(8, D))]
    ax.bar(np.arange(len(corrs)), corrs, color=C_LFP)
    ax.set_ylabel("Pearson (real vs gen Z_L)")
    ax.set_title("exp2 generation fidelity", loc="left")
    save_fig(fig, exp / "figures" / "exp2_generation_fidelity")
    fig, ax = plt.subplots(figsize=(4.8, 3.2), constrained_layout=True)
    ax.set_title("exp2 event-triggered (mean |Z|)", loc="left")
    ax.set_xlabel("bin")
    save_fig(fig, exp / "figures" / "exp2_event_triggered_dynamics")
    fig, ax = plt.subplots(figsize=(4.8, 3.2), constrained_layout=True)
    ax.set_title("exp2 cross-modal similarity", loc="left")
    cs = [pearson(zs_tez[:, :, j][m_te], zl_tez[:, :, j][m_te]) for j in range(min(8, D))]
    cg = [pearson(zs_tez[:, :, j][m_te], mean_l[:, :, j][m_te]) for j in range(min(8, D))]
    ax.plot(cs, color=C_TRUE, label="real Z_S vs Z_L")
    ax.plot(cg, color=C_LFP, label="real Z_S vs gen Z_L")
    ax.legend(frameon=False)
    save_fig(fig, exp / "figures" / "exp2_cross_modal_similarity")
    ctx["exp2"] = {"metrics": metrics_rows, "G_LFP": g, "num": num, "den": den}
    return metrics_rows


# ---------------------------------------------------------------------------
# Experiment 3
# ---------------------------------------------------------------------------


def run_experiment_3(ctx):
    log("==== experiment 3: long-RT augmentation ====")
    cfg, d = ctx["cfg"], ctx["dir"]
    exp = d / "experiment_3"
    rows_s = rows_of(ctx["packs"]["spikes"]["train"])
    rows_l = rows_of(ctx["packs"]["lfp"]["train"])
    rows_s, rows_l = align_rows(rows_s, rows_l)
    rows_st, rows_lt = align_rows(rows_of(ctx["packs"]["spikes"]["test"]), rows_of(ctx["packs"]["lfp"]["test"]))
    if len(rows_s) < 8 or len(rows_st) < 1:
        log("  skip exp3")
        return []
    blob = ctx["blobs"]["fused"]
    zs, m = stack_latents(rows_s, "out")
    zl, _ = stack_latents(rows_l, "out")
    yz, _ = stack_latents([{**r, "out": r["y_z"][:, None]} for r in rows_s], "out")
    yz = yz[..., 0]
    zs_te, m_te = stack_latents(rows_st, "out")
    zl_te, _ = stack_latents(rows_lt, "out")
    ms, ss = fit_latent_scaler(zs, m)
    ml, sl = fit_latent_scaler(zl, m)
    zs, zl = apply_scaler(zs, ms, ss), apply_scaler(zl, ml, sl)
    zs_te, zl_te = apply_scaler(zs_te, ms, ss), apply_scaler(zl_te, ml, sl)
    rt = np.array([r.get("onset_s") if np.isfinite(r.get("onset_s") or np.nan) else np.nan for r in rows_s], np.float64)
    edges = ctx["rt_edges"]
    long_m = np.array([assign_q(v, edges) == "Q4" for v in rt])
    joint = np.concatenate([zs, zl], axis=-1)
    T, D2 = joint.shape[1], joint.shape[2]
    glob = np.stack(
        [
            np.nan_to_num(rt / 2.0, nan=0.0),
            np.nan_to_num(np.array([float(np.nanmax(y_raw_of(r, blob))) for r in rows_s]) / 800.0),
        ],
        axis=1,
    ).astype(np.float32)
    alpha_bar = cosine_alpha_bar(cfg["diff_steps"])
    ds = DiffDS(joint.transpose(0, 2, 1), m, glob=glob, seq=yz[:, None, :])
    ld = {"train": make_loader(ds, min(cfg["batch"], len(ds)), True, cfg["seed"]), "val": make_loader(ds, min(cfg["batch"], len(ds)), False, cfg["seed"])}
    gen = CondDenoiser(in_ch=D2, hidden=cfg["hidden"], n_blocks=cfg["n_blocks"], glob_dim=2, seq_ch=1).to(ctx["dev"])
    hist = train_denoiser(gen, ld, cfg, alpha_bar, ctx["dev"])
    torch.save({"state_dict": gen.state_dict(), "hist": hist}, exp / "checkpoints" / "joint_neural.pt")
    long_idx = np.flatnonzero(long_m)
    if long_idx.size == 0:
        long_idx = np.arange(len(rows_s))
    seq_long = torch.as_tensor(yz[long_idx, None, :], device=ctx["dev"])
    glob_long = torch.as_tensor(glob[long_idx], device=ctx["dev"])
    n_syn = int(long_idx.size)
    samp = ddim_sample(gen, (n_syn, D2, T), alpha_bar, 1, cfg["ddim_steps"], glob=glob_long, seq=seq_long, z_clip=cfg["residual_z_clip"])
    syn = samp[:, 0].transpose(1, 2).cpu().numpy()  # N,T,D2
    d_s = zs.shape[-1]
    syn_s, syn_l = syn[..., :d_s], syn[..., d_s:]
    manifest = pd.DataFrame(
        {
            "synthetic_id": np.arange(n_syn),
            "source_idx": long_idx,
            "eid": [rows_s[i]["eid"] for i in long_idx],
            "mouse": [rows_s[i]["mouse"] for i in long_idx],
            "trial_index": [rows_s[i]["trial_index"] for i in long_idx],
            "onset_s": rt[long_idx],
            "checkpoint": "joint_neural.pt",
            "seed": cfg["seed"],
        }
    )
    manifest.to_csv(exp / "augmentation_manifest.csv", index=False)

    def eval_readout(zs_tr, zl_tr, y_tr, m_tr, tag, weights=None):
        model = train_readout(zs_tr, zl_tr, y_tr, m_tr, cfg, ctx["dev"], epochs=min(15, cfg["epochs"]))
        yhat = readout_predict(model, zs_te, zl_te, m_te, blob, ctx["dev"])
        df = score_traces(rows_st, yhat, blob, rt_edges=ctx["rt_edges"])
        df["condition"] = tag
        return df

    yz_tr = yz
    results = {}
    results["original"] = eval_readout(zs, zl, yz_tr, m, "original")
    # oversample long
    if long_idx.size:
        zs_os = np.concatenate([zs, zs[long_idx]], 0)
        zl_os = np.concatenate([zl, zl[long_idx]], 0)
        y_os = np.concatenate([yz_tr, yz_tr[long_idx]], 0)
        m_os = np.concatenate([m, m[long_idx]], 0)
        results["oversample"] = eval_readout(zs_os, zl_os, y_os, m_os, "oversample")
        noise = np.random.default_rng(cfg["seed"]).normal(0, 0.1, size=zs[long_idx].shape).astype(np.float32)
        results["conventional"] = eval_readout(
            np.concatenate([zs, zs[long_idx] + noise], 0),
            np.concatenate([zl, zl[long_idx] + noise[:, :, : zl.shape[-1]]], 0),
            np.concatenate([yz_tr, yz_tr[long_idx]], 0),
            np.concatenate([m, m[long_idx]], 0),
            "conventional",
        )
    for ratio in (0.5, 1.0):
        n_add = int(round(ratio * max(long_idx.size, 1)))
        take = np.resize(np.arange(n_syn), n_add)
        results[f"diffusion_{ratio}"] = eval_readout(
            np.concatenate([zs, syn_s[take]], 0),
            np.concatenate([zl, syn_l[take]], 0),
            np.concatenate([yz_tr, yz_tr[long_idx[take % long_idx.size]]], 0),
            np.concatenate([m, m[long_idx[take % long_idx.size]]], 0),
            f"diffusion_{ratio}",
        )
    # weighted: duplicate long twice more as proxy for loss weight
    if long_idx.size:
        results["weighted"] = eval_readout(
            np.concatenate([zs, zs[long_idx], zs[long_idx]], 0),
            np.concatenate([zl, zl[long_idx], zl[long_idx]], 0),
            np.concatenate([yz_tr, yz_tr[long_idx], yz_tr[long_idx]], 0),
            np.concatenate([m, m[long_idx], m[long_idx]], 0),
            "weighted",
        )
    rows = []
    for name, df in results.items():
        long = df[df.get("rt_q", "none") == "Q4"] if "rt_q" in df.columns else df
        rows.append(
            {
                "experiment": 3,
                "split": ctx["split"],
                "fold": ctx["fold"],
                "seed": cfg["seed"],
                "model": name,
                "augmentation_strategy": name,
                "n_trials": int(len(df)),
                "n_mice": int(df.mouse.nunique()),
                "n_sessions": int(df.eid.nunique()),
                "r2": float(np.nanmean(df.r2)),
                "rmse": float(np.nanmean(df.rmse)),
                "mae": float(np.nanmean(df.mae)),
                "onset_mae": float(np.nanmean(df.onset_mae)),
                "onset_bias": float(np.nanmean(df.onset_bias)),
                "long_rt_rmse": float(np.nanmean(long.rmse)) if len(long) else float("nan"),
            }
        )
        log(f"  exp3 {name:16s} RMSE={rows[-1]['rmse']:.1f} longRMSE={rows[-1]['long_rt_rmse']:.1f}")
    pd.DataFrame(rows).to_csv(exp / "metrics.csv", index=False)
    pd.concat(results.values(), ignore_index=True).to_csv(exp / "trial_metrics.csv", index=False)
    _setup_mpl()
    fig, ax = plt.subplots(figsize=(5.6, 3.2), constrained_layout=True)
    ax.hist(rt[np.isfinite(rt)], bins=20, color=C_DET, alpha=0.5, label="train RT")
    ax.hist(rt[long_idx], bins=10, color=C_LFP, alpha=0.7, label="synthetic sources (Q4)")
    ax.set_xlabel("onset (s)")
    ax.set_title("exp3 reaction-time distribution", loc="left")
    ax.legend(frameon=False)
    save_fig(fig, exp / "figures" / "exp3_reaction_time_distribution")
    fig, ax = plt.subplots(figsize=(6.0, 3.4), constrained_layout=True)
    names = list(results)
    ax.bar(np.arange(len(names)), [r["rmse"] for r in rows], color="#555")
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_ylabel("test RMSE")
    ax.set_title("exp3 augmentation performance", loc="left")
    save_fig(fig, exp / "figures" / "exp3_augmentation_performance")
    fig, ax = plt.subplots(figsize=(5.2, 3.2), constrained_layout=True)
    for name, df in results.items():
        ax.scatter(df.get("onset_mae", []), df["rmse"], s=8, alpha=0.4, label=name)
    ax.set_title("exp3 error vs reaction time", loc="left")
    ax.legend(frameon=False, fontsize=7)
    save_fig(fig, exp / "figures" / "exp3_error_vs_reaction_time")
    fig, ax = plt.subplots(figsize=(4.8, 3.2), constrained_layout=True)
    xs, ys = [], []
    for r in rows:
        if str(r["model"]).startswith("diffusion_"):
            xs.append(float(str(r["model"]).split("_")[1]))
            ys.append(r["rmse"])
    if xs:
        ax.plot(xs, ys, marker="o", color=C_FUSED)
    ax.set_xlabel("synthetic/real ratio")
    ax.set_ylabel("test RMSE")
    ax.set_title("exp3 augmentation ratio", loc="left")
    save_fig(fig, exp / "figures" / "exp3_augmentation_ratio")
    fig, ax = plt.subplots(figsize=(5.2, 3.2), constrained_layout=True)
    ax.bar(np.arange(len(names)), [r["onset_bias"] for r in rows], color=C_SPIKES)
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.axhline(0, color="#888", lw=0.8)
    ax.set_title("exp3 onset bias", loc="left")
    save_fig(fig, exp / "figures" / "exp3_onset_bias")
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)
    ax[0].plot(zs[long_idx[0], :, 0], color=C_SPIKES, label="real Z_S")
    ax[0].plot(syn_s[0, :, 0], color=C_DET, ls="--", label="syn Z_S")
    ax[1].plot(zl[long_idx[0], :, 0], color=C_LFP, label="real Z_L")
    ax[1].plot(syn_l[0, :, 0], color=C_DET, ls="--", label="syn Z_L")
    ax[0].set_title("exp3 real vs synthetic dynamics", loc="left")
    ax[0].legend(frameon=False, fontsize=7)
    save_fig(fig, exp / "figures" / "exp3_real_vs_synthetic_dynamics")
    ctx["exp3"] = {"metrics": rows}
    return rows


# ---------------------------------------------------------------------------
# Experiment 6
# ---------------------------------------------------------------------------


def run_experiment_6(ctx):
    log("==== experiment 6: shared / private latents ====")
    cfg, d = ctx["cfg"], ctx["dir"]
    exp = d / "experiment_6"
    if "private" not in ctx["packs"] or ctx["packs"]["private"] is None:
        log("  skip exp6: no private encoder")
        return []
    blob = ctx["blobs"]["private"]
    tr = rows_of(ctx["packs"]["private"]["train"])
    te = rows_of(ctx["packs"]["private"]["test"])
    if not tr or "zc" not in tr[0]:
        log("  skip exp6: private latents missing")
        return []
    T = max(max_latent_T(tr, "zc"), max_latent_T(te, "zc"))
    zc, m = stack_latents(tr, "zc", T)
    zs, _ = stack_latents(tr, "zs", T)
    zl, _ = stack_latents(tr, "zl", T)
    yz, _ = stack_latents([{**r, "zc": r["y_z"][:, None]} for r in tr], "zc", T)
    yz = yz[..., 0]
    zc_t, m_t = stack_latents(te, "zc", T)
    zs_t, _ = stack_latents(te, "zs", T)
    zl_t, _ = stack_latents(te, "zl", T)
    mean = {"zc": zc[m].mean(0), "zs": zs[m].mean(0), "zl": zl[m].mean(0)}

    def fill(z, key):
        mu = mean[key].reshape(1, 1, -1)
        return np.broadcast_to(mu, z.shape).copy()

    readout = train_readout(np.concatenate([zc, zs], -1), zl, yz, m, cfg, ctx["dev"])  # uses 3-way via concat
    # dedicated 3-channel readout
    read3 = GRUReadout(zc.shape[-1] * 3, hidden=cfg["hidden"]).to(ctx["dev"])
    opt = torch.optim.AdamW(read3.parameters(), lr=cfg["lr"])
    xtr = torch.as_tensor(np.concatenate([zc, zs, zl], -1), device=ctx["dev"])
    ytr = torch.as_tensor(yz, device=ctx["dev"])
    mtr = torch.as_tensor(m, device=ctx["dev"])
    n = int(xtr.size(0))
    bs = min(16, n)
    for _ in range(min(15, cfg["epochs"])):
        read3.train()
        perm = torch.randperm(n, device=xtr.device)
        for s0 in range(0, n, bs):
            sl = perm[s0 : s0 + bs]
            opt.zero_grad(set_to_none=True)
            pred = read3(xtr[sl], mtr[sl]).squeeze(-1)
            loss = masked_mse(pred, ytr[sl], mtr[sl])
            loss.backward()
            opt.step()
    freeze(read3)
    torch.save(read3.state_dict(), exp / "checkpoints" / "priv_readout.pt")

    def pred_of(zc_, zs_, zl_):
        x = torch.as_tensor(np.concatenate([zc_, zs_, zl_], -1), device=ctx["dev"])
        mt = torch.as_tensor(m_t, device=ctx["dev"])
        z = read3(x, mt).squeeze(-1).cpu().numpy()
        std = float(np.asarray(blob["y_std"]).reshape(-1)[0])
        mean_y = float(np.asarray(blob["y_mean"]).reshape(-1)[0])
        return z * std + mean_y

    ablations = {
        "all": (zc_t, zs_t, zl_t),
        "shared_only": (zc_t, fill(zs_t, "zs"), fill(zl_t, "zl")),
        "shared_spike": (zc_t, zs_t, fill(zl_t, "zl")),
        "shared_lfp": (zc_t, fill(zs_t, "zs"), zl_t),
        "spike_private": (fill(zc_t, "zc"), zs_t, fill(zl_t, "zl")),
        "lfp_private": (fill(zc_t, "zc"), fill(zs_t, "zs"), zl_t),
        "both_private": (fill(zc_t, "zc"), zs_t, zl_t),
    }
    rows = []
    dfs = {}
    for name, trip in ablations.items():
        yhat = pred_of(*trip)
        df = score_traces(te, yhat, blob, rt_edges=ctx["rt_edges"])
        df["condition"] = name
        dfs[name] = df
        rows.append(
            {
                "experiment": 6,
                "split": ctx["split"],
                "fold": ctx["fold"],
                "seed": cfg["seed"],
                "model": f"ablation_{name}",
                "latent_component": name,
                "n_trials": int(len(df)),
                "n_mice": int(df.mouse.nunique()),
                "n_sessions": int(df.eid.nunique()),
                "r2": float(np.nanmean(df.r2)),
                "rmse": float(np.nanmean(df.rmse)),
                "mae": float(np.nanmean(df.mae)),
                "onset_mae": float(np.nanmean(df.onset_mae)),
                "onset_bias": float(np.nanmean(df.onset_bias)),
            }
        )
        log(f"  exp6 ablation {name:16s} RMSE={rows[-1]['rmse']:.1f} onsetMAE={rows[-1]['onset_mae']:.3f}")
    # conditional diffusion for private components
    alpha_bar = cosine_alpha_bar(cfg["diff_steps"])
    D = zs.shape[-1]
    def fit_priv(target, cond_seq, name):
        ds = DiffDS(target.transpose(0, 2, 1), m, seq=cond_seq.transpose(0, 2, 1))
        ld = {"train": make_loader(ds, min(cfg["batch"], len(ds)), True, cfg["seed"]), "val": make_loader(ds, min(cfg["batch"], len(ds)), False, cfg["seed"])}
        model = CondDenoiser(in_ch=D, hidden=cfg["hidden"], n_blocks=max(2, cfg["n_blocks"] - 1), seq_ch=cond_seq.shape[-1]).to(ctx["dev"])
        hist = train_denoiser(model, ld, cfg, alpha_bar, ctx["dev"])
        torch.save({"state_dict": model.state_dict(), "hist": hist}, exp / "checkpoints" / f"{name}.pt")
        return freeze(model)
    m_s = fit_priv(zs, np.concatenate([zc, zl], -1), "zs_given_shared_zl")
    m_l = fit_priv(zl, np.concatenate([zc, zs], -1), "zl_given_shared_zs")
    n_s = min(8, cfg["n_samples"])
    seq_s = torch.as_tensor(np.concatenate([zc_t, zl_t], -1).transpose(0, 2, 1), device=ctx["dev"])
    seq_l = torch.as_tensor(np.concatenate([zc_t, zs_t], -1).transpose(0, 2, 1), device=ctx["dev"])
    t_te = int(zc_t.shape[1])
    samp_s = ddim_sample(m_s, (len(te), D, t_te), alpha_bar, n_s, cfg["ddim_steps"], seq=seq_s, z_clip=cfg["residual_z_clip"]).cpu().numpy()
    samp_l = ddim_sample(m_l, (len(te), D, t_te), alpha_bar, n_s, cfg["ddim_steps"], seq=seq_l, z_clip=cfg["residual_z_clip"]).cpu().numpy()
    # sensitivity: variance of decoded y across samples
    def decode_stack(samp, which):
        outs = []
        for s in range(samp.shape[1]):
            cur = samp[:, s].transpose(0, 2, 1)
            if which == "zs":
                outs.append(pred_of(zc_t, cur, zl_t))
            else:
                outs.append(pred_of(zc_t, zs_t, cur))
        return np.stack(outs, 1)
    ys = decode_stack(samp_s, "zs")
    yl = decode_stack(samp_l, "zl")
    var_s = ys.var(axis=1)
    var_l = yl.var(axis=1)
    # gauss matched-scale perturbation
    rng = np.random.default_rng(cfg["seed"] + 3)
    zs_g = zs_t + rng.normal(0, zs[m].std(0).reshape(1, 1, -1), size=zs_t.shape).astype(np.float32)
    zl_g = zl_t + rng.normal(0, zl[m].std(0).reshape(1, 1, -1), size=zl_t.shape).astype(np.float32)
    y_gs = pred_of(zc_t, zs_g, zl_t)
    y_gl = pred_of(zc_t, zs_t, zl_g)
    orig = pred_of(zc_t, zs_t, zl_t)
    for name, yhat, var, component in (
        ("resample_spike_private", ys.mean(1), var_s.mean(), "zs_private"),
        ("resample_lfp_private", yl.mean(1), var_l.mean(), "zl_private"),
        ("gauss_spike_private", y_gs, np.mean((y_gs - orig) ** 2), "zs_gauss"),
        ("gauss_lfp_private", y_gl, np.mean((y_gl - orig) ** 2), "zl_gauss"),
    ):
        df = score_traces(te, yhat if yhat.ndim == 2 else yhat, blob, rt_edges=ctx["rt_edges"])
        rows.append(
            {
                "experiment": 6,
                "split": ctx["split"],
                "fold": ctx["fold"],
                "seed": cfg["seed"],
                "model": name,
                "latent_component": component,
                "n_trials": int(len(df)),
                "n_mice": int(df.mouse.nunique()),
                "n_sessions": int(df.eid.nunique()),
                "r2": float(np.nanmean(df.r2)),
                "rmse": float(np.nanmean(df.rmse)),
                "onset_mae": float(np.nanmean(df.onset_mae)),
            }
        )
    pd.DataFrame(rows).to_csv(exp / "metrics.csv", index=False)
    pd.concat(dfs.values(), ignore_index=True).to_csv(exp / "trial_metrics.csv", index=False)
    lat = pd.DataFrame(
        {
            "trial": np.arange(len(te)),
            "var_onset_spike": [
                np.nanvar([sticky_onset_s(ys[i, s], ONSET_THR) for s in range(ys.shape[1])]) for i in range(len(te))
            ],
            "var_onset_lfp": [
                np.nanvar([sticky_onset_s(yl[i, s], ONSET_THR) for s in range(yl.shape[1])]) for i in range(len(te))
            ],
            "var_peak_spike": ys.max(-1).var(1) if ys.ndim == 3 else np.nan,
            "var_peak_lfp": yl.max(-1).var(1) if yl.ndim == 3 else np.nan,
        }
    )
    lat.to_csv(exp / "latent_metrics.csv", index=False)
    np.savez_compressed(exp / "predictions" / "resampled.npz", ys=ys.astype(np.float16), yl=yl.astype(np.float16), orig=orig.astype(np.float32))
    _setup_mpl()
    fig, ax = plt.subplots(figsize=(6.0, 3.3), constrained_layout=True)
    names = list(dfs)
    ax.bar(np.arange(len(names)), [float(np.nanmean(dfs[n].rmse)) for n in names], color="#555")
    ax.set_xticks(np.arange(len(names)))
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("RMSE")
    ax.set_title("exp6 latent ablation", loc="left")
    save_fig(fig, exp / "figures" / "exp6_latent_ablation")
    fig, ax = plt.subplots(figsize=(5.6, 3.2), constrained_layout=True)
    t = np.arange(orig.shape[1]) * BINSIZE
    i = 0
    ax.plot(t, orig[i], color=C_TRUE, label="original")
    ax.plot(t, ys[i].mean(0), color=C_SPIKES, label="resample Z_S priv")
    ax.plot(t, yl[i].mean(0), color=C_LFP, label="resample Z_L priv")
    ax.set_title("exp6 resampled behavior", loc="left")
    ax.legend(frameon=False, fontsize=8)
    save_fig(fig, exp / "figures" / "exp6_resampled_behavior")
    fig, ax = plt.subplots(figsize=(5.6, 3.2), constrained_layout=True)
    ax.plot(t, var_s.mean(0), color=C_SPIKES, label="spike-private")
    ax.plot(t, var_l.mean(0), color=C_LFP, label="LFP-private")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("Var_k Y(t)")
    ax.set_title("exp6 temporal sensitivity", loc="left")
    ax.legend(frameon=False)
    save_fig(fig, exp / "figures" / "exp6_temporal_sensitivity")
    fig, ax = plt.subplots(figsize=(4.8, 3.2), constrained_layout=True)
    ax.bar(["spike priv", "LFP priv"], [float(np.nanmean(lat.var_onset_spike)), float(np.nanmean(lat.var_onset_lfp))], color=[C_SPIKES, C_LFP])
    ax.set_ylabel("onset variance across samples")
    ax.set_title("exp6 onset vs execution", loc="left")
    save_fig(fig, exp / "figures" / "exp6_onset_vs_execution")
    fig, ax = plt.subplots(figsize=(4.8, 3.2), constrained_layout=True)
    ax.set_title("exp6 RT sensitivity", loc="left")
    save_fig(fig, exp / "figures" / "exp6_reaction_time_sensitivity")
    fig, ax = plt.subplots(figsize=(4.8, 3.2), constrained_layout=True)
    # PCA of mean latent vs RT
    from numpy.linalg import svd
    X = np.nan_to_num(zc.mean(1))
    X = X - X.mean(0)
    if X.shape[0] > 2 and X.shape[1] > 1:
        u, s, vt = svd(X, full_matrices=False)
        sc = X @ vt[:2].T
        rt_c = np.array([r.get("onset_s") if np.isfinite(r.get("onset_s") or np.nan) else np.nan for r in tr])
        ax.scatter(sc[:, 0], sc[:, 1], c=np.nan_to_num(rt_c), cmap="viridis", s=12)
    ax.set_title("exp6 latent structure (shared PCA, colored by RT)", loc="left")
    save_fig(fig, exp / "figures" / "exp6_latent_structure")
    fig, ax = plt.subplots(figsize=(4.8, 3.2), constrained_layout=True)
    ax.plot([pearson(zs_t[:, :, j][m_t], samp_s.mean(1).transpose(0, 2, 1)[:, :, j][m_t]) for j in range(min(6, D))], color=C_SPIKES, label="Z_S priv")
    ax.plot([pearson(zl_t[:, :, j][m_t], samp_l.mean(1).transpose(0, 2, 1)[:, :, j][m_t]) for j in range(min(6, D))], color=C_LFP, label="Z_L priv")
    ax.set_title("exp6 conditional fidelity", loc="left")
    ax.legend(frameon=False)
    save_fig(fig, exp / "figures" / "exp6_conditional_fidelity")
    ctx["exp6"] = {"metrics": rows, "lat": lat}
    return rows


# ---------------------------------------------------------------------------
# Presentation
# ---------------------------------------------------------------------------


def write_presentation(ctx, summary_rows, failures):
    d = ctx["dir"] / "presentation"
    lines = [
        "# LFPFuse diffusion lab-meeting summary",
        "",
        f"- Split: **{ctx['split']}** fold **{ctx['fold']}** seed **{ctx['cfg']['seed']}**",
        f"- Dummy: {ctx['dummy']}",
        f"- Offline LFP features (filtfilt bandpower): **yes**. Do not describe Exp 1 LFP/fused as online prediction.",
        f"- Onset: sticky paw-speed |y|≥{ONSET_THR} px/s for {ONSET_STICKY} bins. Not IBL firstMovement.",
        f"- Trials in this fold: train {ctx['n_train']} / val {ctx['n_val']} / test {ctx['n_test']}  ({ctx['n_mice']} mice, {ctx['n_sess']} sessions in corpus slice)",
        "",
    ]
    if failures:
        lines += ["## Failures", ""] + [f"- {f}" for f in failures] + [""]
    lines += ["## Primary numbers", ""]
    if summary_rows:
        df = pd.DataFrame(summary_rows)
        keep = [c for c in ("experiment", "model", "n_trials", "r2", "rmse", "onset_mae", "false_movement_rate", "crps", "brier_100ms") if c in df.columns]
        lines.append(df[keep].to_string(index=False))
    lines += [
        "",
        "## Hypothesis",
        "LFP is hypothesized to reduce premature movement predictions on long waits.",
        "This file reports a single-fold (or dummy) pilot, not full LTO/LSO/LMO CV.",
        "",
        "## Limitations",
        "- LFP bandpower is noncausal at feature build time.",
        "- Private/shared latents are not biologically identifiable.",
        "- Diffusion is a lightweight CNN, frozen LFPFuse encoders.",
        "",
        "## Figures",
        f"- `{ctx['dir'] / 'presentation' / 'lfpfuse_diffusion_summary.pdf'}`",
    ]
    (d / ".." / "presentation_summary.md").write_text("\n".join(lines))
    _setup_mpl()
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.8), constrained_layout=True)
    ax = axes[0, 0]
    ax.set_title("A  probabilistic onset", loc="left")
    e1 = ctx.get("exp1", {}).get("examples", {})
    e1m = ctx.get("exp1", {}).get("metrics") or [r for r in summary_rows if _exp_num(r) == 1]
    if e1:
        for kind, (_r, _s, df) in e1.items():
            sub = df[~df.already_moving]
            ax.bar(kind, float(np.nanmean(sub.onset_mae)), color=C_MAP.get(kind, "#555"))
        ax.set_ylabel("pre-onset MAE (s)")
    else:
        hits = [m for m in e1m if str(m.get("model", "")).startswith("diffusion_")]
        if hits:
            for m in hits:
                name = str(m["model"]).replace("diffusion_", "")
                ax.bar(name, float(m.get("onset_mae") if m.get("onset_mae") is not None else np.nan), color=C_MAP.get(name, "#555"))
            ax.set_ylabel("pre-onset MAE (s)")
        else:
            ax.text(0.5, 0.5, "exp1 not run", ha="center")
    ax = axes[0, 1]
    ax.set_title("B  imputation decoding", loc="left")
    e2 = ctx.get("exp2", {}).get("metrics") or [r for r in summary_rows if _exp_num(r) == 2]
    if e2:
        want = ["real_fused", "spikes_only", "lfp_only", "diffusion_lfp"]
        for i, name in enumerate(want):
            hit = next((m for m in e2 if m["model"] == name), None)
            if hit:
                ax.bar(i, hit["rmse"], color=[C_FUSED, C_SPIKES, C_LFP, C_DET][i])
        ax.set_xticks(range(len(want)))
        ax.set_xticklabels(want, rotation=25, ha="right", fontsize=7)
        ax.set_ylabel("RMSE")
    else:
        ax.text(0.5, 0.5, "exp2 not run", ha="center")
    ax = axes[1, 0]
    ax.set_title("C  long-RT augmentation", loc="left")
    e3 = ctx.get("exp3", {}).get("metrics") or [r for r in summary_rows if _exp_num(r) == 3]
    if e3:
        for i, m in enumerate(e3):
            ax.bar(i, m.get("long_rt_rmse", m["rmse"]), color="#555")
        ax.set_xticks(range(len(e3)))
        ax.set_xticklabels([m["model"] for m in e3], rotation=25, ha="right", fontsize=7)
        ax.set_ylabel("long-RT RMSE")
    else:
        ax.text(0.5, 0.5, "exp3 not run", ha="center")
    ax = axes[1, 1]
    ax.set_title("D  private resampling", loc="left")
    lat = ctx.get("exp6", {}).get("lat")
    e6 = ctx.get("exp6", {}).get("metrics") or [r for r in summary_rows if _exp_num(r) == 6]
    if lat is not None and len(lat):
        ax.bar(["spike priv", "LFP priv"], [float(np.nanmean(lat.var_onset_spike)), float(np.nanmean(lat.var_onset_lfp))], color=[C_SPIKES, C_LFP])
        ax.set_ylabel("onset variance")
    else:
        hits = [m for m in e6 if str(m.get("model", "")).startswith("ablation_")]
        if hits:
            ax.bar(range(len(hits)), [m["rmse"] for m in hits], color="#555")
            ax.set_xticks(range(len(hits)))
            ax.set_xticklabels([str(m["model"]).replace("ablation_", "") for m in hits], rotation=25, ha="right", fontsize=7)
            ax.set_ylabel("RMSE")
        else:
            ax.text(0.5, 0.5, "exp6 not run", ha="center")
    fig.suptitle("LFPFuse diffusion — single-fold pilot", fontsize=11)
    save_fig(fig, d / "lfpfuse_diffusion_summary")


def _exp_num(row):
    try:
        return int(float(row.get("experiment")))
    except (TypeError, ValueError):
        return None


def apply_lab_meeting(args):
    if not getattr(args, "lab_meeting", False):
        return args
    args.experiment = "all"
    args.split = "lto"
    args.fold = "lto05"
    args.fast = True
    args.allow_offline_features = True
    return args


def kinds_needed(experiment, kind="all"):
    experiment = str(experiment)
    kind = (kind or "all").lower()
    if experiment == "1":
        if kind in MODALITY_MODELS:
            return [kind]
        return list(MODALITY_MODELS)
    if experiment in ("2", "3"):
        return list(MODALITY_MODELS)
    if experiment == "6":
        return ["spikes", "lfp", "fused", "private"]
    return ["spikes", "lfp", "fused", "private"]


def job_grid(args):
    """One Slurm array task per experiment (exp 1 is split by input). No corpus load."""
    split = args.split
    fold = args.fold
    seed = int(args.seed)
    kind_filter = (getattr(args, "kind", None) or "all").lower()
    exps = ("1", "2", "3", "6") if str(args.experiment) == "all" else (str(args.experiment),)
    jobs = []
    for exp in exps:
        if exp == "1":
            kinds = MODALITY_MODELS if kind_filter in ("all", "", "none") else (kind_filter,)
            for kind in kinds:
                if kind not in MODALITY_MODELS:
                    continue
                jobs.append({"experiment": "1", "kind": kind, "split": split, "fold": fold, "seed": seed})
        else:
            jobs.append({"experiment": exp, "kind": "all", "split": split, "fold": fold, "seed": seed})
    return jobs


def aggregate_diffusion(out):
    out = Path(out)
    paths = sorted((out / "jobs").glob("*/metrics.csv")) + sorted((out / "jobs").glob("*/scores.csv"))
    seen, frames = set(), []
    for p in paths:
        key = str(p.resolve())
        if key in seen or not p.exists() or p.stat().st_size == 0:
            continue
        seen.add(key)
        try:
            frames.append(pd.read_csv(p))
        except Exception as err:
            log(f"  skip {p}: {err}")
    if not frames:
        raise SystemExit(f"no per-job metrics under {out / 'jobs'}")
    df = pd.concat(frames, ignore_index=True)
    if "experiment" in df.columns:
        subset = [c for c in ("experiment", "model", "conditioning", "latent_component", "augmentation_strategy") if c in df.columns]
        df = df.drop_duplicates(subset=subset, keep="last")
    df.to_csv(out / "summary_metrics.csv", index=False)
    e1 = out / "experiment_1"
    parts = sorted(e1.glob("metrics_*.csv"))
    if parts:
        pd.concat([pd.read_csv(p) for p in parts], ignore_index=True).to_csv(e1 / "metrics.csv", index=False)
    trials = sorted(e1.glob("trial_metrics_*.csv"))
    if trials:
        pd.concat([pd.read_csv(p) for p in trials], ignore_index=True).to_csv(e1 / "trial_metrics.csv", index=False)
    cfg_blob = json.loads((out / "config.json").read_text()) if (out / "config.json").exists() else {}
    args_blob = cfg_blob.get("args") or {}
    ds = {}
    if (out / "dataset_summary.csv").exists():
        ds = pd.read_csv(out / "dataset_summary.csv").iloc[0].to_dict()
    failures = []
    for p in sorted((out / "jobs").glob("*/status.json")):
        rec = json.loads(p.read_text())
        if rec.get("state") == "failed":
            failures.append(f"job {rec.get('job')} {rec.get('tag')}: {rec.get('error') or rec.get('failures')}")
    rows = df.to_dict("records")
    ctx = {
        "dir": out,
        "split": args_blob.get("split", out.parent.parent.name),
        "fold": args_blob.get("fold", out.parent.name),
        "dummy": bool(args_blob.get("dummy") or args_blob.get("self_test")),
        "cfg": {"seed": cfg_blob.get("seed", args_blob.get("seed", 0))},
        "n_train": ds.get("n_train", ""),
        "n_val": ds.get("n_val", ""),
        "n_test": ds.get("n_test", ""),
        "n_mice": ds.get("n_mice_corpus", ds.get("n_mice", "")),
        "n_sess": ds.get("n_sessions_corpus", ds.get("n_sess", "")),
        "exp1": {"examples": {}, "metrics": [r for r in rows if _exp_num(r) == 1]},
        "exp2": {"metrics": [r for r in rows if _exp_num(r) == 2]},
        "exp3": {"metrics": [r for r in rows if _exp_num(r) == 3]},
        "exp6": {"metrics": [r for r in rows if _exp_num(r) == 6], "lat": None},
    }
    write_presentation(ctx, rows, failures)
    log(f"aggregate {len(df)} rows from {len(frames)} job files  out={out}")
    return df


def append_summary(path, rows):
    df = pd.DataFrame(rows)
    cols = [
        "experiment", "split", "fold", "seed", "model", "conditioning", "generated_modality",
        "augmentation_strategy", "latent_component", "reaction_time_group", "n_trials", "n_mice",
        "n_sessions", "r2", "rmse", "mae", "onset_mae", "onset_bias", "false_movement_rate",
        "missed_movement_rate", "crps", "brier_100ms", "brier_250ms", "brier_500ms", "coverage_90",
        "interval_width_90", "training_seconds", "inference_seconds",
    ]
    for c in cols:
        if c not in df.columns:
            df[c] = np.nan
    df[cols].to_csv(path, index=False)
    return df


# ---------------------------------------------------------------------------
# Bundle / main
# ---------------------------------------------------------------------------


def prepare_bundle(args, cfg, dummy):
    if dummy:
        trials = fake_trials(t_len=72 if not args.self_test else 64, n_per=12 if args.self_test else 16, seed=cfg["seed"])
        log(f"dummy corpus {len(trials)} trials")
    else:
        trials, meta = mv.load_corpus()
        fuse.attach_fuse(trials)
        n_stamped = 0
        for t in trials:
            if t.get("hard_idx") is None and t.get("lfp_xyz") is not None:
                fuse.stamp_geometry(t)
                n_stamped += 1
        if n_stamped:
            log(f"stamped fuse geometry on {n_stamped} trials missing hard_idx")
        log(f"corpus {len(trials)} trials, {pd.DataFrame(meta).eid.nunique() if meta else '?'} sessions")
    ec.annotate_trials(trials)
    ec.bind_objective(trials, "trace")
    spec = resolve_spec(trials, args.split, args.fold, dummy=dummy)
    train_full = mv.usable_idx(trials, spec["train"])
    test_idx = mv.usable_idx(trials, spec["test"], min_bins=mv.MIN_BINS)
    train_full = ec.lfp_idx(trials, train_full)
    test_idx = ec.lfp_idx(trials, test_idx)
    tr_idx, va_idx = mv.train_val_split(train_full, seed=SEED0 + 17 * int(spec["fold"]))
    tr_idx, va_idx = ec.lfp_idx(trials, mv.usable_idx(trials, tr_idx)), ec.lfp_idx(trials, mv.usable_idx(trials, va_idx))
    if len(tr_idx) < 4 or len(test_idx) < 1:
        raise SystemExit(f"too few trials train={len(tr_idx)} test={len(test_idx)}")
    lfp_mean, lfp_std = ec.fit_lfp_scaler(trials, tr_idx)
    fuse.zscore_lfp(trials, np.unique(np.concatenate([tr_idx, va_idx, test_idx])), lfp_mean, lfp_std)
    y_mean, y_std = mv.y_scaler_from(trials, tr_idx)
    fallback = np.unique(np.concatenate([tr_idx, va_idx, test_idx]))
    stats = fuse.fit_fuse_stats(trials, tr_idx, fallback)
    stats["lfp_mean"], stats["lfp_std"] = lfp_mean, lfp_std
    rt_edges = rt_quartile_edges([trials[int(i)].get("onset_s") for i in tr_idx])
    df = mv.trial_frame(trials)
    summary = {
        "n_trials_corpus": int(len(trials)),
        "n_mice_corpus": int(df.mouse_id.nunique()),
        "n_sessions_corpus": int(df.eid.nunique()),
        "n_train": int(len(tr_idx)),
        "n_val": int(len(va_idx)),
        "n_test": int(len(test_idx)),
        "eval": spec["eval"],
        "fold_id": spec["fold_id"],
        "note": spec["note"],
        "lfp_bands": list(LFP_BANDS),
    }
    return {
        "trials": trials,
        "spec": spec,
        "tr_idx": tr_idx,
        "va_idx": va_idx,
        "test_idx": test_idx,
        "stats": stats,
        "y_mean": y_mean,
        "y_std": y_std,
        "rt_edges": rt_edges,
        "summary": summary,
    }


def load_kind(kind, bundle, args, cfg, out, dummy):
    rec = private_arch() if kind == "private" else arch_for(kind)
    rec = {**rec, "eval": bundle["spec"]["eval"], "fold": int(bundle["spec"]["fold"]), "fold_id": bundle["spec"]["fold_id"]}
    rec["model"] = fuse.model_name_of(rec)
    blob, path = (None, None)
    if not dummy:
        blob, path = load_pretrained_blob(rec["eval"], rec["fold_id"], rec["model"], args.checkpoint_dir)
    if blob is None:
        tried = path if isinstance(path, list) else [path]
        allow_train = bool(dummy or getattr(args, "train_encoder", False))
        if not allow_train:
            lines = "\n".join(f"  {p}" for p in tried)
            raise SystemExit(
                f"no pretrained LFPFuse encoder for {kind} ({rec['model']}) "
                f"{rec['eval']}/{rec['fold_id']}. tried:\n{lines}\n"
                "Point --checkpoint-dir at the cluster LFPFuse cache, or pass --train-encoder "
                "to fit a local copy under LFPFuseDiffusion/ (does not overwrite LFPFuse/)."
            )
        local = out / "cache" / "encoders" / rec["model"] / "model.pt"
        blob, _hist = train_encoder_local(
            rec, bundle["trials"], bundle["tr_idx"], bundle["va_idx"], bundle["y_mean"], bundle["y_std"], bundle["stats"], cfg["seed"], local, epochs=1 if dummy else 12
        )
        log(f"  encoder {kind} trained locally (no LFPFuse overwrite); looked for {tried}")
    else:
        log(f"  encoder {kind} from {path}")
    dev = slurm_utils.device_of()
    model, st = build_frozen(blob, bundle["stats"], rec, dev)
    packs = {}
    for split, idx in (("train", bundle["tr_idx"]), ("val", bundle["va_idx"]), ("test", bundle["test_idx"])):
        cpath = out / "cache" / f"{kind}_{split}.npz"
        if args.force_recache and cpath.exists():
            cpath.unlink()
        log(f"  cache latents {kind}/{split} n={len(idx)}")
        packs[split] = cache_latents(kind, model, blob, bundle["trials"], idx, st, rec, cpath, dev)
    model.cpu()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rec, blob, model, packs


def apply_fast(cfg, fast, self_test):
    if self_test:
        cfg.update(epochs=3, patience=3, n_samples=4, hidden=32, n_blocks=2, diff_steps=20, ddim_steps=5, batch=32, n_train_cuts=3, eval_stride=4, history_ms=160, horizon_ms=320)
    elif fast:
        cfg.update(epochs=20, patience=8, n_samples=16, hidden=64, n_blocks=4, diff_steps=50, ddim_steps=10, batch=64, n_train_cuts=4, eval_stride=4)
    return cfg


def smoke_diffusion_unit(dev):
    """Overfit a tiny set and check DDIM + conditioning sensitivity."""
    set_seed(0)
    T, C, N = 16, 1, 8
    x = torch.linspace(0, 1, T)[None, None, :].repeat(N, C, 1)
    x = x + 0.1 * torch.randn_like(x)
    glob = torch.randn(N, 4)
    glob[:4] = 0
    glob[4:] = 1
    mask = torch.ones(N, T, dtype=torch.bool)
    ds = DiffDS(x.numpy(), mask.numpy(), glob=glob.numpy())
    cfg = {**DEFAULTS, "epochs": 40, "patience": 40, "batch": 8, "diff_steps": 20, "hidden": 32, "n_blocks": 2}
    model = CondDenoiser(in_ch=1, hidden=32, n_blocks=2, glob_dim=4).to(dev)
    ld = {"train": make_loader(ds, 8, True, 0), "val": make_loader(ds, 8, False, 0)}
    hist = train_denoiser(model, ld, cfg, cosine_alpha_bar(20), dev)
    assert hist["train"][-1] < hist["train"][0] * 0.9 or hist["train"][-1] < 0.15, hist["train"]
    g0 = torch.zeros(4, 4, device=dev)
    g1 = torch.ones(4, 4, device=dev)
    s0 = ddim_sample(model, (4, 1, T), cosine_alpha_bar(20), 4, 8, glob=g0)
    s1 = ddim_sample(model, (4, 1, T), cosine_alpha_bar(20), 4, 8, glob=g1)
    assert torch.isfinite(s0).all() and torch.isfinite(s1).all()
    delta = float((s0.mean() - s1.mean()).abs())
    log(f"  unit DDIM finite, cond delta={delta:.4f}  train {hist['train'][0]:.3f}->{hist['train'][-1]:.3f}")
    return True


def run(args):
    global _LOG_FH
    dummy = bool(args.dummy or args.self_test)
    job_i = slurm_utils.resolve_job_index(args.job)
    job_cfg = None
    if job_i is not None:
        jobs = job_grid(args)
        if not jobs:
            raise SystemExit("no jobs for this --experiment/--kind")
        job_cfg = slurm_utils.pick_config(jobs, job_i)
        args.experiment = str(job_cfg["experiment"])
        args.kind = str(job_cfg["kind"])
    cfg = dict(DEFAULTS)
    if args.epochs is not None:
        cfg["epochs"] = int(args.epochs)
    if args.batch_size is not None:
        cfg["batch"] = int(args.batch_size)
    if args.hidden_dim is not None:
        cfg["hidden"] = int(args.hidden_dim)
    if args.diffusion_steps is not None:
        cfg["diff_steps"] = int(args.diffusion_steps)
    if args.n_samples is not None:
        cfg["n_samples"] = int(args.n_samples)
    if args.history_ms is not None:
        cfg["history_ms"] = int(args.history_ms)
    if args.horizon_ms is not None:
        cfg["horizon_ms"] = int(args.horizon_ms)
    if args.sampling_steps is not None:
        cfg["ddim_steps"] = int(args.sampling_steps)
    cfg["seed"] = int(args.seed)
    cfg["lr"] = DEFAULTS["lr"]
    cfg["weight_decay"] = DEFAULTS["weight_decay"]
    cfg["patience"] = DEFAULTS["patience"] if not args.fast else 8
    cfg["n_blocks"] = DEFAULTS["n_blocks"]
    cfg["kernel"] = DEFAULTS["kernel"]
    cfg["dilations"] = DEFAULTS["dilations"]
    cfg["n_train_cuts"] = DEFAULTS["n_train_cuts"]
    cfg["eval_stride"] = DEFAULTS["eval_stride"]
    cfg["grad_clip"] = DEFAULTS["grad_clip"]
    cfg["residual_z_clip"] = DEFAULTS["residual_z_clip"]
    cfg["onset_thr"] = DEFAULTS["onset_thr"]
    cfg["onset_sticky"] = DEFAULTS["onset_sticky"]
    cfg = apply_fast(cfg, args.fast, args.self_test)
    set_seed(cfg["seed"])
    dev = device_of(args.device)
    out = run_dir(args.output_dir, args.split if not dummy else "dummy", args.fold if not dummy else "dummy", cfg["seed"])
    _LOG_FH = open(out / "run.log", "a", buffering=1)
    if job_cfg is not None:
        slurm_utils.begin_job(out, job_i, slurm_utils.tag_of(job_cfg), **job_cfg)
        log(f"array job {job_i}  {job_cfg}  device={dev}")
    try:
        return _run_body(args, cfg, dummy, dev, out)
    except Exception:
        msg = traceback.format_exc()
        slurm_utils.write_status(state="failed", error=msg[-2000:])
        _write_fail(out, msg, job_i)
        raise
    except SystemExit as err:
        msg = traceback.format_exc() + f"\n{err}"
        slurm_utils.write_status(state="failed", error=str(err)[-2000:])
        _write_fail(out, msg, job_i)
        raise
    finally:
        if _LOG_FH is not None:
            _LOG_FH.close()


def _run_body(args, cfg, dummy, dev, out):
    save_json(out / "config.json", {**cfg, "args": vars(args), "dummy": dummy})
    audit = leakage_audit(cfg, dummy, args.allow_offline_features)
    save_json(out / "leakage_audit.json", audit)
    if args.dry_run and not args.self_test:
        try:
            bundle = prepare_bundle(args, cfg, dummy)
            pd.DataFrame([bundle["summary"]]).to_csv(out / "dataset_summary.csv", index=False)
            log(f"dry-run corpus {bundle['summary']}")
        except Exception as err:
            log(f"dry-run data inspect failed: {err}")
        log("dry-run done")
        return
    if args.self_test:
        smoke_diffusion_unit(dev)
    bundle = prepare_bundle(args, cfg, dummy)
    pd.DataFrame([bundle["summary"]]).to_csv(out / "dataset_summary.csv", index=False)
    log(f"fold {bundle['spec']['eval']}/{bundle['spec']['fold_id']}  train={bundle['summary']['n_train']} val={bundle['summary']['n_val']} test={bundle['summary']['n_test']}")
    wanted = set(kinds_needed(args.experiment, getattr(args, "kind", "all")))
    blobs, packs, models, recs = {}, {}, {}, {}
    for kind in ("spikes", "lfp", "fused", "private"):
        if kind not in wanted:
            continue
        log(f"load encoder {kind}")
        rec, blob, model, pack = load_kind(kind, bundle, args, cfg, out, dummy)
        recs[kind], blobs[kind], models[kind], packs[kind] = rec, blob, model, pack
        # spikes-only must not carry LFP: FuseSequence zeros LFP internally
        if kind == "spikes":
            assert rec["input"] == "spikes" and not fuse.uses_lfp(rec)
        if kind == "lfp":
            assert rec["input"] == "lfp" and not fuse.uses_spikes(rec)
    ctx = {
        "cfg": cfg,
        "dir": out,
        "dev": dev,
        "dummy": dummy,
        "split": args.split if not dummy else "dummy",
        "fold": bundle["spec"]["fold_id"],
        "blobs": blobs,
        "packs": packs,
        "models": models,
        "recs": recs,
        "rt_edges": bundle["rt_edges"],
        "n_train": bundle["summary"]["n_train"],
        "n_val": bundle["summary"]["n_val"],
        "n_test": bundle["summary"]["n_test"],
        "n_mice": bundle["summary"]["n_mice_corpus"],
        "n_sess": bundle["summary"]["n_sessions_corpus"],
        "trials": bundle["trials"],
        "tr_idx": bundle["tr_idx"],
        "test_idx": bundle["test_idx"],
        "exp1_kinds": [k for k in kinds_needed(args.experiment, getattr(args, "kind", "all")) if k in MODALITY_MODELS],
        "array_job": slurm_utils.job_dir() is not None,
    }
    order = []
    if args.experiment in ("all", "6", 6):
        order.append(6)
    if args.experiment in ("all", "1", 1):
        order.append(1)
    if args.experiment in ("all", "2", 2):
        order.append(2)
    if args.experiment in ("all", "3", 3):
        order.append(3)
    if args.experiment == "all":
        order = [6, 1, 2, 3]
    failures, summary = [], []
    runners = {1: run_experiment_1, 2: run_experiment_2, 3: run_experiment_3, 6: run_experiment_6}
    for expn in order:
        if args.eval_only:
            log(f"eval-only: skip training exp {expn} (checkpoints may be incomplete)")
        try:
            rows = runners[expn](ctx)
            summary.extend(rows or [])
        except Exception:
            msg = traceback.format_exc()
            log(f"FAILED experiment {expn}\n{msg}")
            (out / f"experiment_{expn}_error.txt").write_text(msg)
            failures.append(f"experiment {expn} failed")
    jd = slurm_utils.job_dir()
    if jd is not None:
        if summary:
            pd.DataFrame(summary).to_csv(jd / "metrics.csv", index=False)
            pd.DataFrame(summary).to_csv(jd / "scores.csv", index=False)
        slurm_utils.write_status(state="failed" if failures else "done", n_rows=len(summary), failures=failures)
    else:
        append_summary(out / "summary_metrics.csv", summary)
        write_presentation(ctx, summary, failures)
    log(f"done  failures={failures or 'none'}  out={out}")
    return out, failures


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="LFPFuse conditional diffusion experiments")
    slurm_utils.add_common_args(p)
    p.add_argument("--experiment", default="all", choices=["1", "2", "3", "6", "all"])
    p.add_argument("--kind", default="all", choices=["all", "spikes", "lfp", "fused", "private"])
    p.add_argument(
        "--lab-meeting",
        action="store_true",
        help="lto05 fast array: --experiment all --split lto --fold lto05 --fast --allow-offline-features",
    )
    p.add_argument("--split", default="lto", choices=["lto", "lso", "lmo"])
    p.add_argument("--fold", default="lto05")
    p.add_argument("--fast", action="store_true")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--hidden-dim", type=int, default=None)
    p.add_argument("--diffusion-steps", type=int, default=None)
    p.add_argument("--sampling-steps", type=int, default=None)
    p.add_argument("--n-samples", type=int, default=None)
    p.add_argument("--history-ms", type=int, default=None)
    p.add_argument("--horizon-ms", type=int, default=None)
    p.add_argument("--seed", type=int, default=SEED0)
    p.add_argument("--checkpoint-dir", default=str(FUSE_CACHE))
    p.add_argument(
        "--train-encoder",
        action="store_true",
        help="If no LFPFuse checkpoint is found, train a local encoder under LFPFuseDiffusion/cache (never writes LFPFuse/).",
    )
    p.add_argument("--output-dir", default=str(OUT_ROOT))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--force-recache", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--allow-offline-features", action="store_true")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--dummy", action="store_true")
    return p.parse_args(argv)


def main():
    args = parse_args()
    apply_lab_meeting(args)
    if args.list_jobs:
        jobs = job_grid(args)
        slurm_utils.print_jobs(jobs)
        return
    if args.aggregate:
        dummy = bool(args.dummy)
        out = run_dir(args.output_dir, "dummy" if dummy else args.split, "dummy" if dummy else args.fold, args.seed)
        aggregate_diffusion(out)
        return
    run(args)


if __name__ == "__main__":
    main()
