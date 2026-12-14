"""Diffusion experiments on ModelDataRightContra (Vetter DDPM + LDNS).

Does not modify lfpfuse.py, ExperimentsClean.py, Modelv1.py, or any existing
result tree. Artifacts go to NeuralDiff/.

Experiments
  A  generate LFP from spikes and spikes from LFP
  B  RT-conditional neural samples to help the long-onset decoder tail
  C  generate one electrode from its probe / CCF neighbors
  D  impute unrecorded motor areas across sessions via CCF overlap

Local:
  python neurodiff.py --self-test
  python neurodiff.py --pilot --list-jobs
  python neurodiff.py --pilot --job 0 --device auto

Cluster (21 GPU jobs, LTO lto05, one method each, up to 12 at a time):
  bash slurm/submit_neurodiff.sh --pilot
  python neurodiff.py --pilot --aggregate
"""

from __future__ import annotations

import argparse
import json
import math
import os
import traceback
from datetime import datetime, timezone
from pathlib import Path
import sys

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import r2_score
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

OUT_ROOT = ROOT / "NeuralDiff"
TARGET = "paw_speed"
N_BANDS = int(ec.N_LFP_BANDS)
LFP_BANDS = tuple(ec.LFP_BANDS)
SEED0 = int(mv.SEED)
BINSIZE = float(mv.BINSIZE)
DELAYED_S = float(ec.ONSET_DELAYED_S)
K_EE = 6
MAX_E = 48
MAX_T = int(mv.MAX_BINS)
MAX_AREAS = 24

SELFTEST_METHODS = {
    ("A", "ridge_l2s"),
    ("A", "ddpm_l2s"),
    ("A", "ldns_s2l"),
    ("B", "original"),
    ("B", "rt_cond"),
    ("C", "mean_knn"),
    ("C", "ddpm_knn"),
    ("D", "area_mean"),
    ("D", "query_xyz"),
}

DEFAULTS = {
    "hidden": 64,
    "n_blocks": 4,
    "kernel": 5,
    "dilations": (1, 2, 4, 8),
    "d_latent": 16,
    "d_state": 32,
    "diff_steps": 50,
    "ddim_steps": 10,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "batch": 16,
    "grad_clip": 1.0,
    "patience": 6,
    "epochs": 15,
    "n_samples": 4,
    "ae_epochs": 12,
    "cfg_drop": 0.1,
    "z_clip": 5.0,
    "k_ee": K_EE,
    "max_e": MAX_E,
    "max_t": MAX_T,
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


def n_params(model):
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def freeze(model):
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


def run_dir(output_dir, split, fold, seed):
    out = Path(output_dir) / "paw_speed" / str(split) / str(fold) / f"seed_{int(seed)}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "jobs").mkdir(exist_ok=True)
    return out


# ---------------------------------------------------------------------------
# Diffusion math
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


def ddim_times(n_train, n_ddim):
    t = np.linspace(0, int(n_train) - 1, int(n_ddim)).round().astype(int)
    return np.unique(t)[::-1].copy()


def align_time(a, t_len, dim=-1):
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


# ---------------------------------------------------------------------------
# Architectures
# ---------------------------------------------------------------------------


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


class DilatedDenoiser(nn.Module):
    """FiLM residual CNN over (B, C, T). Time-varying cond is concatenated."""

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


class StructuredConv1d(nn.Module):
    """Vetter-style multi-scale long conv via FFT. Per-channel, length-agnostic."""

    def __init__(self, channels, kernel_size=8, n_scales=4):
        super().__init__()
        self.kernel_size = int(kernel_size)
        self.n_scales = int(n_scales)
        self.weight = nn.Parameter(0.02 * torch.randn(int(channels), int(kernel_size)))

    def kernel(self, t_len):
        parts = []
        w = self.weight.unsqueeze(1)
        for s in range(self.n_scales):
            length = self.kernel_size * (2 ** s)
            parts.append(F.interpolate(w, size=length, mode="linear", align_corners=True).squeeze(1))
        ker = torch.cat(parts, dim=-1)
        if ker.size(-1) >= t_len:
            return ker[..., :t_len]
        return F.pad(ker, (0, t_len - ker.size(-1)))

    def forward(self, x):
        t_len = int(x.size(-1))
        k = self.kernel(t_len)
        nfft = int(2 ** math.ceil(math.log2(2 * t_len)))
        y = torch.fft.irfft(torch.fft.rfft(x, n=nfft) * torch.fft.rfft(k, n=nfft), n=nfft)
        return y[..., :t_len]


class StructuredDenoiser(nn.Module):
    """Structured-conv denoiser (Vetter DDPM) with FiLM timestep / global cond."""

    def __init__(self, in_ch=1, hidden=64, n_blocks=4, glob_dim=0, seq_ch=0, n_scales=4):
        super().__init__()
        self.in_ch = int(in_ch)
        self.seq_ch = int(seq_ch)
        self.hidden = int(hidden)
        self.in_conv = nn.Conv1d(self.in_ch + self.seq_ch, hidden, 1)
        self.t_mlp = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.g_mlp = None
        if int(glob_dim) > 0:
            self.g_mlp = nn.Sequential(nn.Linear(int(glob_dim), hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.convs = nn.ModuleList([StructuredConv1d(hidden, kernel_size=8, n_scales=n_scales) for _ in range(int(n_blocks))])
        self.mix = nn.ModuleList(
            [
                nn.Sequential(nn.Conv1d(hidden, hidden, 1), nn.GELU(), nn.Conv1d(hidden, hidden, 1))
                for _ in range(int(n_blocks))
            ]
        )
        self.norms = nn.ModuleList([_groupnorm(hidden) for _ in range(int(n_blocks))])
        self.to_gb = nn.ModuleList([nn.Linear(hidden, 2 * hidden) for _ in range(int(n_blocks))])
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
        for conv, mix, nrm, gb in zip(self.convs, self.mix, self.norms, self.to_gb):
            gam, bet = gb(cond).unsqueeze(-1).chunk(2, dim=1)
            r = conv(F.silu(nrm(h)))
            r = r * (1.0 + gam) + bet
            h = h + mix(r)
        return self.out_c(F.silu(self.out_n(h)))


class S4D(nn.Module):
    """Diagonal SSM (S4D-Lin). Causal FFT convolution, one kernel per channel."""

    def __init__(self, d_model, d_state=32):
        super().__init__()
        self.h = int(d_model)
        self.n = int(d_state)
        log_dt = torch.rand(self.h) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
        self.log_dt = nn.Parameter(log_dt)
        self.register_buffer("A_re", torch.full((self.n,), -0.5))
        self.register_buffer("A_im", math.pi * torch.arange(self.n).float())
        self.C = nn.Parameter(0.02 * torch.randn(self.h, self.n, 2))
        self.D = nn.Parameter(torch.ones(self.h))

    def kernel(self, length):
        dt = self.log_dt.exp().unsqueeze(-1)
        a = torch.complex(self.A_re, self.A_im)
        log_da = dt * a
        c = torch.view_as_complex(self.C)
        t = torch.arange(int(length), device=dt.device, dtype=log_da.real.dtype)
        kt = torch.exp(log_da.unsqueeze(-1) * t.view(1, 1, -1))
        return (c.unsqueeze(-1) * kt).sum(1).real

    def forward(self, x):
        # x: B, T, H
        u = x.transpose(1, 2)
        length = int(u.size(-1))
        k = self.kernel(length)
        nfft = int(2 ** math.ceil(math.log2(max(2 * length, 2))))
        y = torch.fft.irfft(torch.fft.rfft(u, n=nfft) * torch.fft.rfft(k, n=nfft), n=nfft)[..., :length]
        y = y + self.D.view(1, -1, 1) * u
        return y.transpose(1, 2)


class S4DBlock(nn.Module):
    def __init__(self, d_model, d_state=32):
        super().__init__()
        self.n1 = nn.LayerNorm(d_model)
        self.s4 = S4D(d_model, d_state)
        self.n2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, 2 * d_model), nn.GELU(), nn.Linear(2 * d_model, d_model))

    def forward(self, x):
        x = x + self.s4(self.n1(x))
        return x + self.ff(self.n2(x))


class S4Denoiser(nn.Module):
    """LDNS-style S4D denoiser on (B, C, T)."""

    def __init__(self, in_ch=1, hidden=64, n_blocks=4, glob_dim=0, seq_ch=0, d_state=32):
        super().__init__()
        self.in_ch = int(in_ch)
        self.seq_ch = int(seq_ch)
        self.hidden = int(hidden)
        self.in_lin = nn.Linear(self.in_ch + self.seq_ch, hidden)
        self.t_mlp = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.g_mlp = None
        if int(glob_dim) > 0:
            self.g_mlp = nn.Sequential(nn.Linear(int(glob_dim), hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.blocks = nn.ModuleList([S4DBlock(hidden, d_state) for _ in range(int(n_blocks))])
        self.out = nn.Linear(hidden, self.in_ch)
        self.to_gb = nn.Linear(hidden, 2 * hidden)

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
        h = self.in_lin(x.transpose(1, 2))
        cond = self.t_mlp(timestep_embedding(t, self.hidden))
        if self.g_mlp is not None and glob is not None:
            cond = cond + self.g_mlp(glob)
        gam, bet = self.to_gb(cond).unsqueeze(1).chunk(2, dim=-1)
        h = h * (1.0 + gam) + bet
        for blk in self.blocks:
            h = blk(h)
        return self.out(h).transpose(1, 2)


class SpikeAE(nn.Module):
    """LDNS autoencoder: per-electrode tokens + S4D time mix + pointwise Poisson decoder."""

    def __init__(self, d_latent=16, d_state=32, n_blocks=2, in_feat=4):
        super().__init__()
        self.d_latent = int(d_latent)
        self.in_mlp = nn.Sequential(nn.Linear(int(in_feat), d_latent), nn.GELU(), nn.Linear(d_latent, d_latent))
        self.blocks = nn.ModuleList([S4DBlock(d_latent, d_state) for _ in range(int(n_blocks))])
        self.dec = nn.Sequential(nn.Linear(d_latent + 3, d_latent), nn.GELU(), nn.Linear(d_latent, 1))

    def encode(self, spk, xyz, mask_e):
        # spk: B, T, E   xyz: B, E, 3   mask_e: B, E
        b, t_len, n_e = spk.shape
        feat = torch.cat([spk.unsqueeze(-1), xyz.unsqueeze(1).expand(-1, t_len, -1, -1)], dim=-1)
        h = self.in_mlp(feat)
        w = mask_e[:, None, :, None].to(h.dtype)
        pooled = (h * w).sum(2) / w.sum(2).clamp(min=1.0)
        z = pooled
        for blk in self.blocks:
            z = blk(z)
        return z

    def decode_rates(self, z, xyz, mask_e):
        b, t_len, _ = z.shape
        n_e = xyz.size(1)
        q = torch.cat([z.unsqueeze(2).expand(-1, -1, n_e, -1), xyz.unsqueeze(1).expand(-1, t_len, -1, -1)], dim=-1)
        lam = F.softplus(self.dec(q).squeeze(-1)) + 1e-4
        return lam * mask_e[:, None, :].to(lam.dtype)

    def forward(self, spk, xyz, mask_e):
        z = self.encode(spk, xyz, mask_e)
        return z, self.decode_rates(z, xyz, mask_e)


class GRUMap(nn.Module):
    def __init__(self, in_ch, out_ch, hidden=64):
        super().__init__()
        self.rnn = nn.GRU(int(in_ch), int(hidden), batch_first=True)
        self.out = nn.Linear(int(hidden), int(out_ch))

    def forward(self, x, mask=None):
        # x: B, C, T
        y, _ = self.rnn(x.transpose(1, 2))
        return self.out(y).transpose(1, 2)


class GRUReadout(nn.Module):
    def __init__(self, in_ch, hidden=64):
        super().__init__()
        self.rnn = nn.GRU(int(in_ch), int(hidden), batch_first=True)
        self.out = nn.Linear(int(hidden), 1)

    def forward(self, x, mask=None):
        y, _ = self.rnn(x.transpose(1, 2))
        return self.out(y).squeeze(-1)


def make_denoiser(kind, in_ch, cfg, seq_ch=0, glob_dim=0):
    hidden = int(cfg["hidden"])
    n_blocks = int(cfg["n_blocks"])
    if kind == "structured":
        return StructuredDenoiser(in_ch=in_ch, hidden=hidden, n_blocks=n_blocks, glob_dim=glob_dim, seq_ch=seq_ch)
    if kind == "s4":
        return S4Denoiser(
            in_ch=in_ch, hidden=hidden, n_blocks=n_blocks, glob_dim=glob_dim, seq_ch=seq_ch, d_state=int(cfg["d_state"])
        )
    return DilatedDenoiser(
        in_ch=in_ch,
        hidden=hidden,
        n_blocks=n_blocks,
        kernel=int(cfg["kernel"]),
        dilations=cfg["dilations"],
        glob_dim=glob_dim,
        seq_ch=seq_ch,
    )


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def counts_from_log1p(x):
    return np.clip(np.expm1(np.asarray(x, dtype=np.float32)), 0.0, None)


def pad_e(arr, max_e, fill=0.0):
    arr = np.asarray(arr)
    e = int(arr.shape[1]) if arr.ndim >= 2 else 0
    if e >= max_e:
        return arr[:, :max_e, ...] if arr.ndim >= 2 else arr
    pad = [(0, 0)] * arr.ndim
    pad[1] = (0, int(max_e) - e)
    return np.pad(arr, pad, constant_values=fill)


def pack_trial(t, max_e, max_t, k_ee, y_mean, y_std):
    if not ec.trial_has_lfp(t):
        return None
    lfp = np.asarray(t["lfp_z"] if t.get("lfp_z") is not None else t["lfp"], dtype=np.float32)
    unit = np.asarray(t.get("unit_spikes", t["spikes"]), dtype=np.float32)
    if unit.ndim == 3:
        unit = unit[..., 0]
    n = min(int(lfp.shape[0]), int(unit.shape[0]), int(max_t))
    if n < mv.MIN_BINS:
        return None
    lfp = lfp[:n]
    unit = unit[:n]
    e = int(lfp.shape[1])
    to_ch = np.asarray(t.get("unit_to_ch", np.zeros(unit.shape[1], np.int32)), dtype=int)
    spk_e = np.zeros((n, e), np.float32)
    cnt = np.zeros(e, np.float32)
    n_u = min(unit.shape[1], to_ch.size)
    for ui in range(n_u):
        ch = int(to_ch[ui])
        if 0 <= ch < e:
            spk_e[:, ch] += unit[:, ui]
            cnt[ch] += 1.0
    spk_e /= np.maximum(cnt, 1.0).reshape(1, -1)
    counts_e = counts_from_log1p(spk_e)
    y = np.asarray(t["behaviors"][TARGET], dtype=np.float32).reshape(-1)[:n]
    y_z = (y - float(y_mean)) / max(float(y_std), 1e-6)
    xyz = np.asarray(t["lfp_xyz"], dtype=np.float32)
    xyz = np.nan_to_num(xyz, nan=0.0)
    areas = np.asarray(t.get("lfp_areas", np.array(["unk"] * e))).astype(str).reshape(-1)
    if areas.size < e:
        areas = np.concatenate([areas, np.full(e - areas.size, "unk")])
    else:
        areas = areas[:e]
    knn = np.asarray(t.get("elec_knn", np.zeros((e, 1), np.int64)))
    knn_ok = np.asarray(t.get("elec_knn_valid", np.ones(knn.shape, bool)))
    k = min(int(k_ee), int(knn.shape[1]) if knn.ndim == 2 else 1)
    knn = knn[:, :k]
    knn_ok = knn_ok[:, :k]
    onset = t.get("onset_s")
    onset = float(onset) if onset is not None and np.isfinite(onset) else float("nan")
    mask_t = np.zeros(max_t, dtype=bool)
    mask_t[:n] = np.isfinite(y) & np.isfinite(lfp.reshape(n, -1)).all(1)
    mask_e = np.zeros(max_e, dtype=bool)
    keep_e = min(e, max_e)
    mask_e[:keep_e] = True
    lfp_p = pad_e(lfp, max_e)[:max_t] if n >= max_t else pad_e(np.pad(lfp, ((0, max_t - n), (0, 0), (0, 0))), max_e)
    if n < max_t:
        spk_p = pad_e(np.pad(spk_e, ((0, max_t - n), (0, 0))), max_e)
        cnt_p = pad_e(np.pad(counts_e, ((0, max_t - n), (0, 0))), max_e)
        y_p = np.pad(y, (0, max_t - n))
        yz_p = np.pad(y_z, (0, max_t - n))
    else:
        lfp_p = pad_e(lfp[:max_t], max_e)
        spk_p = pad_e(spk_e[:max_t], max_e)
        cnt_p = pad_e(counts_e[:max_t], max_e)
        y_p = y[:max_t]
        yz_p = y_z[:max_t]
    xyz_p = np.zeros((max_e, 3), np.float32)
    xyz_p[:keep_e] = xyz[:keep_e]
    knn_p = np.zeros((max_e, k), np.int64)
    knn_ok_p = np.zeros((max_e, k), dtype=bool)
    knn_p[:keep_e] = np.clip(knn[:keep_e], 0, keep_e - 1)
    knn_ok_p[:keep_e] = knn_ok[:keep_e] & (knn[:keep_e] < keep_e)
    areas_p = np.array(["pad"] * max_e, dtype=object)
    areas_p[:keep_e] = areas[:keep_e]
    lfp_bt = np.transpose(lfp_p, (1, 2, 0))  # E, 6, T
    # Masked-out bins can still hold NaNs; zero them so RNN/CNN paths stay finite.
    lfp_bt = np.nan_to_num(lfp_bt, nan=0.0, posinf=0.0, neginf=0.0)
    spk_p = np.nan_to_num(spk_p, nan=0.0, posinf=0.0, neginf=0.0)
    cnt_p = np.nan_to_num(cnt_p, nan=0.0, posinf=0.0, neginf=0.0)
    yz_p = np.nan_to_num(yz_p, nan=0.0, posinf=0.0, neginf=0.0)
    return {
        "lfp": lfp_bt.astype(np.float32),
        "lfp_flat": lfp_bt.reshape(max_e * N_BANDS, max_t).astype(np.float32),
        "spk": spk_p.T.astype(np.float32),
        "counts": cnt_p.T.astype(np.float32),
        "xyz": xyz_p,
        "areas": areas_p,
        "knn": knn_p,
        "knn_ok": knn_ok_p,
        "y": y_p.astype(np.float32),
        "y_z": yz_p.astype(np.float32),
        "mask_t": mask_t,
        "mask_e": mask_e,
        "onset_s": onset,
        "delayed": float(onset >= DELAYED_S) if np.isfinite(onset) else 0.0,
        "eid": str(t.get("eid", "")),
        "mouse": str(t.get("mouse_id", "")),
        "trial_index": t.get("trial_index"),
        "n": n,
        "n_e": keep_e,
    }


def fake_trials(n_mice=2, n_sess=2, n_per=12, t_len=64, seed=0):
    trials = []
    rng = np.random.RandomState(int(seed))
    area_names = np.array(["MOp5", "MOp6a", "MOs5", "MOs6a"])
    for m in range(n_mice):
        for s in range(n_sess if m < n_mice - 1 else max(1, n_sess - 1)):
            eid = f"e{m}{s}aaaaaaaa"
            n_u, n_ch = 8, 4
            xyz = np.zeros((n_u, 3), np.float32)
            xyz[:, 0] = rng.uniform(-6e-4, 6e-4, n_u)
            xyz[:, 2] = np.linspace(0, 1.2e-3, n_u)
            areas_u = np.array(["MOp5"] * 4 + ["MOs6a"] * 4)
            ax_u = np.linspace(0, 600, n_u).astype(np.float32)
            e_xyz, e_ax = xyz[::2].copy(), ax_u[::2].copy()
            for k in range(n_per):
                spk = rng.randn(t_len, n_u).astype(np.float32) * 0.3
                paw = np.zeros(t_len, np.float32)
                on = 8 + (k % 20)
                paw[on:] = 180 + 90 * np.sin(np.linspace(0, 3.2, t_len - on))
                spk[max(0, on - 3) :] += 0.4
                lfp = rng.randn(t_len, n_ch, N_BANDS).astype(np.float32) * 0.35 + 1.0
                lfp[max(0, on - 5) :, :, 3] += 0.5
                wheel = np.zeros(t_len, np.float32)
                wheel[on:] = (1 if k % 2 == 0 else -1) * 0.4
                t = {
                    "eid": eid,
                    "mouse_id": f"M{m}",
                    "trial_index": k,
                    "spikes": spk,
                    "xyz": xyz,
                    "areas": areas_u,
                    "unit_spikes": spk,
                    "unit_xyz": xyz,
                    "unit_areas": areas_u,
                    "unit_axial": ax_u,
                    "unit_lateral": np.zeros(n_u, np.float32),
                    "unit_quality": np.ones(n_u, np.float32),
                    "unit_to_ch": np.array([0, 0, 1, 1, 2, 2, 3, 3], np.int32),
                    "lfp": lfp,
                    "lfp_xyz": e_xyz,
                    "lfp_areas": np.array(
                        [area_names[(i + (0 if s == 0 else 1)) % len(area_names)] for i in range(n_ch)]
                    ),
                    "lfp_axial": e_ax,
                    "lfp_lateral": np.zeros(n_ch, np.float32),
                    "lfp_probe": np.array(["p0"] * n_ch),
                    "behaviors": {"paw_speed": paw, "wheel_signed": wheel, "wheel_speed": np.abs(wheel)},
                }
                fuse.stamp_geometry(t)
                trials.append(t)
    return trials


def resolve_spec(trials, split, fold, dummy=False):
    split = str(split).upper()
    if dummy:
        df = mv.trial_frame(trials)
        test, train = [], []
        for eid in sorted(df.eid.unique()):
            order = mv._session_order(df, eid)
            n_te = max(1, int(round(0.25 * len(order))))
            test.extend(int(i) for i in order[-n_te:])
            train.extend(int(i) for i in order[:-n_te])
        return {"eval": "PILOT", "fold": 0, "fold_id": "dummy", "train": np.asarray(train, int), "test": np.asarray(test, int), "note": "dummy"}
    specs = ec.all_folds(trials, evals=(split,))
    want = str(fold)
    hit = None
    for s in specs:
        if str(s["fold_id"]) == want or str(s["fold_id"]).startswith(want) or want.startswith(str(s["fold_id"])):
            hit = s
            break
        if split == "LTO" and want.isdigit() and int(s["fold"]) == int(want):
            hit = s
            break
    if hit is None and split == "LTO":
        for s in specs:
            if int(s["fold"]) == int(ec.SINGLE_LTO_FOLD):
                hit = s
                break
    if hit is None:
        raise SystemExit(f"no fold {fold} in {split} ({len(specs)} specs)")
    return hit


def rt_quartile_edges(vals):
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], dtype=np.float64)
    if v.size < 4:
        return np.array([0.2, 0.4, 0.8], dtype=np.float64)
    return np.quantile(v, [0.25, 0.5, 0.75])


def assign_q(val, edges):
    if val is None or not np.isfinite(val):
        return "none"
    if val <= edges[0]:
        return "Q1"
    if val <= edges[1]:
        return "Q2"
    if val <= edges[2]:
        return "Q3"
    return "Q4"


def prepare_bundle(args, cfg, dummy):
    if dummy:
        trials = fake_trials(t_len=48 if args.self_test else 64, n_per=10 if args.self_test else 12, seed=cfg["seed"])
        log(f"dummy corpus {len(trials)} trials")
    else:
        trials, meta = mv.load_corpus()
        fuse.attach_fuse(trials)
        n_stamped = 0
        for t in trials:
            if t.get("elec_knn") is None and t.get("lfp_xyz") is not None:
                fuse.stamp_geometry(t)
                n_stamped += 1
        if n_stamped:
            log(f"stamped geometry on {n_stamped} trials")
        log(f"corpus {len(trials)} trials, {pd.DataFrame(meta).eid.nunique() if meta else '?'} sessions")
    ec.annotate_trials(trials)
    ec.bind_objective(trials, "trace")
    spec = resolve_spec(trials, args.split, args.fold, dummy=dummy)
    train_full = mv.usable_idx(trials, spec["train"])
    test_idx = mv.usable_idx(trials, spec["test"], min_bins=mv.MIN_BINS)
    train_full = ec.lfp_idx(trials, train_full)
    test_idx = ec.lfp_idx(trials, test_idx)
    tr_idx, va_idx = mv.train_val_split(train_full, seed=SEED0 + 17 * int(spec["fold"]))
    tr_idx = ec.lfp_idx(trials, mv.usable_idx(trials, tr_idx))
    va_idx = ec.lfp_idx(trials, mv.usable_idx(trials, va_idx))
    if len(tr_idx) < 4 or len(test_idx) < 1:
        raise SystemExit(f"too few trials train={len(tr_idx)} test={len(test_idx)}")
    lfp_mean, lfp_std = ec.fit_lfp_scaler(trials, tr_idx)
    fuse.zscore_lfp(trials, np.unique(np.concatenate([tr_idx, va_idx, test_idx])), lfp_mean, lfp_std)
    y_mean, y_std = mv.y_scaler_from(trials, tr_idx)
    y_mean = float(np.asarray(y_mean).reshape(-1)[0])
    y_std = float(np.asarray(y_std).reshape(-1)[0])
    packs = {}
    max_e, max_t, k_ee = int(cfg["max_e"]), int(cfg["max_t"]), int(cfg["k_ee"])
    for name, idx in (("train", tr_idx), ("val", va_idx), ("test", test_idx)):
        rows = []
        for i in idx:
            rec = pack_trial(trials[int(i)], max_e, max_t, k_ee, y_mean, y_std)
            if rec is not None:
                rows.append(rec)
        packs[name] = rows
        log(f"  packed {name} {len(rows)}")
    rt_edges = rt_quartile_edges([r["onset_s"] for r in packs["train"]])
    vocab = []
    seen = set()
    for r in packs["train"]:
        for a in r["areas"]:
            a = str(a)
            if a not in seen and a != "pad":
                seen.add(a)
                vocab.append(a)
    df = mv.trial_frame(trials)
    summary = {
        "n_trials_corpus": int(len(trials)),
        "n_mice_corpus": int(df.mouse_id.nunique()),
        "n_sessions_corpus": int(df.eid.nunique()),
        "n_train": int(len(packs["train"])),
        "n_val": int(len(packs["val"])),
        "n_test": int(len(packs["test"])),
        "eval": spec["eval"],
        "fold_id": spec["fold_id"],
        "note": spec.get("note", ""),
        "n_areas": len(vocab),
    }
    return {
        "trials": trials,
        "spec": spec,
        "packs": packs,
        "y_mean": y_mean,
        "y_std": y_std,
        "lfp_mean": lfp_mean,
        "lfp_std": lfp_std,
        "rt_edges": rt_edges,
        "area_vocab": vocab,
        "summary": summary,
        "tr_idx": tr_idx,
        "va_idx": va_idx,
        "test_idx": test_idx,
    }


class FlatDS(Dataset):
    def __init__(self, x, mask, seq=None, glob=None):
        self.x = torch.as_tensor(x, dtype=torch.float32)
        self.mask = torch.as_tensor(mask, dtype=torch.bool)
        self.seq = None if seq is None else torch.as_tensor(seq, dtype=torch.float32)
        self.glob = None if glob is None else torch.as_tensor(glob, dtype=torch.float32)

    def __len__(self):
        return int(self.x.size(0))

    def __getitem__(self, i):
        rec = {"x": self.x[i], "mask": self.mask[i]}
        if self.seq is not None:
            rec["seq"] = self.seq[i]
        if self.glob is not None:
            rec["glob"] = self.glob[i]
        return rec


def make_loader(ds, batch, shuffle, seed):
    g = torch.Generator()
    g.manual_seed(int(seed))
    return DataLoader(ds, batch_size=max(1, min(int(batch), len(ds))), shuffle=shuffle, generator=g, drop_last=False)


def stack_key(rows, key):
    return np.stack([r[key] for r in rows], 0)


def stack_mask(rows):
    return np.stack([r["mask_t"] for r in rows], 0)


# ---------------------------------------------------------------------------
# Train / sample
# ---------------------------------------------------------------------------


def masked_mse(pred, target, mask):
    if mask is None:
        return (pred - target).pow(2).mean()
    w = mask.to(pred.dtype)
    while w.dim() < pred.dim():
        if w.size(-1) == pred.size(-1):
            w = w.unsqueeze(1)
        else:
            w = w.unsqueeze(-1)
    if w.shape != pred.shape:
        w = w.expand_as(pred)
    return ((pred - target).pow(2) * w).sum() / w.sum().clamp(min=1.0)


def ou_noise(x, theta=0.15):
    """Vetter-style OU noise along time (last dim). White noise when theta>=1."""
    eps = torch.randn_like(x)
    theta = float(theta)
    if theta >= 1.0:
        return eps
    a = 1.0 - theta
    s = math.sqrt(max(2.0 * theta, 1e-8))
    out = torch.empty_like(x)
    out[..., 0] = eps[..., 0]
    for ti in range(1, x.size(-1)):
        out[..., ti] = a * out[..., ti - 1] + s * eps[..., ti]
    return out


def train_denoiser(model, loaders, cfg, alpha_bar, dev):
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    ab = torch.as_tensor(alpha_bar, device=dev)
    n_t = int(ab.numel())
    best, bad, hist = float("inf"), 0, {"train": [], "val": []}
    best_state = None
    drop = float(cfg.get("cfg_drop", 0.0))
    ou = bool(cfg.get("ou", False))
    for epoch in range(int(cfg["epochs"])):
        model.train()
        tr = []
        for batch in loaders["train"]:
            x = batch["x"].to(dev)
            m = batch["mask"].to(dev)
            seq = batch["seq"].to(dev) if "seq" in batch else None
            glob = batch["glob"].to(dev) if "glob" in batch else None
            if drop > 0 and glob is not None and torch.rand(()) < drop:
                glob = torch.zeros_like(glob)
            if drop > 0 and seq is not None and torch.rand(()) < drop:
                seq = torch.zeros_like(seq)
            t = torch.randint(0, n_t, (x.size(0),), device=dev)
            eps = ou_noise(x) if ou else torch.randn_like(x)
            a = ab[t].view(-1, 1, 1)
            xt = a.sqrt() * x + (1.0 - a).sqrt() * eps
            pred = model(xt, t, glob=glob, seq=seq)
            loss = masked_mse(pred, eps, m)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"]))
            opt.step()
            tr.append(float(loss.detach()))
        model.eval()
        va = []
        with torch.no_grad():
            for batch in loaders["val"]:
                x = batch["x"].to(dev)
                m = batch["mask"].to(dev)
                seq = batch["seq"].to(dev) if "seq" in batch else None
                glob = batch["glob"].to(dev) if "glob" in batch else None
                t = torch.randint(0, n_t, (x.size(0),), device=dev)
                eps = ou_noise(x) if ou else torch.randn_like(x)
                a = ab[t].view(-1, 1, 1)
                xt = a.sqrt() * x + (1.0 - a).sqrt() * eps
                pred = model(xt, t, glob=glob, seq=seq)
                va.append(float(masked_mse(pred, eps, m).detach()))
        tr_m, va_m = float(np.mean(tr) if tr else 0.0), float(np.mean(va) if va else 0.0)
        hist["train"].append(tr_m)
        hist["val"].append(va_m)
        log(f"    epoch {epoch:02d}  train {tr_m:.4f}  val {va_m:.4f}")
        if va_m < best - 1e-5:
            best, bad = va_m, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= int(cfg["patience"]):
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    hist["best_val"] = best
    return hist


@torch.no_grad()
def ddim_sample(
    model, shape, alpha_bar, n_samples, ddim_steps, glob=None, seq=None, z_clip=5.0, observed=None, obs_mask=None, ou=False
):
    """DDIM. If observed/obs_mask given, inpaint: freeze observed channels each step."""
    model.eval()
    b, c, t_len = shape
    dev = next(model.parameters()).device
    if glob is not None:
        glob = glob.repeat_interleave(n_samples, 0)
    if seq is not None:
        seq = seq.repeat_interleave(n_samples, 0)
        seq = align_time(seq, t_len)
    if observed is not None:
        observed = observed.repeat_interleave(n_samples, 0)
    if obs_mask is not None:
        obs_mask = obs_mask.repeat_interleave(n_samples, 0).to(dtype=torch.bool)
    x0 = torch.empty(b * n_samples, c, t_len, device=dev)
    x = ou_noise(x0) if ou else torch.randn_like(x0)
    ab = torch.as_tensor(alpha_bar, device=dev)
    times = ddim_times(len(ab), ddim_steps)
    z_clip = float(z_clip)
    for i, t in enumerate(times):
        t_prev = int(times[i + 1]) if i + 1 < len(times) else -1
        t_b = torch.full((x.size(0),), int(t), device=dev, dtype=torch.long)
        if observed is not None and obs_mask is not None:
            a_t = ab[int(t)].clamp(min=1e-8)
            noise = torch.randn_like(observed)
            x = torch.where(obs_mask, a_t.sqrt() * observed + (1.0 - a_t).sqrt() * noise, x)
        eps = model(x, t_b, glob=glob, seq=seq)
        abar_t = ab[int(t)].clamp(min=1e-8)
        x0 = (x - (1.0 - abar_t).sqrt() * eps) / abar_t.sqrt()
        x0 = x0.clamp(-z_clip, z_clip)
        x = x0 if t_prev < 0 else ab[t_prev].clamp(min=1e-8).sqrt() * x0 + (1.0 - ab[t_prev]).sqrt() * eps
        if observed is not None and obs_mask is not None and t_prev < 0:
            x = torch.where(obs_mask, observed, x)
    return x.clamp(-z_clip, z_clip).view(b, n_samples, c, t_len)


def train_gru_map(in_ch, out_ch, x, y, mask, cfg, dev):
    model = GRUMap(in_ch, out_ch, hidden=int(cfg["hidden"])).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]))
    ds = FlatDS(x, mask, seq=None)
    # store targets alongside — wrap
    yt = torch.as_tensor(y, dtype=torch.float32)
    mt = torch.as_tensor(mask, dtype=torch.bool)
    xt = torch.as_tensor(x, dtype=torch.float32)
    n = xt.size(0)
    batch = max(1, min(int(cfg["batch"]), n))
    for _ in range(min(int(cfg["epochs"]), 20)):
        model.train()
        perm = torch.randperm(n)
        for s in range(0, n, batch):
            idx = perm[s : s + batch]
            xb, yb, mb = xt[idx].to(dev), yt[idx].to(dev), mt[idx].to(dev)
            pred = model(xb)
            loss = masked_mse(pred, yb, mb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return freeze(model)


def train_linear_map(x, y, mask, l2=1e-2):
    # x: N, Cin, T  y: N, Cout, T
    w = mask.astype(np.float32)
    xt = np.transpose(x, (0, 2, 1)).reshape(-1, x.shape[1])
    yt = np.transpose(y, (0, 2, 1)).reshape(-1, y.shape[1])
    keep = w.reshape(-1) > 0
    if keep.sum() < 8:
        return np.zeros((x.shape[1], y.shape[1]), np.float32), np.zeros(y.shape[1], np.float32)
    xt, yt = xt[keep], yt[keep]
    xt = np.concatenate([xt, np.ones((xt.shape[0], 1), np.float32)], 1)
    a = xt.T @ xt + l2 * np.eye(xt.shape[1], dtype=np.float32)
    b = xt.T @ yt
    try:
        w_hat = np.linalg.solve(a, b)
    except np.linalg.LinAlgError:
        w_hat = np.linalg.lstsq(a, b, rcond=None)[0]
    return w_hat[:-1].astype(np.float32), w_hat[-1].astype(np.float32)


def apply_linear(x, w, b):
    return np.einsum("nct,co->not", x, w) + b.reshape(1, -1, 1)


def train_readout(x, y, mask, cfg, dev):
    model = GRUReadout(int(x.shape[1]), hidden=int(cfg["hidden"])).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]))
    xt = torch.as_tensor(np.nan_to_num(np.asarray(x), nan=0.0, posinf=0.0, neginf=0.0), dtype=torch.float32)
    yt = torch.as_tensor(np.nan_to_num(np.asarray(y), nan=0.0, posinf=0.0, neginf=0.0), dtype=torch.float32)
    mt = torch.as_tensor(mask, dtype=torch.bool)
    n = xt.size(0)
    batch = max(1, min(int(cfg["batch"]), n))
    for _ in range(min(int(cfg["epochs"]), 20)):
        model.train()
        perm = torch.randperm(n)
        for s in range(0, n, batch):
            idx = perm[s : s + batch]
            pred = model(xt[idx].to(dev))
            loss = masked_mse(pred, yt[idx].to(dev), mt[idx].to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return freeze(model)


@torch.no_grad()
def predict_readout(model, x, mask, y_mean, y_std, dev):
    model.eval()
    xt = torch.as_tensor(
        np.nan_to_num(np.asarray(x), nan=0.0, posinf=0.0, neginf=0.0),
        dtype=torch.float32,
        device=dev,
    )
    pred = model(xt).cpu().numpy()
    return pred * float(y_std) + float(y_mean)


def pearson(a, b):
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    m = np.isfinite(a) & np.isfinite(b)
    if int(m.sum()) < 8:
        return float("nan")
    a, b = a[m], b[m]
    a = a - a.mean()
    b = b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float(a.dot(b) / den) if den > 1e-12 else float("nan")


def onset_mae(y, pred, binsize=BINSIZE, thr=150.0):
    yt = mv.sticky_onset_s(y, thr)
    yp = mv.sticky_onset_s(pred, thr)
    if not np.isfinite(yt) or not np.isfinite(yp):
        return float("nan"), float("nan")
    return float(abs(yp - yt)), float(yp - yt)


def score_y(rows, yhat, rt_edges):
    recs = []
    for r, yh in zip(rows, yhat):
        m = r["mask_t"]
        y = r["y"]
        if int(m.sum()) < 8:
            continue
        yt, yp = np.asarray(y[m], dtype=np.float64), np.asarray(yh[m], dtype=np.float64)
        fin = np.isfinite(yt) & np.isfinite(yp)
        if int(fin.sum()) < 8:
            continue
        yt, yp = yt[fin], yp[fin]
        omae, obias = onset_mae(y, yh)
        recs.append(
            {
                "eid": r["eid"],
                "mouse": r["mouse"],
                "trial_index": r["trial_index"],
                "onset_s": r["onset_s"],
                "delayed": r["delayed"],
                "rt_q": assign_q(r["onset_s"], rt_edges),
                "r2": float(r2_score(yt, yp)) if yt.size > 2 else float("nan"),
                "rmse": float(np.sqrt(np.mean((yt - yp) ** 2))),
                "mae": float(np.mean(np.abs(yt - yp))),
                "onset_mae": omae,
                "onset_bias": obias,
            }
        )
    return pd.DataFrame(recs) if recs else pd.DataFrame(
        columns=["eid", "mouse", "trial_index", "onset_s", "delayed", "rt_q", "r2", "rmse", "mae", "onset_mae", "onset_bias"]
    )


def metric_row(exp, method, df, extra=None):
    rec = {
        "experiment": exp,
        "method": method,
        "n_trials": int(len(df)) if df is not None and len(df) else 0,
        "n_mice": int(df.mouse.nunique()) if df is not None and len(df) and "mouse" in df.columns else 0,
        "r2": float(np.nanmean(df.r2)) if df is not None and len(df) and "r2" in df.columns else float("nan"),
        "rmse": float(np.nanmean(df.rmse)) if df is not None and len(df) and "rmse" in df.columns else float("nan"),
        "mae": float(np.nanmean(df.mae)) if df is not None and len(df) and "mae" in df.columns else float("nan"),
        "onset_mae": float(np.nanmean(df.onset_mae)) if df is not None and len(df) and "onset_mae" in df.columns else float("nan"),
        "onset_bias": float(np.nanmean(df.onset_bias)) if df is not None and len(df) and "onset_bias" in df.columns else float("nan"),
    }
    if df is not None and len(df) and "rt_q" in df.columns:
        q4 = df[df.rt_q == "Q4"]
        rec["q4_rmse"] = float(np.nanmean(q4.rmse)) if len(q4) else float("nan")
        rec["q4_n"] = int(len(q4))
        delayed = df[df.delayed >= 0.5] if "delayed" in df.columns else q4
        rec["delayed_rmse"] = float(np.nanmean(delayed.rmse)) if len(delayed) else float("nan")
    if extra:
        rec.update(extra)
    return rec


def train_ae(rows, cfg, dev):
    ae = SpikeAE(d_latent=int(cfg["d_latent"]), d_state=int(cfg["d_state"]), n_blocks=2).to(dev)
    opt = torch.optim.AdamW(ae.parameters(), lr=float(cfg["lr"]))
    spk = torch.as_tensor(stack_key(rows, "counts").transpose(0, 2, 1), dtype=torch.float32)  # N,T,E
    xyz = torch.as_tensor(stack_key(rows, "xyz"), dtype=torch.float32)
    mask_e = torch.as_tensor(np.stack([r["mask_e"] for r in rows]), dtype=torch.bool)
    mask_t = torch.as_tensor(stack_mask(rows), dtype=torch.bool)
    n = spk.size(0)
    batch = max(1, min(int(cfg["batch"]), n))
    for epoch in range(int(cfg["ae_epochs"])):
        ae.train()
        perm = torch.randperm(n)
        losses = []
        for s in range(0, n, batch):
            idx = perm[s : s + batch]
            x = spk[idx].to(dev)
            # coordinated dropout
            drop = (torch.rand_like(x) < 0.2).to(x.dtype)
            x_in = x * (1.0 - drop) / 0.8
            z, lam = ae(x_in, xyz[idx].to(dev), mask_e[idx].to(dev))
            nll = lam - x * torch.log(lam.clamp(min=1e-4))
            m = (mask_t[idx].to(dev)[:, :, None] & mask_e[idx].to(dev)[:, None, :] & drop.bool())
            loss = (nll * m.to(nll.dtype)).sum() / m.to(nll.dtype).sum().clamp(min=1.0)
            loss = loss + 1e-3 * (z.pow(2).mean())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        log(f"    ae epoch {epoch:02d}  {np.mean(losses):.4f}")
    return freeze(ae)


@torch.no_grad()
def encode_rows(ae, rows, dev):
    spk = torch.as_tensor(stack_key(rows, "counts").transpose(0, 2, 1), dtype=torch.float32, device=dev)
    xyz = torch.as_tensor(stack_key(rows, "xyz"), dtype=torch.float32, device=dev)
    mask_e = torch.as_tensor(np.stack([r["mask_e"] for r in rows]), dtype=torch.bool, device=dev)
    z = ae.encode(spk, xyz, mask_e)
    return z.cpu().numpy()


# ---------------------------------------------------------------------------
# Area helpers (D)
# ---------------------------------------------------------------------------


def area_tensor(rows, vocab, max_t):
    n_a = len(vocab)
    idx = {a: i for i, a in enumerate(vocab)}
    x = np.zeros((len(rows), n_a, N_BANDS, max_t), np.float32)
    m = np.zeros((len(rows), n_a), dtype=bool)
    xyz = np.zeros((len(rows), n_a, 3), np.float32)
    for bi, r in enumerate(rows):
        for e, a in enumerate(r["areas"]):
            if not r["mask_e"][e]:
                continue
            j = idx.get(str(a))
            if j is None:
                continue
            if not m[bi, j]:
                x[bi, j] = r["lfp"][e]
                xyz[bi, j] = r["xyz"][e]
                m[bi, j] = True
            else:
                x[bi, j] = 0.5 * (x[bi, j] + r["lfp"][e])
                xyz[bi, j] = 0.5 * (xyz[bi, j] + r["xyz"][e])
    return x, m, xyz


def atlas_centroids(rows, vocab):
    acc = {a: [] for a in vocab}
    for r in rows:
        for e, a in enumerate(r["areas"]):
            if r["mask_e"][e] and str(a) in acc:
                acc[str(a)].append(r["xyz"][e])
    out = np.zeros((len(vocab), 3), np.float32)
    for i, a in enumerate(vocab):
        if acc[a]:
            out[i] = np.mean(acc[a], 0)
    return out


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------


def _split_rows(bundle):
    return bundle["packs"]["train"], bundle["packs"]["val"], bundle["packs"]["test"]


def _lfp_spk_arrays(rows):
    lfp = stack_key(rows, "lfp_flat")
    spk = stack_key(rows, "spk")
    mask = stack_mask(rows)
    return lfp, spk, mask


def spike_history(spk):
    hist = np.zeros_like(spk)
    hist[:, :, 1:] = spk[:, :, :-1]
    return hist


def run_A(ctx):
    cfg, method, dev = dict(ctx["cfg"]), ctx["method"], ctx["dev"]
    cfg["ou"] = "ou" in method
    tr, va, te = _split_rows(ctx["bundle"])
    lfp_tr, spk_tr, m_tr = _lfp_spk_arrays(tr)
    lfp_va, spk_va, m_va = _lfp_spk_arrays(va)
    lfp_te, spk_te, m_te = _lfp_spk_arrays(te)
    y_tr = stack_key(tr, "y_z")
    extra = {"ou": bool(cfg.get("ou"))}
    alpha_bar = cosine_alpha_bar(cfg["diff_steps"])
    direction = "lfp_from_spk" if "l2s" in method else "spk_from_lfp"
    if direction == "lfp_from_spk":
        x_tr, c_tr, x_te, c_te = lfp_tr, spk_tr, lfp_te, spk_te
        x_va, c_va = lfp_va, spk_va
    else:
        x_tr, c_tr, x_te, c_te = spk_tr, lfp_tr, spk_te, lfp_te
        x_va, c_va = spk_va, lfp_va
    if "hist" in method:
        c_tr = np.concatenate([c_tr, spike_history(spk_tr)], 1)
        c_va = np.concatenate([c_va, spike_history(spk_va)], 1)
        c_te = np.concatenate([c_te, spike_history(spk_te)], 1)
        extra["spike_history"] = True
    gen = None
    if method.startswith("ridge") or method.startswith("linear"):
        w, b = train_linear_map(c_tr, x_tr, m_tr)
        hat = apply_linear(c_te, w, b)
        extra["pearson"] = pearson(x_te.transpose(0, 2, 1)[m_te], hat.transpose(0, 2, 1)[m_te])
        gen = hat
    elif method.startswith("gru"):
        model = train_gru_map(c_tr.shape[1], x_tr.shape[1], c_tr, x_tr, m_tr, cfg, dev)
        with torch.no_grad():
            gen = model(torch.as_tensor(c_te, device=dev)).cpu().numpy()
        extra["pearson"] = pearson(x_te.transpose(0, 2, 1)[m_te], gen.transpose(0, 2, 1)[m_te])
    elif method.startswith("ldns"):
        ae = train_ae(tr, cfg, dev)
        z_tr = encode_rows(ae, tr, dev)
        z_va = encode_rows(ae, va, dev)
        z_te = encode_rows(ae, te, dev)
        # z: N, T, D -> N, D, T
        zt, zv, ze = [np.transpose(z, (0, 2, 1)) for z in (z_tr, z_va, z_te)]
        ds_tr = FlatDS(zt, m_tr, seq=c_tr)
        ds_va = FlatDS(zv, m_va, seq=c_va)
        den = make_denoiser("s4", zt.shape[1], cfg, seq_ch=c_tr.shape[1]).to(dev)
        hist = train_denoiser(
            den,
            {"train": make_loader(ds_tr, cfg["batch"], True, cfg["seed"]), "val": make_loader(ds_va, cfg["batch"], False, cfg["seed"])},
            cfg,
            alpha_bar,
            dev,
        )
        extra["diff_best_val"] = hist["best_val"]
        samp = ddim_sample(
            den,
            (ze.shape[0], ze.shape[1], ze.shape[2]),
            alpha_bar,
            1,
            cfg["ddim_steps"],
            seq=torch.as_tensor(c_te, device=dev),
            z_clip=cfg["z_clip"],
            ou=bool(cfg.get("ou")),
        )
        z_hat = samp[:, 0].transpose(1, 2).cpu()  # N, T, D
        xyz = torch.as_tensor(stack_key(te, "xyz"), device=dev)
        mask_e = torch.as_tensor(np.stack([r["mask_e"] for r in te]), dtype=torch.bool, device=dev)
        lam = ae.decode_rates(z_hat.to(dev), xyz, mask_e).cpu().numpy()
        gen = np.log1p(lam).transpose(0, 2, 1)  # N, E, T
        extra["pearson"] = pearson(x_te.transpose(0, 2, 1)[m_te], gen.transpose(0, 2, 1)[m_te])
        torch.save({"ae": ae.state_dict(), "den": den.state_dict()}, ctx["job_dir"] / "model.pt")
    else:
        kind = "structured" if "struct" in method or method.startswith("ddpm") else "dilated"
        den = make_denoiser(kind, x_tr.shape[1], cfg, seq_ch=c_tr.shape[1]).to(dev)
        ds_tr = FlatDS(x_tr, m_tr, seq=c_tr)
        ds_va = FlatDS(x_va, m_va, seq=c_va)
        hist = train_denoiser(
            den,
            {"train": make_loader(ds_tr, cfg["batch"], True, cfg["seed"]), "val": make_loader(ds_va, cfg["batch"], False, cfg["seed"])},
            cfg,
            alpha_bar,
            dev,
        )
        extra["diff_best_val"] = hist["best_val"]
        samp = ddim_sample(
            den,
            (x_te.shape[0], x_te.shape[1], x_te.shape[2]),
            alpha_bar,
            max(1, int(cfg["n_samples"])),
            cfg["ddim_steps"],
            seq=torch.as_tensor(c_te, device=dev),
            z_clip=cfg["z_clip"],
            ou=bool(cfg.get("ou")),
        )
        gen = samp.mean(1).cpu().numpy()
        extra["pearson"] = pearson(x_te.transpose(0, 2, 1)[m_te], gen.transpose(0, 2, 1)[m_te])
        extra["rmse_signal"] = float(np.sqrt(np.mean((x_te.transpose(0, 2, 1)[m_te] - gen.transpose(0, 2, 1)[m_te]) ** 2)))
        torch.save(den.state_dict(), ctx["job_dir"] / "model.pt")
    # downstream: readout on real other modality + generated this modality
    if direction == "lfp_from_spk":
        fused_tr = np.concatenate([spk_tr, lfp_tr], 1)
        fused_te_real = np.concatenate([spk_te, lfp_te], 1)
        fused_te_gen = np.concatenate([spk_te, gen], 1)
        fused_te_miss = np.concatenate([spk_te, np.zeros_like(lfp_te)], 1)
    else:
        fused_tr = np.concatenate([spk_tr, lfp_tr], 1)
        fused_te_real = np.concatenate([spk_te, lfp_te], 1)
        fused_te_gen = np.concatenate([gen, lfp_te], 1)
        fused_te_miss = np.concatenate([np.zeros_like(spk_te), lfp_te], 1)
    readout = train_readout(fused_tr, y_tr, m_tr, cfg, dev)
    yhat_real = predict_readout(readout, fused_te_real, m_te, ctx["bundle"]["y_mean"], ctx["bundle"]["y_std"], dev)
    yhat_gen = predict_readout(readout, fused_te_gen, m_te, ctx["bundle"]["y_mean"], ctx["bundle"]["y_std"], dev)
    yhat_miss = predict_readout(readout, fused_te_miss, m_te, ctx["bundle"]["y_mean"], ctx["bundle"]["y_std"], dev)
    df_real = score_y(te, yhat_real, ctx["bundle"]["rt_edges"])
    df_gen = score_y(te, yhat_gen, ctx["bundle"]["rt_edges"])
    df_miss = score_y(te, yhat_miss, ctx["bundle"]["rt_edges"])
    df_gen.to_csv(ctx["job_dir"] / "trial_metrics.csv", index=False)
    e_miss = float(np.nanmean(df_miss.rmse)) if len(df_miss) else float("nan")
    e_real = float(np.nanmean(df_real.rmse)) if len(df_real) else float("nan")
    e_gen = float(np.nanmean(df_gen.rmse)) if len(df_gen) else float("nan")
    extra["recovery_g"] = float((e_miss - e_gen) / (e_miss - e_real)) if np.isfinite(e_miss) and abs(e_miss - e_real) > 1e-6 else float("nan")
    extra["rmse_real_fused"] = e_real
    extra["rmse_missing"] = e_miss
    extra["generated_modality"] = "lfp" if direction == "lfp_from_spk" else "spikes"
    extra["n_params"] = n_params(readout)
    rows = [
        metric_row("A", method, df_gen, extra),
        metric_row("A", method + "_real_fused", df_real, {"generated_modality": extra["generated_modality"]}),
        metric_row("A", method + "_missing", df_miss, {"generated_modality": extra["generated_modality"]}),
    ]
    log(f"  A {method}  pearson={extra.get('pearson')}  G={extra.get('recovery_g')}  RMSE_gen={e_gen:.3f}")
    return rows


def run_B(ctx):
    cfg, method, dev = ctx["cfg"], ctx["method"], ctx["dev"]
    tr, va, te = _split_rows(ctx["bundle"])
    lfp_tr, spk_tr, m_tr = _lfp_spk_arrays(tr)
    lfp_te, spk_te, m_te = _lfp_spk_arrays(te)
    y_tr = stack_key(tr, "y_z")
    fused_tr = np.concatenate([spk_tr, lfp_tr], 1)
    fused_te = np.concatenate([spk_te, lfp_te], 1)
    rt = np.array([r["onset_s"] for r in tr], np.float64)
    edges = ctx["bundle"]["rt_edges"]
    long_m = np.array([assign_q(v, edges) == "Q4" for v in rt])
    long_idx = np.flatnonzero(long_m)
    if long_idx.size == 0:
        long_idx = np.arange(len(tr))
    xs, ys, ms = fused_tr, y_tr, m_tr
    extra = {"n_long": int(long_m.sum())}
    if method == "oversample":
        xs = np.concatenate([fused_tr, fused_tr[long_idx]], 0)
        ys = np.concatenate([y_tr, y_tr[long_idx]], 0)
        ms = np.concatenate([m_tr, m_tr[long_idx]], 0)
    elif method == "jitter":
        noise = np.random.default_rng(cfg["seed"]).normal(0, 0.1, fused_tr[long_idx].shape).astype(np.float32)
        xs = np.concatenate([fused_tr, fused_tr[long_idx] + noise], 0)
        ys = np.concatenate([y_tr, y_tr[long_idx]], 0)
        ms = np.concatenate([m_tr, m_tr[long_idx]], 0)
    elif method in ("uncond", "rt_cond"):
        joint = fused_tr
        glob = np.stack(
            [
                np.nan_to_num(rt / 2.0, nan=0.0),
                np.array([r["delayed"] for r in tr], np.float32),
            ],
            1,
        ).astype(np.float32)
        if method == "uncond":
            glob = np.zeros_like(glob)
        alpha_bar = cosine_alpha_bar(cfg["diff_steps"])
        den = make_denoiser("structured", joint.shape[1], cfg, glob_dim=2).to(dev)
        ds_tr = FlatDS(joint, m_tr, glob=glob)
        lfp_va, spk_va, m_va = _lfp_spk_arrays(va)
        glob_va = np.stack(
            [
                np.nan_to_num(np.array([r["onset_s"] for r in va]) / 2.0, nan=0.0),
                np.array([r["delayed"] for r in va], np.float32),
            ],
            1,
        ).astype(np.float32)
        if method == "uncond":
            glob_va = np.zeros_like(glob_va)
        ds_va = FlatDS(np.concatenate([spk_va, lfp_va], 1), m_va, glob=glob_va)
        hist = train_denoiser(
            den,
            {"train": make_loader(ds_tr, cfg["batch"], True, cfg["seed"]), "val": make_loader(ds_va, cfg["batch"], False, cfg["seed"])},
            cfg,
            alpha_bar,
            dev,
        )
        extra["diff_best_val"] = hist["best_val"]
        g_long = torch.as_tensor(glob[long_idx], device=dev)
        samp = ddim_sample(
            den,
            (int(long_idx.size), joint.shape[1], joint.shape[2]),
            alpha_bar,
            1,
            cfg["ddim_steps"],
            glob=g_long,
            z_clip=cfg["z_clip"],
        )
        syn = samp[:, 0].cpu().numpy()
        xs = np.concatenate([fused_tr, syn], 0)
        ys = np.concatenate([y_tr, y_tr[long_idx]], 0)
        ms = np.concatenate([m_tr, m_tr[long_idx]], 0)
        torch.save(den.state_dict(), ctx["job_dir"] / "model.pt")
        pd.DataFrame(
            {
                "source_idx": long_idx,
                "onset_s": rt[long_idx],
                "eid": [tr[i]["eid"] for i in long_idx],
                "mouse": [tr[i]["mouse"] for i in long_idx],
            }
        ).to_csv(ctx["job_dir"] / "augmentation_manifest.csv", index=False)
    readout = train_readout(xs, ys, ms, cfg, dev)
    yhat = predict_readout(readout, fused_te, m_te, ctx["bundle"]["y_mean"], ctx["bundle"]["y_std"], dev)
    df = score_y(te, yhat, edges)
    df.to_csv(ctx["job_dir"] / "trial_metrics.csv", index=False)
    extra["augmentation_strategy"] = method
    log(f"  B {method}  RMSE={float(np.nanmean(df.rmse)):.3f}  Q4={metric_row('B', method, df).get('q4_rmse')}")
    return [metric_row("B", method, df, extra)]


def _neighbor_items(rows, k, random_neighbors=False, seed=0, per_trial=4):
    rng = np.random.default_rng(int(seed))
    items = []
    for bi, r in enumerate(rows):
        e_idx = np.flatnonzero(r["mask_e"])
        if e_idx.size < 2:
            continue
        take = e_idx if e_idx.size <= per_trial else rng.choice(e_idx, size=per_trial, replace=False)
        for e in take:
            if random_neighbors:
                others = e_idx[e_idx != e]
                if others.size < 1:
                    continue
                nb = rng.choice(others, size=min(k, others.size), replace=False)
            else:
                nb = r["knn"][e]
                ok = r["knn_ok"][e] & r["mask_e"][nb]
                nb = nb[ok]
                if nb.size < 1:
                    continue
            k_use = min(k, int(nb.size))
            nb = nb[:k_use]
            tgt = r["lfp"][int(e)]  # 6, T
            cond = np.zeros((k * N_BANDS, tgt.shape[-1]), np.float32)
            for j, nei in enumerate(nb[:k]):
                cond[j * N_BANDS : (j + 1) * N_BANDS] = r["lfp"][int(nei)]
            rel = np.zeros(k * 3, np.float32)
            for j, nei in enumerate(nb[:k]):
                rel[j * 3 : (j + 1) * 3] = r["xyz"][int(nei)] - r["xyz"][int(e)]
            items.append({"x": tgt.astype(np.float32), "seq": cond, "glob": rel, "mask": r["mask_t"], "row": bi, "e": int(e)})
    return items


def run_C(ctx):
    cfg, method, dev = ctx["cfg"], ctx["method"], ctx["dev"]
    tr, va, te = _split_rows(ctx["bundle"])
    k = int(cfg["k_ee"])
    random_nb = method == "random_knn"
    tr_i = _neighbor_items(tr, k, random_neighbors=random_nb, seed=cfg["seed"])
    va_i = _neighbor_items(va, k, random_neighbors=random_nb, seed=cfg["seed"] + 1)
    te_i = _neighbor_items(te, k, random_neighbors=random_nb, seed=cfg["seed"] + 2, per_trial=8)
    if len(tr_i) < 4 or len(te_i) < 1:
        log("  C skip: too few neighbor items")
        return [metric_row("C", method, pd.DataFrame(), {"note": "too few items"})]
    x_tr = np.stack([it["x"] for it in tr_i])
    c_tr = np.stack([it["seq"] for it in tr_i])
    g_tr = np.stack([it["glob"] for it in tr_i])
    m_tr = np.stack([it["mask"] for it in tr_i])
    x_te = np.stack([it["x"] for it in te_i])
    c_te = np.stack([it["seq"] for it in te_i])
    g_te = np.stack([it["glob"] for it in te_i])
    m_te = np.stack([it["mask"] for it in te_i])
    extra = {"n_train_items": len(tr_i), "n_test_items": len(te_i)}
    if method in ("mean_knn", "random_knn") and "ddpm" not in method and "gru" not in method:
        # mean of neighbor bands
        k_use = c_te.shape[1] // N_BANDS
        acc = np.zeros_like(x_te)
        for j in range(k_use):
            acc += c_te[:, j * N_BANDS : (j + 1) * N_BANDS]
        gen = acc / max(k_use, 1)
    elif method == "gru_knn":
        model = train_gru_map(c_tr.shape[1], N_BANDS, c_tr, x_tr, m_tr, cfg, dev)
        with torch.no_grad():
            gen = model(torch.as_tensor(c_te, device=dev)).cpu().numpy()
    else:
        kind = "structured"
        glob_dim = int(g_tr.shape[1])
        if method == "inpaint":
            # full-array inpaint trained with random electrode dropout
            lfp_tr = stack_key(tr, "lfp_flat")
            lfp_va = stack_key(va, "lfp_flat")
            lfp_te = stack_key(te, "lfp_flat")
            m_tr_t = stack_mask(tr)
            m_va_t = stack_mask(va)
            den = make_denoiser(kind, lfp_tr.shape[1], cfg, seq_ch=lfp_tr.shape[1]).to(dev)
            # cond = observed channels (zeros on dropped) — built on the fly in a small loop
            def masked_cond(arr, mask_e_rows, rng):
                cond = arr.copy()
                b, c, t_len = cond.shape
                e = c // N_BANDS
                for i in range(b):
                    alive = np.flatnonzero(mask_e_rows[i])
                    if alive.size < 2:
                        continue
                    n_drop = int(rng.integers(1, alive.size))
                    drop = rng.choice(alive, size=n_drop, replace=False)
                    for d in drop:
                        cond[i, d * N_BANDS : (d + 1) * N_BANDS] = 0.0
                return cond

            rng = np.random.default_rng(cfg["seed"])
            mask_e_tr = np.stack([r["mask_e"] for r in tr])
            mask_e_va = np.stack([r["mask_e"] for r in va])
            c_tr_m = masked_cond(lfp_tr, mask_e_tr, rng)
            c_va_m = masked_cond(lfp_va, mask_e_va, rng)
            ds_tr = FlatDS(lfp_tr, m_tr_t, seq=c_tr_m)
            ds_va = FlatDS(lfp_va, m_va_t, seq=c_va_m)
            hist = train_denoiser(
                den,
                {"train": make_loader(ds_tr, cfg["batch"], True, cfg["seed"]), "val": make_loader(ds_va, cfg["batch"], False, cfg["seed"])},
                cfg,
                cosine_alpha_bar(cfg["diff_steps"]),
                dev,
            )
            extra["diff_best_val"] = hist["best_val"]
            gen = np.zeros_like(x_te)
            for j, it in enumerate(te_i):
                cond = lfp_te[it["row"]].copy()
                e = it["e"]
                sl = slice(e * N_BANDS, (e + 1) * N_BANDS)
                cond_z = cond.copy()
                cond_z[sl] = 0.0
                obs_m = torch.ones(1, cond.shape[0], cond.shape[1], dtype=torch.bool, device=dev)
                obs_m[:, sl] = False
                samp = ddim_sample(
                    den,
                    (1, cond.shape[0], cond.shape[1]),
                    cosine_alpha_bar(cfg["diff_steps"]),
                    1,
                    cfg["ddim_steps"],
                    seq=torch.as_tensor(cond_z[None], device=dev),
                    z_clip=cfg["z_clip"],
                    observed=torch.as_tensor(cond[None], device=dev),
                    obs_mask=obs_m,
                    ou=bool(cfg.get("ou")),
                )
                gen[j] = samp[0, 0, sl].cpu().numpy()
            torch.save(den.state_dict(), ctx["job_dir"] / "model.pt")
        else:
            x_va = np.stack([it["x"] for it in va_i]) if va_i else x_tr[:1]
            c_va = np.stack([it["seq"] for it in va_i]) if va_i else c_tr[:1]
            g_va = np.stack([it["glob"] for it in va_i]) if va_i else g_tr[:1]
            m_va = np.stack([it["mask"] for it in va_i]) if va_i else m_tr[:1]
            den = make_denoiser(kind, N_BANDS, cfg, seq_ch=c_tr.shape[1], glob_dim=glob_dim).to(dev)
            ds_tr = FlatDS(x_tr, m_tr, seq=c_tr, glob=g_tr)
            ds_va = FlatDS(x_va, m_va, seq=c_va, glob=g_va)
            hist = train_denoiser(
                den,
                {"train": make_loader(ds_tr, cfg["batch"], True, cfg["seed"]), "val": make_loader(ds_va, cfg["batch"], False, cfg["seed"])},
                cfg,
                cosine_alpha_bar(cfg["diff_steps"]),
                dev,
            )
            extra["diff_best_val"] = hist["best_val"]
            samp = ddim_sample(
                den,
                (x_te.shape[0], N_BANDS, x_te.shape[2]),
                cosine_alpha_bar(cfg["diff_steps"]),
                max(1, int(cfg["n_samples"])),
                cfg["ddim_steps"],
                seq=torch.as_tensor(c_te, device=dev),
                glob=torch.as_tensor(g_te, device=dev),
                z_clip=cfg["z_clip"],
            )
            gen = samp.mean(1).cpu().numpy()
            torch.save(den.state_dict(), ctx["job_dir"] / "model.pt")
    rmse_b = []
    pear_b = []
    for b in range(N_BANDS):
        yt = x_te[:, b][m_te]
        yp = gen[:, b][m_te]
        rmse_b.append(float(np.sqrt(np.mean((yt - yp) ** 2))))
        pear_b.append(pearson(yt, yp))
    extra.update({f"rmse_{LFP_BANDS[i]}": rmse_b[i] for i in range(N_BANDS)})
    extra["pearson"] = float(np.nanmean(pear_b))
    extra["rmse_signal"] = float(np.nanmean(rmse_b))
    log(f"  C {method}  pearson={extra['pearson']:.3f}  rmse={extra['rmse_signal']:.3f}")
    dummy_df = pd.DataFrame(
        [{"eid": te[it["row"]]["eid"], "mouse": te[it["row"]]["mouse"], "r2": extra["pearson"], "rmse": extra["rmse_signal"]} for it in te_i]
    )
    dummy_df.to_csv(ctx["job_dir"] / "trial_metrics.csv", index=False)
    return [metric_row("C", method, dummy_df, extra)]


def run_D(ctx):
    cfg, method, dev = ctx["cfg"], ctx["method"], ctx["dev"]
    tr, va, te = _split_rows(ctx["bundle"])
    vocab = ctx["bundle"]["area_vocab"][:MAX_AREAS]
    if not vocab:
        log("  D skip: empty area vocab")
        return [metric_row("D", method, pd.DataFrame(), {"note": "no areas"})]
    x_tr, m_tr_a, xyz_tr = area_tensor(tr, vocab, int(cfg["max_t"]))
    x_va, m_va_a, xyz_va = area_tensor(va, vocab, int(cfg["max_t"]))
    x_te, m_te_a, xyz_te = area_tensor(te, vocab, int(cfg["max_t"]))
    tmask_tr = stack_mask(tr)
    tmask_va = stack_mask(va)
    tmask_te = stack_mask(te)
    n_a = len(vocab)
    extra = {"n_areas": n_a, "areas": ",".join(vocab)}
    # oracle: hide one recorded area
    def hide_one(x, m_a, rng):
        cond = x.copy()
        drop = np.zeros(m_a.shape, dtype=bool)
        for i in range(len(x)):
            alive = np.flatnonzero(m_a[i])
            if alive.size < 2:
                continue
            d = int(rng.choice(alive))
            drop[i, d] = True
            cond[i, d] = 0.0
        return cond, drop

    rng = np.random.default_rng(cfg["seed"])
    if method == "area_mean":
        mean_a = np.zeros((n_a, N_BANDS, x_tr.shape[-1]), np.float32)
        for j in range(n_a):
            if m_tr_a[:, j].any():
                mean_a[j] = x_tr[m_tr_a[:, j], j].mean(0)
        gen = np.zeros_like(x_te)
        for i in range(len(te)):
            for j in range(n_a):
                gen[i, j] = mean_a[j]
        drop_te = m_te_a  # score all recorded areas vs session-unaware mean
        target, pred = x_te, gen
        score_mask = m_te_a
    elif method == "area_inpaint":
        cond_tr, drop_tr = hide_one(x_tr, m_tr_a, rng)
        cond_va, drop_va = hide_one(x_va, m_va_a, np.random.default_rng(cfg["seed"] + 1))
        flat = lambda z: z.reshape(z.shape[0], n_a * N_BANDS, z.shape[-1])
        den = make_denoiser("structured", n_a * N_BANDS, cfg, seq_ch=n_a * N_BANDS).to(dev)
        ds_tr = FlatDS(flat(x_tr), tmask_tr, seq=flat(cond_tr))
        ds_va = FlatDS(flat(x_va), tmask_va, seq=flat(cond_va))
        hist = train_denoiser(
            den,
            {"train": make_loader(ds_tr, cfg["batch"], True, cfg["seed"]), "val": make_loader(ds_va, cfg["batch"], False, cfg["seed"])},
            cfg,
            cosine_alpha_bar(cfg["diff_steps"]),
            dev,
        )
        extra["diff_best_val"] = hist["best_val"]
        cond_te, drop_te = hide_one(x_te, m_te_a, np.random.default_rng(cfg["seed"] + 2))
        samp = ddim_sample(
            den,
            (x_te.shape[0], n_a * N_BANDS, x_te.shape[-1]),
            cosine_alpha_bar(cfg["diff_steps"]),
            1,
            cfg["ddim_steps"],
            seq=torch.as_tensor(flat(cond_te), device=dev),
            z_clip=cfg["z_clip"],
        )
        gen = samp[:, 0].cpu().numpy().reshape(x_te.shape)
        target, pred = x_te, gen
        score_mask = drop_te
        torch.save(den.state_dict(), ctx["job_dir"] / "model.pt")
    else:
        # query_xyz: denoise hidden area's (6,T) given other areas flattened + query xyz
        def q_items(x, m_a, xyz, tmask, rng):
            xs, seqs, globs, masks = [], [], [], []
            for i in range(len(x)):
                alive = np.flatnonzero(m_a[i])
                if alive.size < 2:
                    continue
                d = int(rng.choice(alive))
                obs = [j for j in alive if j != d]
                cond = np.zeros((n_a * N_BANDS, x.shape[-1]), np.float32)
                for j in obs:
                    cond[j * N_BANDS : (j + 1) * N_BANDS] = x[i, j]
                xs.append(x[i, d])
                seqs.append(cond)
                globs.append(xyz[i, d])
                masks.append(tmask[i])
            if not xs:
                return None
            return np.stack(xs), np.stack(seqs), np.stack(globs), np.stack(masks)

        tr_q = q_items(x_tr, m_tr_a, xyz_tr, tmask_tr, rng)
        va_q = q_items(x_va, m_va_a, xyz_va, tmask_va, np.random.default_rng(cfg["seed"] + 1))
        te_q = q_items(x_te, m_te_a, xyz_te, tmask_te, np.random.default_rng(cfg["seed"] + 2))
        if tr_q is None or te_q is None:
            log("  D query skip: not enough overlapping areas")
            return [metric_row("D", method, pd.DataFrame(), {"note": "no overlap"})]
        xq, cq, gq, mq = tr_q
        xv, cv, gv, mv = va_q if va_q is not None else tr_q
        xe, ce, ge, me = te_q
        den = make_denoiser("structured", N_BANDS, cfg, seq_ch=cq.shape[1], glob_dim=3).to(dev)
        hist = train_denoiser(
            den,
            {
                "train": make_loader(FlatDS(xq, mq, seq=cq, glob=gq), cfg["batch"], True, cfg["seed"]),
                "val": make_loader(FlatDS(xv, mv, seq=cv, glob=gv), cfg["batch"], False, cfg["seed"]),
            },
            cfg,
            cosine_alpha_bar(cfg["diff_steps"]),
            dev,
        )
        extra["diff_best_val"] = hist["best_val"]
        samp = ddim_sample(
            den,
            (xe.shape[0], N_BANDS, xe.shape[2]),
            cosine_alpha_bar(cfg["diff_steps"]),
            max(1, int(cfg["n_samples"])),
            cfg["ddim_steps"],
            seq=torch.as_tensor(ce, device=dev),
            glob=torch.as_tensor(ge, device=dev),
            z_clip=cfg["z_clip"],
        )
        pred = samp.mean(1).cpu().numpy()
        target = xe
        tmask = me
        extra["pearson"] = pearson(target.transpose(0, 2, 1)[tmask], pred.transpose(0, 2, 1)[tmask])
        extra["rmse_signal"] = float(
            np.sqrt(np.mean((target.transpose(0, 2, 1)[tmask] - pred.transpose(0, 2, 1)[tmask]) ** 2))
        )
        # far-xyz sanity
        far = ge + 0.01
        samp_far = ddim_sample(
            den,
            (xe.shape[0], N_BANDS, xe.shape[2]),
            cosine_alpha_bar(cfg["diff_steps"]),
            1,
            cfg["ddim_steps"],
            seq=torch.as_tensor(ce, device=dev),
            glob=torch.as_tensor(far, device=dev),
            z_clip=cfg["z_clip"],
        )
        pred_far = samp_far[:, 0].cpu().numpy()
        extra["rmse_far_xyz"] = float(
            np.sqrt(np.mean((target.transpose(0, 2, 1)[tmask] - pred_far.transpose(0, 2, 1)[tmask]) ** 2))
        )
        torch.save(den.state_dict(), ctx["job_dir"] / "model.pt")
        dummy_df = pd.DataFrame([{"eid": "query", "mouse": "all", "r2": extra["pearson"], "rmse": extra["rmse_signal"]}])
        dummy_df.to_csv(ctx["job_dir"] / "trial_metrics.csv", index=False)
        log(f"  D {method}  pearson={extra['pearson']:.3f}  rmse={extra['rmse_signal']:.3f}  far={extra['rmse_far_xyz']:.3f}")
        return [metric_row("D", method, dummy_df, extra)]

    # score area_mean / area_inpaint
    pears, rmses = [], []
    for j in range(n_a):
        use = score_mask[:, j]
        if use.sum() < 1:
            continue
        yt = target[use, j]
        yp = pred[use, j]
        tm = tmask_te[use]
        yt = yt.transpose(0, 2, 1)[tm] if yt.ndim == 3 else yt
        # yt: U, 6, T ; tm: U, T
        yy, pp = [], []
        for u, ok in enumerate(use.nonzero()[0]):
            mt = tmask_te[ok]
            yy.append(target[ok, j][:, mt])
            pp.append(pred[ok, j][:, mt])
        if not yy:
            continue
        ycat, pcat = np.concatenate(yy, 1), np.concatenate(pp, 1)
        pears.append(pearson(ycat, pcat))
        rmses.append(float(np.sqrt(np.mean((ycat - pcat) ** 2))))
    extra["pearson"] = float(np.nanmean(pears)) if pears else float("nan")
    extra["rmse_signal"] = float(np.nanmean(rmses)) if rmses else float("nan")
    dummy_df = pd.DataFrame([{"eid": "areas", "mouse": "all", "r2": extra["pearson"], "rmse": extra["rmse_signal"]}])
    dummy_df.to_csv(ctx["job_dir"] / "trial_metrics.csv", index=False)
    log(f"  D {method}  pearson={extra['pearson']}  rmse={extra['rmse_signal']}")
    return [metric_row("D", method, dummy_df, extra)]


RUNNERS = {"A": run_A, "B": run_B, "C": run_C, "D": run_D}

JOB_SPEC = (
    ("A", "ridge_l2s"),
    ("A", "gru_l2s"),
    ("A", "ddpm_l2s"),
    ("A", "ddpm_l2s_ou"),
    ("A", "gru_s2l"),
    ("A", "ldns_s2l"),
    ("A", "ldns_s2l_hist"),
    ("A", "ddpm_s2l"),
    ("B", "original"),
    ("B", "oversample"),
    ("B", "jitter"),
    ("B", "uncond"),
    ("B", "rt_cond"),
    ("C", "mean_knn"),
    ("C", "gru_knn"),
    ("C", "random_knn"),
    ("C", "ddpm_knn"),
    ("C", "inpaint"),
    ("D", "area_mean"),
    ("D", "query_xyz"),
    ("D", "area_inpaint"),
)


def job_grid(args):
    split = args.split
    fold = args.fold
    seed = int(args.seed)
    want_exp = None if str(args.experiment) == "all" else str(args.experiment).upper()
    want_m = None if str(args.method) == "all" else str(args.method)
    jobs = []
    for exp, method in JOB_SPEC:
        if want_exp and exp != want_exp:
            continue
        if want_m and method != want_m:
            continue
        if getattr(args, "self_test", False) and (exp, method) not in SELFTEST_METHODS:
            continue
        jobs.append({"experiment": exp, "method": method, "split": split, "fold": fold, "seed": seed})
    return jobs


def aggregate(out):
    out = Path(out)
    paths = sorted((out / "jobs").glob("*/metrics.csv"))
    if not paths:
        raise SystemExit(f"no per-job metrics under {out / 'jobs'}")
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    dest = out / "summary_metrics.csv"
    df.to_csv(dest, index=False)
    log(f"aggregated {len(df)} rows from {len(paths)} jobs -> {dest}")
    return df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def apply_pilot(args):
    if not args.pilot:
        return args
    args.split = args.split or "lto"
    if args.fold in (None, "", "lto05"):
        args.fold = "lto05"
    args.split = "lto"
    args.fast = True
    return args


def apply_fast(cfg, fast, self_test):
    if self_test:
        cfg.update(
            epochs=2,
            patience=2,
            ae_epochs=2,
            n_samples=2,
            hidden=32,
            n_blocks=2,
            diff_steps=10,
            ddim_steps=4,
            batch=8,
            max_e=8,
            max_t=48,
            d_latent=8,
            d_state=16,
        )
    elif fast:
        cfg.update(epochs=12, patience=5, ae_epochs=8, n_samples=4, hidden=64, n_blocks=3, diff_steps=40, ddim_steps=8, batch=16)
    return cfg


def smoke_unit(dev):
    set_seed(0)
    t_len, c, n = 16, 3, 8
    x = torch.linspace(0, 1, t_len)[None, None, :].repeat(n, c, 1)
    x = x + 0.05 * torch.randn_like(x)
    glob = torch.zeros(n, 2)
    glob[n // 2 :] = 1
    mask = torch.ones(n, t_len, dtype=torch.bool)
    cfg = {**DEFAULTS, "epochs": 8, "patience": 8, "batch": 8, "diff_steps": 10, "hidden": 32, "n_blocks": 2}
    model = DilatedDenoiser(in_ch=c, hidden=32, n_blocks=2, glob_dim=2).to(dev)
    ds = FlatDS(x.numpy(), mask.numpy(), glob=glob.numpy())
    hist = train_denoiser(model, {"train": make_loader(ds, 8, True, 0), "val": make_loader(ds, 8, False, 0)}, cfg, cosine_alpha_bar(10), dev)
    assert torch.isfinite(torch.tensor(hist["train"][-1]))
    assert hist["train"][-1] < hist["train"][0] * 1.2 or hist["train"][-1] < 0.5
    s0 = ddim_sample(model, (4, c, t_len), cosine_alpha_bar(10), 2, 4, glob=torch.zeros(4, 2, device=dev))
    s1 = ddim_sample(model, (4, c, t_len), cosine_alpha_bar(10), 2, 4, glob=torch.ones(4, 2, device=dev))
    assert torch.isfinite(s0).all() and torch.isfinite(s1).all()
    log(f"  unit smoke ok  train {hist['train'][0]:.3f}->{hist['train'][-1]:.3f}")
    # S4D + structured construct
    s4 = S4D(8, 16).to(dev)
    y = s4(torch.randn(2, 20, 8, device=dev))
    assert y.shape == (2, 20, 8) and torch.isfinite(y).all()
    sc = StructuredConv1d(4, 8, 3).to(dev)
    z = sc(torch.randn(2, 4, 30, device=dev))
    assert z.shape[-1] == 30 and torch.isfinite(z).all()
    return True


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Neural diffusion experiments A–D on ModelDataRightContra")
    slurm_utils.add_common_args(p)
    p.add_argument("--experiment", default="all", help="A, B, C, D, or all")
    p.add_argument("--method", default="all")
    p.add_argument("--pilot", action="store_true", help="LTO lto05 fast screen of every method")
    p.add_argument("--split", default="lto")
    p.add_argument("--fold", default="lto05")
    p.add_argument("--fast", action="store_true")
    p.add_argument("--seed", type=int, default=SEED0)
    p.add_argument("--output-dir", default=str(OUT_ROOT))
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--dummy", action="store_true")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    return p.parse_args(argv)


def main():
    global _LOG_FH
    args = parse_args()
    apply_pilot(args)
    args.split = str(args.split).lower()
    if args.list_jobs:
        slurm_utils.print_jobs(job_grid(args))
        return
    dummy = bool(args.dummy or args.self_test)
    if args.self_test and str(args.device) == "auto":
        args.device = "cpu"
    cfg = dict(DEFAULTS)
    cfg["seed"] = int(args.seed)
    if args.epochs is not None:
        cfg["epochs"] = int(args.epochs)
    if args.batch_size is not None:
        cfg["batch"] = int(args.batch_size)
    cfg = apply_fast(cfg, args.fast, args.self_test)
    out = run_dir(args.output_dir, "dummy" if dummy else args.split, "dummy" if dummy else args.fold, cfg["seed"])
    if args.aggregate:
        aggregate(out)
        return
    set_seed(cfg["seed"])
    dev = device_of(args.device)
    job_i = slurm_utils.resolve_job_index(args.job)
    jobs = job_grid(args)
    job_cfg = None
    if job_i is not None:
        job_cfg = slurm_utils.pick_config(jobs, job_i)
        args.experiment = job_cfg["experiment"]
        args.method = job_cfg["method"]
    _LOG_FH = open(out / "run.log", "a", buffering=1)
    try:
        save_json(out / "config.json", {**cfg, "args": vars(args), "dummy": dummy})
        if args.self_test:
            smoke_unit(dev)
        bundle = prepare_bundle(args, cfg, dummy)
        pd.DataFrame([bundle["summary"]]).to_csv(out / "dataset_summary.csv", index=False)
        log(f"fold {bundle['spec']['eval']}/{bundle['spec']['fold_id']}  n_train={bundle['summary']['n_train']} n_test={bundle['summary']['n_test']}")
        todo = jobs if job_cfg is None else [job_cfg]
        summary = []
        failures = []
        for jc in todo:
            tag = f"{jc['experiment']}_{jc['method']}"
            if job_cfg is not None:
                slurm_utils.begin_job(out, job_i, slurm_utils.tag_of(jc), **jc)
                jdir = slurm_utils.job_dir()
            else:
                jdir = out / "jobs" / tag
                jdir.mkdir(parents=True, exist_ok=True)
            log(f"job {tag}  device={dev}  params-hidden={cfg['hidden']}")
            ctx = {
                "cfg": dict(cfg),
                "dev": dev,
                "bundle": bundle,
                "method": jc["method"],
                "job_dir": Path(jdir),
                "dummy": dummy,
            }
            try:
                rows = RUNNERS[jc["experiment"]](ctx)
                summary.extend(rows or [])
                if rows:
                    pd.DataFrame(rows).to_csv(Path(jdir) / "metrics.csv", index=False)
                slurm_utils.write_status(state="done", method=jc["method"], experiment=jc["experiment"])
            except Exception:
                msg = traceback.format_exc()
                log(f"FAILED {tag}\n{msg}")
                (Path(jdir) / "error.txt").write_text(msg)
                failures.append(tag)
                slurm_utils.write_status(state="failed", error=msg[-2000:])
                if job_cfg is not None:
                    raise
        if summary:
            pd.DataFrame(summary).to_csv(out / "summary_metrics.csv", index=False)
        log(f"done  failures={failures or 'none'}  out={out}")
        if failures and job_cfg is None:
            raise SystemExit(f"failed: {failures}")
    finally:
        if _LOG_FH is not None:
            _LOG_FH.close()


if __name__ == "__main__":
    main()
