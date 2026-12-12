"""
models.py — all architectures for the confirmatory pipeline.

Defined once and imported by 02_Controlled_Ablation, 03_Time_Order_Fusion
and 04_Representative_Baselines so that no configuration can drift between
notebooks (professor's point 4: unique model identifier per configuration).

Model identifiers
-----------------
Ablation grid (A-E), all sharing classifier, optimiser and training budget:
    A  : conv front-end,   no freq-conditioning, no DFP
    B  : Morlet-init conv, no freq-conditioning, no DFP
    C  : conv front-end,   freq-conditioning,    no DFP
    D  : Morlet-init conv, freq-conditioning,    no DFP
    E  : Morlet-init conv, freq-conditioning,    DFP
    A_DFP : conv front-end, no freq-conditioning, DFP   (2x2 + DFP main effect)

Wavelet-constrained front-end:
    F     : parameterised Morlet, modality-separated, no DFP
    F_DFP : parameterised Morlet, modality-separated, DFP

Fusion (notebook 03):
    FUSE_TIME | FUSE_ORDER | FUSE_BOTH

Baselines (notebook 04):
    WDCNN | RESNET1D | TRANSFORMER | MAMBA_VANILLA | MAMBA_RFMATCHED
    INCEPTIONTIME | SPECTRAL_XGB (in notebook)
    MODFUSE_EARLY | MODFUSE_LATE | MODFUSE_GATED
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import welch, find_peaks

N_CLASSES = 15
FS = 5000


# ============================================================================
# selective state-space scan (shared by every SSM-based model)
# ============================================================================
@torch.jit.script
def ssm_scan(A_bar: torch.Tensor, B_bar: torch.Tensor,
             u_exp: torch.Tensor, C_all: torch.Tensor) -> torch.Tensor:
    B, L, D, N = A_bar.shape
    h = torch.zeros(B, D, N, device=A_bar.device, dtype=A_bar.dtype)
    outputs = torch.zeros(B, L, D, device=A_bar.device, dtype=A_bar.dtype)
    for t in range(L):
        h = A_bar[:, t] * h + B_bar[:, t] * u_exp[:, t]
        outputs[:, t] = (C_all[:, t].unsqueeze(1) * h).sum(-1)
    return outputs


# ============================================================================
# Morlet helpers
# ============================================================================
def reconstruct_recording(X, rec_all, rec_id, ch, win=1024, stride=512):
    """Rebuild a full recording from its overlapping windows."""
    w = X[rec_all == rec_id][:, ch, :]
    return np.concatenate([w[:, :stride].reshape(-1), w[-1, stride:]])


def extract_morlet_freqs(X, rec_all, train_recs, n_freqs=16,
                         fs=FS, nperseg=4096, f_lo=10, f_hi=170):
    """
    High-resolution spectral peaks from TRAINING recordings only.

    Uses reconstructed recordings (not single windows) so the frequency
    resolution is fs/nperseg rather than fs/window_length.
    """
    acc, f = [], None
    for r in train_recs:
        for ch in (0, 1):
            f, p = welch(reconstruct_recording(X, rec_all, r, ch),
                         fs=fs, nperseg=nperseg)
            acc.append(p)
    avg = np.mean(acc, 0)
    m = (f >= f_lo) & (f <= f_hi)
    vf, vp = f[m], avg[m]
    pk, _ = find_peaks(vp, distance=5, prominence=np.max(vp) * 0.01)
    top = pk[np.argsort(vp[pk])[-n_freqs:]] if len(pk) >= n_freqs else pk
    return spread_freqs(sorted(vf[top].tolist()), n_freqs)


def spread_freqs(peaks, n):
    """Return n DISTINCT frequencies; fill the widest gaps with midpoints."""
    f = sorted(float(x) for x in peaks)
    if not f:
        return list(np.linspace(20, 170, n))
    while len(f) < n:
        gaps = [(f[i + 1] - f[i], i) for i in range(len(f) - 1)]
        if not gaps:
            f.append(f[-1] * 1.1)
            continue
        _, i = max(gaps)
        f.insert(i + 1, (f[i] + f[i + 1]) / 2.0)
    if len(f) > n:
        idx = np.linspace(0, len(f) - 1, n).round().astype(int)
        f = [f[i] for i in idx]
    return f


def make_morlet(kernel_size, freq, sigma, fs=FS):
    """Zero-mean, unit-energy real Morlet wavelet."""
    t = (torch.arange(kernel_size, dtype=torch.float32) - kernel_size // 2) / fs
    w = torch.exp(-(t ** 2) / (2 * sigma ** 2)) * torch.cos(2 * math.pi * freq * t)
    w = w - w.mean()
    return w / (w.norm() + 1e-8)


def morlet_bank(freqs, n_filters=32, ksize=256, sigma=0.010, fs=FS):
    fl = (list(freqs) * ((n_filters // max(len(freqs), 1)) + 1))[:n_filters]
    return torch.stack([make_morlet(ksize, f, sigma, fs) for f in fl])


# ============================================================================
# ablation grid: variants A-E
# ============================================================================
class Framework(nn.Module):
    """
    Switchable ablation model. Morlet affects INITIALISATION only, so
    variants A and B have identical parameter counts (clean 2x2 design).
    """

    def __init__(self, morlet=False, freq_cond=False, use_dfp=False,
                 morlet_freqs=None, d_model=32, d_state=16,
                 n_classes=N_CLASSES, n_bands=2, ksize=256, stride=4):
        super().__init__()
        self.freq_cond, self.use_dfp = freq_cond, use_dfp

        self.conv1 = nn.Conv1d(2, d_model, ksize, stride=stride, padding=ksize // 2 - 32)
        if morlet:
            if morlet_freqs is None:
                raise ValueError("morlet=True requires morlet_freqs (extract per fold)")
            w = morlet_bank(morlet_freqs, d_model, ksize).unsqueeze(1).repeat(1, 2, 1) / 2
            with torch.no_grad():
                self.conv1.weight.copy_(w)
        self.bn1 = nn.BatchNorm1d(d_model)
        self.conv2 = nn.Conv1d(d_model, d_model, 3, padding=1)
        self.bn2 = nn.BatchNorm1d(d_model)

        self.in_proj = nn.Linear(d_model, d_model)
        self.A_log = nn.Parameter(
            torch.log(torch.arange(1, d_state + 1, dtype=torch.float32)
                      .unsqueeze(0).repeat(d_model, 1)))
        self.delta_proj = nn.Linear(d_model, d_model)
        self.B_proj = nn.Linear(d_model, d_state, bias=False)
        self.C_proj = nn.Linear(d_model, d_state, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

        if freq_cond:
            self.W_d = nn.Sequential(nn.Linear(n_bands, 8), nn.ReLU(), nn.Linear(8, d_model))
            self.W_b = nn.Sequential(nn.Linear(n_bands, 8), nn.ReLU(), nn.Linear(8, d_state))

        feat_dim = d_model
        if use_dfp:
            self.branches = nn.ModuleList([
                nn.Sequential(nn.Conv1d(d_model, 32, 3, padding=d, dilation=d),
                              nn.BatchNorm1d(32), nn.GELU())
                for d in (1, 2, 4, 8)])
            self.fuse = nn.Sequential(nn.Conv1d(128, 32, 1), nn.BatchNorm1d(32), nn.GELU())
            feat_dim = d_model + 32

        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(feat_dim, n_classes)

    def forward(self, x, bandE=None):
        h = F.gelu(self.bn1(self.conv1(x)))[:, :, :240]
        h = F.gelu(self.bn2(self.conv2(h)))
        s = h.permute(0, 2, 1)
        u = self.in_proj(s)
        delta = F.softplus(self.delta_proj(u))
        B_all, C_all = self.B_proj(u), self.C_proj(u)
        if self.freq_cond:
            delta = delta * (1 + torch.sigmoid(self.W_d(bandE)))
            B_all = B_all * (1 + torch.sigmoid(self.W_b(bandE)))
        A = -torch.exp(self.A_log)
        y = ssm_scan(torch.exp(delta.unsqueeze(-1) * A),
                     delta.unsqueeze(-1) * B_all.unsqueeze(2),
                     u.unsqueeze(-1), C_all)
        y = self.norm(self.out_proj(y))
        feat = y.mean(1)
        if self.use_dfp:
            z = y.permute(0, 2, 1)
            z = self.fuse(torch.cat([b(z) for b in self.branches], 1)).mean(-1)
            feat = torch.cat([z, feat], 1)
        return self.fc(self.drop(feat))


ABLATION_GRID = {
    "A":     dict(morlet=False, freq_cond=False, use_dfp=False),
    "B":     dict(morlet=True,  freq_cond=False, use_dfp=False),
    "C":     dict(morlet=False, freq_cond=True,  use_dfp=False),
    "D":     dict(morlet=True,  freq_cond=True,  use_dfp=False),
    "E":     dict(morlet=True,  freq_cond=True,  use_dfp=True),
    "A_DFP": dict(morlet=False, freq_cond=False, use_dfp=True),
}


# ============================================================================
# parameterised, modality-separated Morlet front-end (variant F)
# ============================================================================
class MorletFrontEnd(nn.Module):
    """
    Filters remain Morlet wavelets throughout training; only centre frequency
    and width are trainable. Separate microphone and vibration branches, so
    output channels 0..n-1 are microphone and n..2n-1 vibration.
    """

    def __init__(self, n_per_mod=16, ksize=256, fs=FS, stride=4,
                 init_freqs=None, sigma_init=0.010, f_min=5.0, f_max=240.0):
        super().__init__()
        self.fs, self.stride, self.ksize = fs, stride, ksize
        self.f_min, self.f_max, self.n = f_min, f_max, n_per_mod
        if init_freqs is None:
            init_freqs = np.linspace(20, 170, n_per_mod)
        fl = spread_freqs(list(init_freqs), n_per_mod)
        f0 = torch.tensor(fl, dtype=torch.float32)
        self.freq_mic = nn.Parameter(f0.clone())
        self.freq_vib = nn.Parameter(f0.clone())
        self.lsig_mic = nn.Parameter(torch.full((n_per_mod,), float(np.log(sigma_init))))
        self.lsig_vib = nn.Parameter(torch.full((n_per_mod,), float(np.log(sigma_init))))
        self.register_buffer(
            "t", (torch.arange(ksize, dtype=torch.float32) - ksize // 2) / fs)

    def _kern(self, freq, lsig):
        f = freq.clamp(self.f_min, self.f_max).unsqueeze(1)
        s = lsig.exp().clamp(1e-4, 0.1).unsqueeze(1)
        t = self.t.unsqueeze(0)
        w = torch.exp(-(t ** 2) / (2 * s ** 2)) * torch.cos(2 * math.pi * f * t)
        w = w - w.mean(1, keepdim=True)
        return w / (w.norm(dim=1, keepdim=True) + 1e-8)

    def forward(self, x):
        p = self.ksize // 2
        mic = F.conv1d(x[:, 0:1], self._kern(self.freq_mic, self.lsig_mic).unsqueeze(1),
                       stride=self.stride, padding=p)
        vib = F.conv1d(x[:, 1:2], self._kern(self.freq_vib, self.lsig_vib).unsqueeze(1),
                       stride=self.stride, padding=p)
        return torch.cat([mic, vib], 1)

    def report(self):
        c = lambda p_: p_.detach().clamp(self.f_min, self.f_max).cpu().numpy()
        return dict(mic_freqs=np.sort(c(self.freq_mic)),
                    vib_freqs=np.sort(c(self.freq_vib)),
                    mic_sigma=self.lsig_mic.detach().exp().cpu().numpy(),
                    vib_sigma=self.lsig_vib.detach().exp().cpu().numpy())


class FrameworkF(Framework):
    """Variant F: wavelet-constrained, modality-separated front-end."""

    def __init__(self, init_freqs, freq_cond=True, use_dfp=False,
                 n_per_mod=16, ksize=256, sigma=0.010, **kw):
        super().__init__(morlet=False, freq_cond=freq_cond, use_dfp=use_dfp,
                         d_model=2 * n_per_mod, ksize=ksize, **kw)
        self.fe = MorletFrontEnd(n_per_mod=n_per_mod, ksize=ksize,
                                 init_freqs=init_freqs, sigma_init=sigma)
        self.conv2 = nn.Conv1d(2 * n_per_mod, 2 * n_per_mod, 3, padding=1, groups=2)

    def forward(self, x, bandE=None):
        h = F.gelu(self.bn1(self.fe(x)))[:, :, :240]
        h = F.gelu(self.bn2(self.conv2(h)))
        s = h.permute(0, 2, 1)
        u = self.in_proj(s)
        delta = F.softplus(self.delta_proj(u))
        B_all, C_all = self.B_proj(u), self.C_proj(u)
        if self.freq_cond:
            delta = delta * (1 + torch.sigmoid(self.W_d(bandE)))
            B_all = B_all * (1 + torch.sigmoid(self.W_b(bandE)))
        A = -torch.exp(self.A_log)
        y = ssm_scan(torch.exp(delta.unsqueeze(-1) * A),
                     delta.unsqueeze(-1) * B_all.unsqueeze(2),
                     u.unsqueeze(-1), C_all)
        y = self.norm(self.out_proj(y))
        feat = y.mean(1)
        if self.use_dfp:
            z = y.permute(0, 2, 1)
            z = self.fuse(torch.cat([b(z) for b in self.branches], 1)).mean(-1)
            feat = torch.cat([z, feat], 1)
        return self.fc(self.drop(feat))


# ============================================================================
# time / order fusion (notebook 03)
# ============================================================================
class SSMBranch(nn.Module):
    """conv front-end -> selective SSM -> mean-pooled feature."""

    def __init__(self, ksize, stride, d=32, n=16, use_dfp=False):
        super().__init__()
        self.use_dfp = use_dfp
        self.c1 = nn.Conv1d(2, d, ksize, stride=stride, padding=ksize // 2)
        self.b1 = nn.BatchNorm1d(d)
        self.c2 = nn.Conv1d(d, d, 3, padding=1)
        self.b2 = nn.BatchNorm1d(d)
        self.inp = nn.Linear(d, d)
        self.dp = nn.Linear(d, d)
        self.Bp = nn.Linear(d, n, bias=False)
        self.Cp = nn.Linear(d, n, bias=False)
        self.A_log = nn.Parameter(
            torch.log(torch.arange(1, n + 1, dtype=torch.float32).unsqueeze(0).repeat(d, 1)))
        self.op = nn.Linear(d, d)
        self.nm = nn.LayerNorm(d)
        self.out_dim = d
        if use_dfp:
            self.branches = nn.ModuleList([
                nn.Sequential(nn.Conv1d(d, 32, 3, padding=k, dilation=k),
                              nn.BatchNorm1d(32), nn.GELU()) for k in (1, 2, 4, 8)])
            self.fuse = nn.Sequential(nn.Conv1d(128, 32, 1), nn.BatchNorm1d(32), nn.GELU())
            self.out_dim = d + 32

    def forward(self, x):
        h = F.gelu(self.b1(self.c1(x)))[:, :, :240]
        h = F.gelu(self.b2(self.c2(h)))
        s = h.permute(0, 2, 1)
        u = self.inp(s)
        delta = F.softplus(self.dp(u))
        B_all, C_all = self.Bp(u), self.Cp(u)
        A = -torch.exp(self.A_log)
        y = ssm_scan(torch.exp(delta.unsqueeze(-1) * A),
                     delta.unsqueeze(-1) * B_all.unsqueeze(2),
                     u.unsqueeze(-1), C_all)
        y = self.nm(self.op(y))
        feat = y.mean(1)
        if self.use_dfp:
            z = y.permute(0, 2, 1)
            z = self.fuse(torch.cat([b(z) for b in self.branches], 1)).mean(-1)
            feat = torch.cat([z, feat], 1)
        return feat


class DualNet(nn.Module):
    """mode: 'time' | 'order' | 'fusion'. Order branch expects angle-resampled input."""

    def __init__(self, mode="fusion", n_classes=N_CLASSES, use_dfp=True,
                 time_ksize=256, time_stride=4, order_ksize=256, order_stride=2):
        super().__init__()
        self.mode = mode
        dim = 0
        if mode in ("time", "fusion"):
            self.tb = SSMBranch(time_ksize, time_stride, use_dfp=use_dfp)
            dim += self.tb.out_dim
        if mode in ("order", "fusion"):
            self.ob = SSMBranch(order_ksize, order_stride, use_dfp=use_dfp)
            dim += self.ob.out_dim
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(dim, n_classes)

    def forward(self, xt, xo):
        if self.mode == "time":
            f = self.tb(xt)
        elif self.mode == "order":
            f = self.ob(xo)
        else:
            f = torch.cat([self.tb(xt), self.ob(xo)], 1)
        return self.fc(self.drop(f))


# ============================================================================
# representative baselines (notebook 04)
# ============================================================================
class WDCNN(nn.Module):
    def __init__(self, n_classes=N_CLASSES):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv1d(2, 16, 64, stride=16, padding=24), nn.BatchNorm1d(16), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, 3, padding=1), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2))
        self.head = nn.Sequential(nn.Flatten(), nn.LazyLinear(100), nn.ReLU(),
                                  nn.Linear(100, n_classes))

    def forward(self, x):
        return self.head(self.f(x))


class _Res(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.c1 = nn.Conv1d(cin, cout, 7, stride=stride, padding=3)
        self.b1 = nn.BatchNorm1d(cout)
        self.c2 = nn.Conv1d(cout, cout, 7, padding=3)
        self.b2 = nn.BatchNorm1d(cout)
        self.sc = (nn.Sequential() if stride == 1 and cin == cout else
                   nn.Sequential(nn.Conv1d(cin, cout, 1, stride=stride), nn.BatchNorm1d(cout)))

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(y + self.sc(x))


class ResNet1D(nn.Module):
    def __init__(self, n_classes=N_CLASSES):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(2, 32, 15, stride=4, padding=7),
                                  nn.BatchNorm1d(32), nn.ReLU())
        self.blocks = nn.Sequential(_Res(32, 32), _Res(32, 64, 2), _Res(64, 128, 2))
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(),
                                  nn.Linear(128, n_classes))

    def forward(self, x):
        return self.head(self.blocks(self.stem(x)))


class TSTransformer(nn.Module):
    def __init__(self, n_classes=N_CLASSES, d=64, nhead=4, layers=2):
        super().__init__()
        self.patch = nn.Conv1d(2, d, 16, stride=8, padding=4)
        self.pos = nn.Parameter(torch.randn(1, 200, d) * 0.02)
        enc = nn.TransformerEncoderLayer(d, nhead, d * 2, 0.1, batch_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.fc = nn.Linear(d, n_classes)

    def forward(self, x):
        z = self.patch(x).permute(0, 2, 1)
        z = z + self.pos[:, :z.shape[1]]
        return self.fc(self.enc(z).mean(1))


class VanillaMamba1D(nn.Module):
    """Selective SSM with the ORIGINAL kernel-16 stem (receptive field ~3.2 ms)."""

    def __init__(self, n_classes=N_CLASSES, d=64, n=16, ksize=16, stride=8):
        super().__init__()
        self.stem = nn.Conv1d(2, d, ksize, stride=stride, padding=ksize // 2)
        self.inp = nn.Linear(d, d)
        self.dp = nn.Linear(d, d)
        self.Bp = nn.Linear(d, n, bias=False)
        self.Cp = nn.Linear(d, n, bias=False)
        self.A_log = nn.Parameter(
            torch.log(torch.arange(1, n + 1, dtype=torch.float32).unsqueeze(0).repeat(d, 1)))
        self.op = nn.Linear(d, d)
        self.nm = nn.LayerNorm(d)
        self.fc = nn.Linear(d, n_classes)

    def forward(self, x):
        s = self.stem(x).permute(0, 2, 1)
        u = self.inp(s)
        delta = F.softplus(self.dp(u))
        B_all, C_all = self.Bp(u), self.Cp(u)
        A = -torch.exp(self.A_log)
        y = ssm_scan(torch.exp(delta.unsqueeze(-1) * A),
                     delta.unsqueeze(-1) * B_all.unsqueeze(2),
                     u.unsqueeze(-1), C_all)
        return self.fc(self.nm(self.op(y)).mean(1))


class MambaRFMatched(VanillaMamba1D):
    """Mamba with the front-end receptive field matched to the diagnostic band."""

    def __init__(self, n_classes=N_CLASSES, **kw):
        super().__init__(n_classes=n_classes, ksize=256, stride=4, **kw)


class _Inception(nn.Module):
    def __init__(self, cin, nf=32, ks=(39, 19, 9)):
        super().__init__()
        self.bottle = nn.Conv1d(cin, nf, 1, bias=False) if cin > 1 else nn.Identity()
        cb = nf if cin > 1 else cin
        self.convs = nn.ModuleList([nn.Conv1d(cb, nf, k, padding=k // 2, bias=False)
                                    for k in ks])
        self.pool = nn.Sequential(nn.MaxPool1d(3, 1, 1), nn.Conv1d(cin, nf, 1, bias=False))
        self.bn = nn.BatchNorm1d(nf * (len(ks) + 1))

    def forward(self, x):
        b = self.bottle(x)
        return F.relu(self.bn(torch.cat([c(b) for c in self.convs] + [self.pool(x)], 1)))


class InceptionTime(nn.Module):
    def __init__(self, n_classes=N_CLASSES, nf=32, depth=6):
        super().__init__()
        chans, blocks, shorts = 2, [], []
        for d in range(depth):
            blocks.append(_Inception(chans, nf))
            chans = nf * 4
            if d % 3 == 2:
                shorts.append(nn.Sequential(nn.Conv1d(2 if d == 2 else chans, chans, 1),
                                            nn.BatchNorm1d(chans)))
        self.blocks = nn.ModuleList(blocks)
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(),
                                  nn.Linear(chans, n_classes))

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return self.head(x)


# --- sensor-modality fusion baselines (professor's point 12) -----------------
class _ModBranch(nn.Module):
    def __init__(self, d=32, ksize=256, stride=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, d, ksize, stride=stride, padding=ksize // 2),
            nn.BatchNorm1d(d), nn.GELU(),
            nn.Conv1d(d, d, 3, padding=1), nn.BatchNorm1d(d), nn.GELU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.out_dim = d

    def forward(self, x):
        return self.net(x)


class ModalityFusion(nn.Module):
    """mode: 'early' | 'late' | 'gated' — microphone/vibration sensor fusion."""

    def __init__(self, mode="early", n_classes=N_CLASSES, d=32):
        super().__init__()
        self.mode = mode
        if mode == "early":
            self.net = nn.Sequential(
                nn.Conv1d(2, d, 256, stride=4, padding=128), nn.BatchNorm1d(d), nn.GELU(),
                nn.Conv1d(d, d, 3, padding=1), nn.BatchNorm1d(d), nn.GELU(),
                nn.AdaptiveAvgPool1d(1), nn.Flatten())
            self.fc = nn.Linear(d, n_classes)
        else:
            self.mic, self.vib = _ModBranch(d), _ModBranch(d)
            if mode == "gated":
                self.gate = nn.Sequential(nn.Linear(2 * d, 2), nn.Softmax(-1))
                self.fc = nn.Linear(d, n_classes)
            else:
                self.fc = nn.Linear(2 * d, n_classes)

    def forward(self, x):
        if self.mode == "early":
            return self.fc(self.net(x))
        m, v = self.mic(x[:, 0:1]), self.vib(x[:, 1:2])
        if self.mode == "late":
            return self.fc(torch.cat([m, v], 1))
        g = self.gate(torch.cat([m, v], 1))
        return self.fc(g[:, 0:1] * m + g[:, 1:2] * v)

# --- TimesNet (simplified reimplementation) -------------------------------
class _TimesBlock(nn.Module):
    """Reshape the series by its dominant periods, apply 2D convolution, recombine."""
    def __init__(self, d_model=32, d_ff=64, k=3):
        super().__init__()
        self.k = k
        self.conv = nn.Sequential(
            nn.Conv2d(d_model, d_ff, 3, padding=1), nn.GELU(),
            nn.Conv2d(d_ff, d_model, 3, padding=1))

    def forward(self, x):                                  # (B, L, D)
        B, L, D = x.shape
        amp = torch.fft.rfft(x, dim=1).abs().mean(-1)       # (B, F)
        amp[:, 0] = 0.
        k = min(self.k, amp.shape[1] - 1)
        top = torch.topk(amp, k, dim=1).indices             # (B, k)
        weights = torch.softmax(torch.gather(amp, 1, top), dim=1)
        out = 0.
        for i in range(k):
            f = int(top[:, i].float().mean().clamp(min=1).item())
            period = max(2, min(L, L // f))
            pad = (period - L % period) % period
            z = F.pad(x, (0, 0, 0, pad))
            z = z.reshape(B, -1, period, D).permute(0, 3, 1, 2)   # (B, D, n, period)
            z = self.conv(z).permute(0, 2, 3, 1).reshape(B, -1, D)[:, :L]
            out = out + z * weights[:, i].view(B, 1, 1)
        return F.layer_norm(out + x, (D,))


class TimesNet(nn.Module):
    def __init__(self, n_classes=N_CLASSES, d_model=32, layers=2, ksize=16, stride=8):
        super().__init__()
        self.embed = nn.Conv1d(2, d_model, ksize, stride=stride, padding=ksize // 2)
        self.blocks = nn.ModuleList([_TimesBlock(d_model) for _ in range(layers)])
        self.fc = nn.Linear(d_model, n_classes)

    def forward(self, x):
        z = self.embed(x).permute(0, 2, 1)
        for b in self.blocks:
            z = b(z)
        return self.fc(z.mean(1))

    
# ============================================================================
# registry — every configuration has exactly one identifier
# ============================================================================
BASELINES = {
    "WDCNN": WDCNN,
    "RESNET1D": ResNet1D,
    "TRANSFORMER": TSTransformer,
    "MAMBA_VANILLA": VanillaMamba1D,
    "MAMBA_RFMATCHED": MambaRFMatched,
    "INCEPTIONTIME": InceptionTime,
    "MODFUSE_EARLY": lambda: ModalityFusion("early"),
    "MODFUSE_LATE": lambda: ModalityFusion("late"),
    "MODFUSE_GATED": lambda: ModalityFusion("gated"),
    "TIMESNET": TimesNet,
}


def count_params(model_fn):
    m = model_fn()
    return (sum(p.numel() for p in m.parameters()),
            sum(p.numel() for p in m.parameters() if p.requires_grad))