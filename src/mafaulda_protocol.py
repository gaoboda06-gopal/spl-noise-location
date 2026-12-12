
"""
mafaulda_protocol.py — data protocol for the MAFAULDA confirmatory phase.

Mirrors protocol.py so that models.py transfers unchanged. Differences from the
engine pipeline, all fixed by the pre-registration:
  * sampling rate 5120 Hz (51.2 kHz decimated by 10) — tachometer-verified
  * primary endpoint: imbalance severity, 7 grades (amendment A2)
  * window stride 2048, so windows do not overlap (amendment A1)
  * the tachometer is NOT a model input: it is used only for H5 validation and
    the ORDER-TACH benchmark
"""
import os, copy
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from scipy.signal import butter, sosfiltfilt
from sklearn.metrics import f1_score

DATA_PATH = os.environ.get("MAFAULDA_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
PRED_DIR  = os.path.join(DATA_PATH, "predictions")
CKPT_DIR  = os.path.join(DATA_PATH, "checkpoints")
os.makedirs(PRED_DIR, exist_ok=True); os.makedirs(CKPT_DIR, exist_ok=True)

FS = 5120                 # decimated rate — NOT 5000
N_FRAMES, N_FOLDS, N_CLASSES = 240, 3, 7
CH_MIC, CH_VIB = 0, 1

LR, WEIGHT_DECAY, EPOCHS, BATCH_SIZE, GRAD_CLIP = 1e-3, 1e-4, 60, 64, 1.0
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_X   = np.load(os.path.join(DATA_PATH, "X_cleaned_maf.npy"))
_REC = np.load(os.path.join(DATA_PATH, "rec_maf.npy"))
SPEED_WIN = np.load(os.path.join(DATA_PATH, "speed_tach_maf.npy"))
_LAB = pd.read_csv(os.path.join(DATA_PATH, "imbalance_labels.csv")).set_index("rec_id")

_keep = np.isin(_REC, _LAB.index.values)          # imbalance windows only
X_CLEAN = _X[_keep]
REC_ALL = _REC[_keep]
Y_ALL   = _LAB.loc[REC_ALL, "label"].values.astype(np.int64)
SPEED   = SPEED_WIN[_keep]

_fz = np.load(os.path.join(DATA_PATH, "folds_imbalance.npz"))
FOLDS = [dict(fold=k, train_recs=_fz[f"fold{k}_train"], val_recs=_fz[f"fold{k}_val"],
              test_recs=_fz[f"fold{k}_test"]) for k in range(N_FOLDS)]
for f in FOLDS:
    for s in ("train", "val", "test"):
        f[f"{s}_idx"] = np.where(np.isin(REC_ALL, f[f"{s}_recs"]))[0]

def describe_protocol():
    print(f"windows {X_CLEAN.shape} | recordings {len(np.unique(REC_ALL))} "
          f"| classes {N_CLASSES} | fs {FS} Hz | device {DEVICE}")
    for f in FOLDS:
        print(f"  fold {f['fold']}: train {len(f['train_recs']):3d} recs / "
              f"{len(f['train_idx']):5d} win | val {len(f['val_recs']):2d} / "
              f"{len(f['val_idx']):4d} | test {len(f['test_recs']):3d} / {len(f['test_idx']):5d}")
    t = np.concatenate([f["test_recs"] for f in FOLDS])
    assert len(t) == len(np.unique(t)) == len(np.unique(REC_ALL))
    print("  check: every recording tested exactly once -> OK")

def _mad_params(v):
    m = np.median(v); return m, 1.4826 * np.median(np.abs(v - m))

def _band_energy(X, bands):
    out = []
    for ch, lo, hi in bands.values():
        sos = butter(4, [lo/(FS/2), hi/(FS/2)], btype="band", output="sos")
        p = sosfiltfilt(sos, X[:, ch, :], axis=-1) ** 2
        p = F.adaptive_avg_pool1d(torch.tensor(p.copy(), dtype=torch.float32).unsqueeze(1),
                                  N_FRAMES).squeeze(1).numpy()
        out.append(np.log1p(p))
    return np.stack(out, -1)

def fold_bands(fold):
    """Band edges from this fold's TRAINING shaft speeds only (pre-registration 4.6).
       Order 1 = imbalance excitation, order 2 = misalignment; margins cover the spread."""
    s = SPEED[FOLDS[fold]["train_idx"]]
    lo, hi = float(np.percentile(s, 2)), float(np.percentile(s, 98))
    return {"order1_vib": (CH_VIB, max(5.0, 0.8*lo), min(FS/2 - 1, 1.3*hi)),
            "order2_mic": (CH_MIC, max(5.0, 1.6*lo), min(FS/2 - 1, 2.6*hi))}

_CACHE = {}
def get_fold_data(fold):
    if fold in _CACHE: return _CACHE[fold]
    tr = FOLDS[fold]["train_idx"]
    Xn, mad = np.empty_like(X_CLEAN), {}
    for ch in (CH_MIC, CH_VIB):
        med, sc = _mad_params(X_CLEAN[tr, ch, :].ravel())
        sc = sc if sc > 1e-12 else 1.0
        Xn[:, ch, :] = (X_CLEAN[:, ch, :] - med) / sc
        mad[ch] = (float(med), float(sc))
    Xn = Xn.astype(np.float32)
    E_raw = _band_energy(Xn, fold_bands(fold))
    mu = E_raw[tr].reshape(-1, E_raw.shape[-1]).mean(0)
    sd = E_raw[tr].reshape(-1, E_raw.shape[-1]).std(0) + 1e-8
    cnt = np.bincount(Y_ALL[tr], minlength=N_CLASSES).astype(float)
    w = cnt.sum() / (N_CLASSES * np.maximum(cnt, 1))
    out = dict(X=Xn, E=((E_raw-mu)/sd).astype(np.float32), y=Y_ALL, rec=REC_ALL,
               fold=FOLDS[fold], class_weights=(w/w.mean()).astype(np.float32),
               mad_params=mad, desc_mu=mu, desc_sd=sd)
    _CACHE[fold] = out
    return out

def make_loaders(fold, batch_size=BATCH_SIZE, seed=42):
    d = get_fold_data(fold); f = d["fold"]
    def mk(idx, sh):
        i = np.array(idx)
        ds = TensorDataset(torch.tensor(d["X"][i]), torch.tensor(d["E"][i]),
                           torch.tensor(d["y"][i], dtype=torch.long),
                           torch.tensor(d["rec"][i], dtype=torch.long))
        return DataLoader(ds, batch_size=batch_size, shuffle=sh,
                          generator=torch.Generator().manual_seed(seed) if sh else None)
    return mk(f["train_idx"], True), mk(f["val_idx"], False), mk(f["test_idx"], False)

@torch.no_grad()
def evaluate(model, loader, needs_bandE=True):
    model.eval(); P_, Y, R, PR = [], [], [], []
    for b in loader:
        X, E, y, rec = b[0], b[1], b[-2], b[-1]
        out = model(X.to(DEVICE), E.to(DEVICE)) if needs_bandE else model(X.to(DEVICE))
        pr = torch.softmax(out, 1)
        P_.append(pr.argmax(1).cpu().numpy()); PR.append(pr.cpu().numpy())
        Y.append(y.numpy()); R.append(rec.numpy())
    P_, Y, R, PR = map(np.concatenate, (P_, Y, R, PR))
    return ((P_ == Y).mean()*100,
            f1_score(Y, P_, average="macro", zero_division=0)*100, Y, P_, R, PR)

def save_predictions(model_id, fold, seed, rec_ids, y_true, y_pred, probs=None):
    df = pd.DataFrame(dict(model_id=model_id, fold=fold, seed=seed,
                           recording_id=rec_ids, y_true=y_true, y_pred=y_pred))
    if probs is not None:
        for c in range(probs.shape[1]): df[f"p{c}"] = probs[:, c]
    p = os.path.join(PRED_DIR, f"{model_id}_fold{fold}_seed{seed}.csv")
    df.to_csv(p, index=False); return p

def load_all_predictions():
    fs = [f for f in os.listdir(PRED_DIR) if f.endswith(".csv")]
    if not fs: raise FileNotFoundError(PRED_DIR)
    return pd.concat([pd.read_csv(os.path.join(PRED_DIR, f)) for f in fs], ignore_index=True)

def train_and_evaluate(model_fn, model_id, fold, seed=42, epochs=EPOCHS, lr=LR,
                       needs_bandE=True, save=True, verbose=False):
    torch.manual_seed(seed); np.random.seed(seed)
    d = get_fold_data(fold); tr, va, te = make_loaders(fold, seed=seed)
    crit = nn.CrossEntropyLoss(weight=torch.tensor(d["class_weights"], device=DEVICE))
    m = model_fn().to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best, bw = -1.0, None
    for ep in range(epochs):
        m.train()
        for b in tr:
            X, E, y = b[0].to(DEVICE), b[1].to(DEVICE), b[-2].to(DEVICE)
            opt.zero_grad()
            crit(m(X, E) if needs_bandE else m(X), y).backward()
            nn.utils.clip_grad_norm_(m.parameters(), GRAD_CLIP); opt.step()
        sch.step()
        _, vf1, _, _, _, _ = evaluate(m, va, needs_bandE)
        if vf1 > best: best, bw = vf1, copy.deepcopy(m.state_dict())
        if verbose and (ep+1) % 10 == 0: print(f"    ep {ep+1:3d} | val F1 {vf1:5.2f}")
    m.load_state_dict(bw)
    if save: torch.save(bw, os.path.join(CKPT_DIR, f"{model_id}_fold{fold}_seed{seed}.pth"))
    ta, tf1, yt, yp, ri, pr = evaluate(m, te, needs_bandE)
    tra, trf1, _, _, _, _ = evaluate(m, tr, needs_bandE)
    if save: save_predictions(model_id, fold, seed, ri, yt, yp, pr)
    return dict(model_id=model_id, fold=fold, seed=seed, val_f1=best,
                test_acc=ta, test_f1=tf1, train_acc=tra, train_f1=trf1, gap=tra-ta,
                n_params=sum(p.numel() for p in m.parameters()),
                n_trainable=sum(p.numel() for p in m.parameters() if p.requires_grad),
                model=m)
