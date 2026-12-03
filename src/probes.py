"""Supervised attack components trained on the labeled reference files. Every input is derived from the TARGET
model (rule 2.5.d): pooled hidden states and token-statistic scalars produced by lmx.LMX.

  linear_probe_oof   StandardScaler + PCA + logistic regression on one depth's pooled hidden state
  mlp_probe_oof      SERSEM/LUMIA-style MLP on concatenated pooled hidden states (GPU if available)
  fit_stacker        sklearn HistGradientBoosting over [scalars, probe scores, (kNN features)]
Reference rows always get out-of-fold scores, test rows get scores from models fit on all reference rows
(or the fold average), so the stacker never sees in-sample probe scores.
"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler


def linear_probe_oof(Xr, yr, Xt, strat, C=0.05, n_pca=256, seed=0):
    Xr = np.nan_to_num(np.asarray(Xr, np.float32)); Xt = np.nan_to_num(np.asarray(Xt, np.float32))
    sc = StandardScaler().fit(Xr); Zr = sc.transform(Xr); Zt = sc.transform(Xt)
    pca = PCA(max(2, min(n_pca, Zr.shape[1], len(yr) // 8)), random_state=seed, svd_solver="randomized").fit(Zr)
    Zr = pca.transform(Zr); Zt = pca.transform(Zt)
    oof = np.zeros(len(yr))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(Zr, strat):
        oof[b] = LogisticRegression(C=C, max_iter=3000).fit(Zr[a], yr[a]).decision_function(Zr[b])
    return oof, LogisticRegression(C=C, max_iter=3000).fit(Zr, yr).decision_function(Zt)


def _chunked_mean_std(X, rows, chunk=4096):
    """Mean / std over X[rows] without materializing an fp32 copy of the whole selection."""
    import torch
    s = torch.zeros(X.shape[1], dtype=torch.float64, device=X.device); s2 = torch.zeros_like(s)
    for i in range(0, len(rows), chunk):
        xb = X[torch.as_tensor(rows[i:i + chunk], device=X.device)].double()
        s += xb.sum(0); s2 += (xb * xb).sum(0)
    n = len(rows); mu = s / n; var = (s2 / n - mu * mu).clamp(min=0) * n / max(1, n - 1)
    return mu.float(), var.sqrt().float() + 1e-4


def mlp_probe_oof(Xr, yr, Xt, strat, hidden=512, epochs=12, drop=0.3, wd=0.05, seeds=(0, 1, 2), n_folds=5, log=print):
    """MLP probe, averaged over seeds (each seed uses its own fold split). Inputs kept in fp16 on GPU."""
    import torch, torch.nn as nn
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    dt = np.float16 if dev.type == "cuda" else np.float32
    def to_dev(X):      # no extra host copies when X is already fp16 (inputs can be several GB); nan/inf fixed in place
        X = np.asarray(X)
        X = X if X.dtype == dt else X.astype(dt)
        np.nan_to_num(X, copy=False)
        return torch.from_numpy(X).to(dev)
    XR = to_dev(Xr); XT = to_dev(Xt)
    del Xr, Xt
    yr = np.asarray(yr).astype(int); Y = torch.tensor(yr, dtype=torch.float32, device=dev)
    oof = np.zeros(len(yr)); pt = np.zeros(XT.shape[0])
    rows = lambda X, idx: torch.cat([X[torch.as_tensor(idx[s:s + 4096], device=dev)] for s in range(0, len(idx), 4096)])
    for seed in seeds:
        for k, (a, b) in enumerate(StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(np.zeros(len(yr)), strat)):
            torch.manual_seed(seed * 100 + k); rng = np.random.RandomState(seed * 100 + k)
            mu, sd = _chunked_mean_std(XR, a)
            net = nn.Sequential(nn.Dropout(0.1), nn.Linear(XR.shape[1], hidden), nn.GELU(), nn.Dropout(drop), nn.Linear(hidden, 1)).to(dev)
            opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=wd)
            perm = rng.permutation(a); n_in = int(0.9 * len(perm)); ia, ie = perm[:n_in], perm[n_in:]
            bs = 512; sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=epochs * (len(ia) // bs + 1))
            f = lambda X: net((X.float() - mu) / sd).squeeze(-1)
            best, state = -1.0, None
            for ep in range(epochs):
                net.train(); pe = torch.from_numpy(rng.permutation(ia)).to(dev)
                for s in range(0, len(pe), bs):
                    bi = pe[s:s + bs]
                    loss = nn.functional.binary_cross_entropy_with_logits(f(XR[bi]), Y[bi])
                    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
                net.eval()
                with torch.no_grad():
                    pe_ = torch.cat([f(XR[torch.as_tensor(ie[s:s + 4096], device=dev)]) for s in range(0, len(ie), 4096)]).cpu().numpy()
                auc = roc_auc_score(yr[ie], pe_) if len(np.unique(yr[ie])) > 1 else 0.5
                if auc > best: best, state = auc, {kk: v.clone() for kk, v in net.state_dict().items()}
            net.load_state_dict(state); net.eval()
            with torch.no_grad():
                oof[b] += torch.cat([f(XR[torch.as_tensor(b[s:s + 4096], device=dev)]) for s in range(0, len(b), 4096)]).cpu().numpy() / len(seeds)
                pt += torch.cat([f(XT[s:s + 4096]) for s in range(0, XT.shape[0], 4096)]).cpu().numpy() / (n_folds * len(seeds))
        log(f"  mlp probe seed {seed} done")
    del XR, XT
    if dev.type == "cuda": torch.cuda.empty_cache()
    return oof, pt


def _hgb(seed):
    return HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0,
                                          max_iter=3000, early_stopping=True, validation_fraction=0.1, n_iter_no_change=60,
                                          random_state=seed)


def fit_stacker(X, y, Xt, strat, seeds=(0, 1, 2), log=print):
    """Returns (oof scores for diagnostics, test probabilities averaged over seeds)."""
    X = np.asarray(X, np.float64); Xt = np.asarray(Xt, np.float64); y = np.asarray(y).astype(int)
    oof = np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=1).split(X, strat):
        oof[b] = _hgb(0).fit(X[a], y[a]).predict_proba(X[b])[:, 1]
    pt = np.mean([_hgb(s).fit(X, y).predict_proba(Xt)[:, 1] for s in seeds], 0)
    return oof, pt


def tpr_at_fpr(y, s, fpr=0.01):
    y = np.asarray(y); s = np.asarray(s)
    thr = np.quantile(s[y == 0], 1 - fpr)
    return float((s[y == 1] > thr).mean())
