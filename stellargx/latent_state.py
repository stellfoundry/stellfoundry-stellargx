"""Latent state of the probabilistic pipeline (PROB-PLAN.md section 2.1).

The frozen bottleneck autoencoder gives, per frame, u in R^256 (the frame normalized by its own
per-species RMS) and the per-species RMS scale (amplitude). The rolled state is

    s = [ diag(1/sigma_pc) V (u - u_bar) ,  (log scale - l_bar) / sigma_l ]   in R^(n_pc + Nsp)

with V the leading principal directions of the TRAIN-block u of the run (16 PCs hold 99.9% of
run ONE's latent variance), sigma_pc their stds, l_bar the mean log scale and sigma_l the
WITHIN-run std of the log scale (not the cross-run std: on ONE it is ~0.11 vs 1.1 across runs,
and the amplitude dynamics would otherwise weigh ~1% of any loss).

A `pca` dict (numpy, saved in every checkpoint and in latent_step/<run>-state/pca.pt) carries
u_bar, V, sigma_pc, l_bar, sigma_l, sigma_inc (per-dimension RMS of the true one-step increment
of s), n_pc and nsp. `StateMap` is its torch counterpart.
"""

import numpy as np
import torch

PCA_KEYS = ("u_bar", "V", "sigma_pc", "l_bar", "sigma_l", "sigma_inc")


def one_split(truth_npz):
    """Split name ('train' / 'val' / 'test') of every frame of the run from long_rollout's truth.npz
    (the run's OWN block split; the probe's `split` column is the C3XS block split and puts run
    ONE's val/test blocks into training)."""
    T = np.load(truth_npz)
    return np.asarray(T["split"]).astype(str), np.asarray(T["t"], np.float64)


def fit_pca(u_train, ls_train, n_pc=16, within_run_ids=None):
    """PCA of the train-block u and the log-scale normalizer.

    u_train (N, 256), ls_train (N, Nsp) = log per-species scale of the same frames.
    within_run_ids (N,) optional: run id per frame; sigma_l is then the pooled within-run std.
    """
    u_train = np.asarray(u_train, np.float64)
    ls_train = np.asarray(ls_train, np.float64)
    u_bar = u_train.mean(0)
    _, s, Vt = np.linalg.svd(u_train - u_bar, full_matrices=False)
    V = Vt[:n_pc]
    sigma_pc = s[:n_pc] / np.sqrt(len(u_train))
    energy = float((s[:n_pc] ** 2).sum() / (s ** 2).sum())
    if within_run_ids is None:
        l_bar = ls_train.mean(0)
        sigma_l = ls_train.std(0) + 1e-6
    else:
        ids = np.asarray(within_run_ids)
        l_bar = ls_train.mean(0)
        var = np.zeros(ls_train.shape[1])
        n = 0
        for r in np.unique(ids):
            m = ids == r
            if m.sum() > 1:
                var += ls_train[m].var(0) * m.sum()
                n += int(m.sum())
        sigma_l = np.sqrt(var / max(n, 1)) + 1e-6
    return dict(u_bar=u_bar.astype(np.float32), V=V.astype(np.float32), sigma_pc=sigma_pc.astype(np.float32),
                l_bar=l_bar.astype(np.float32), sigma_l=sigma_l.astype(np.float32), n_pc=int(n_pc),
                nsp=int(ls_train.shape[1]), pc_energy=energy, sigma_inc=None)


def to_state_np(u, ls, pca):
    c = ((np.asarray(u, np.float64) - pca["u_bar"]) @ pca["V"].T) / pca["sigma_pc"]
    l = (np.asarray(ls, np.float64) - pca["l_bar"]) / pca["sigma_l"]
    return np.concatenate([c, l], axis=-1).astype(np.float32)


def from_state_np(s, pca):
    n = pca["n_pc"]
    s = np.asarray(s, np.float64)
    u = (s[..., :n] * pca["sigma_pc"]) @ pca["V"] + pca["u_bar"]
    ls = s[..., n:] * pca["sigma_l"] + pca["l_bar"]
    return u.astype(np.float32), ls.astype(np.float32)


def set_sigma_inc(pca, s_consecutive, valid=None):
    """sigma_inc (dim,): RMS of s[t+1] - s[t] over consecutive train frames.
    valid (T-1,) optional mask of pairs that are consecutive in time and in the same split segment."""
    d = np.diff(np.asarray(s_consecutive, np.float64), axis=0)
    if valid is not None:
        d = d[np.asarray(valid, bool)]
    pca["sigma_inc"] = np.sqrt((d ** 2).mean(0)).astype(np.float32) + 1e-8
    return pca


class StateMap:
    """Torch version of to_state / from_state on a device."""

    def __init__(self, pca, device="cpu", dtype=torch.float32):
        self.n_pc = int(pca["n_pc"])
        self.nsp = int(pca["nsp"])
        self.dim = self.n_pc + self.nsp
        t = lambda k: torch.as_tensor(np.asarray(pca[k]), dtype=dtype, device=device)  # noqa: E731
        self.u_bar, self.V, self.sigma_pc, self.l_bar, self.sigma_l = (t(k) for k in PCA_KEYS[:5])
        self.sigma_inc = t("sigma_inc") if pca.get("sigma_inc") is not None else None

    def to_state(self, u, ls):
        c = ((u - self.u_bar) @ self.V.T) / self.sigma_pc
        return torch.cat([c, (ls - self.l_bar) / self.sigma_l], dim=-1)

    def from_state(self, s):
        u = (s[..., : self.n_pc] * self.sigma_pc) @ self.V + self.u_bar
        ls = s[..., self.n_pc :] * self.sigma_l + self.l_bar
        return u, ls


def pca_to_torch_dict(pca):
    """numpy pca dict -> plain dict of tensors/ints for torch.save."""
    out = {}
    for k, v in pca.items():
        out[k] = torch.as_tensor(np.asarray(v)) if isinstance(v, np.ndarray) else v
    return out


def pca_from_torch_dict(d):
    out = {}
    for k, v in d.items():
        out[k] = v.cpu().numpy() if torch.is_tensor(v) else v
    return out
