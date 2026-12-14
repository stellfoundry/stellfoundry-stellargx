#!/usr/bin/env python3
"""Cumulative explained variance of the PCA of the d512 encoder outputs, the fit behind the stepper's state (paper Sec. 2: 32
components hold 99.3% of the variance). Reads the state directory written by stellargx/prep_one_latent.py (states.npz: u = the AE
latent per frame, 512 wide; pca.pt: the stored 32-component basis). Repeats the fit of stellargx/latent_state.fit_pca (SVD of the
train frames about their mean) and the energy line of stellargx/prep_one_latent.py (about pca.u_bar), over all 512 components, checks
that the stored basis is the leading subspace, and writes the full eigenbasis (--basis) for reproduce/analysis/pca_trunc_mirror.py.
Relative paths are in the work directory (reproduce/paths.py).
    python -m reproduce.analysis.pca_spectrum [--state latent_step/ae2-d512-state] [--out docs/ae3-gates/pca/d512-pca-spectrum]
        # -> .md, .csv (k, cumulative variance)
"""
import argparse, os
import numpy as np
import torch

from reproduce import paths

A = "latent_step/ae2-d512-state"
KS = (4, 8, 16, 32, 64, 128, 256, 512)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state", default=A); ap.add_argument("--out", default="docs/ae3-gates/pca/d512-pca-spectrum")
    ap.add_argument("--basis", default="latent_step/ae3-d512-pca-full/basis.npz", help="full eigenbasis (u_bar, E rows = components, ev) for the truncation test")
    a = ap.parse_args()
    paths.chdir_work()
    p = torch.load(f"{a.state}/pca.pt", map_location="cpu", weights_only=False)
    z = np.load(f"{a.state}/states.npz")
    split, stage = z["split"], z["stage"]
    tr = np.where(split == "train")[0]
    u = z["u"][tr].astype(np.float64)
    W = u.shape[1]
    ub, mt = p["u_bar"].numpy().astype(np.float64), u.mean(0)
    L = [f"### PCA explained variance of the d512 encoder outputs (stepper state basis)", "",
         f"State `{a.state}` (-ae2, read-only): {len(split)} frames of {len(z['run_path'])} training runs, {len(tr)} train-split frames "
         f"({int((stage[tr] == 4).sum())} in stage 4); latent width {W}; the stepper keeps n_pc = {int(p['n_pc'])} components "
         f"(+ 2 log-amplitude coordinates = {int(p['n_pc']) + 2}-dim state). Stored pc_energy {float(p['pc_energy']):.4f}.", "",
         "| centre | " + " | ".join(f"k={k}" for k in KS if k <= W) + " |", "|---|" + "---|" * len([k for k in KS if k <= W])]
    rows = {}
    for name, c in (("train mean (fit_pca)", mt), ("pca.u_bar (stored)", ub)):
        X = u - c
        ev = np.linalg.eigvalsh(X.T @ X)[::-1]
        cum = np.cumsum(ev) / ev.sum()
        rows[name] = cum
        L.append(f"| {name} | " + " | ".join(f"{cum[k - 1]:.4f}" for k in KS if k <= W) + " |")
    X = u - mt
    w, Eall = np.linalg.eigh(X.T @ X)
    Eall, w = Eall[:, ::-1], w[::-1]
    os.makedirs(os.path.dirname(a.basis), exist_ok=True)
    np.savez(a.basis, u_bar=mt, E=Eall.T, ev=w)
    E = Eall[:, :int(p["n_pc"])]
    V = p["V"].numpy().astype(np.float64)
    ov = float(np.linalg.norm(V @ E) ** 2 / V.shape[0])
    en = float((((u - ub) @ V.T) ** 2).sum() / ((u - ub) ** 2).sum())
    cum = rows["train mean (fit_pca)"]
    k99 = int(np.searchsorted(cum, 0.99) + 1); k999 = int(np.searchsorted(cum, 0.999) + 1)
    L += ["", f"|stored u_bar - train mean| / |train mean| = {np.linalg.norm(ub - mt) / np.linalg.norm(mt):.2e}. Subspace overlap of the "
          f"stored basis V with the leading {V.shape[0]} eigenvectors: {ov:.5f} (1 = identical). Variance captured by the stored V "
          f"about u_bar: {en:.4f}. Components for 99% / 99.9%: {k99} / {k999}."]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    open(a.out + ".md", "w").write("\n".join(L) + "\n")
    np.savetxt(a.out + ".csv", np.c_[np.arange(1, W + 1), cum], fmt=["%d", "%.6f"], delimiter=",", header="k,cumulative_explained_variance", comments="")
    print("\n".join(L))


if __name__ == "__main__":
    main()
