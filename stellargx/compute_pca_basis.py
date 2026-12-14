"""Fit a fixed PCA lift/project basis for NODEPropagator/HNODEPropagator's
pca_lift_path option (see _LiftProject in gx_vit.py).

Loads a completed checkpoint's frozen encoder, runs StellarFormer.encode()
(patch_embed -> spatial_encoder -> temporal_encoder -> geometry conditioning)
over real training batches with no_grad, pools z flattened the same way the
propagators already do ((B, N, E) -> (B*N, E), one sample per spatial token
per frame, across all batches — a single shared basis, consistent with the
propagators' own weight-sharing across tokens), and computes mean + top-k
principal components via SVD. Geometry conditioning is applied unconditionally
inside encode() before it returns (see gx_vit.py's encode() docstring), so
whatever the checkpoint's own use_geometry_conditioning setting was, the
collected z already reflects it — no separate flag needed here.

Data and model architecture are both read from the checkpoint's own saved
config.yaml (logs/gx-vit/<EXPID>/config.yaml) rather than re-specified here,
so there's no risk of the fitting run silently drifting from the checkpoint's
actual training config (see LitGXViT's `weights_path` loading pattern, which
this script's model-loading mirrors).

Usage:
  PYTHONPATH=$PWD python -u stellargx/compute_pca_basis.py \
      --ckpt-dir logs/gx-vit/exp-propagator-none-gap0-geoT-5503409 \
      --out pca_basis-none-gap0-geoT.pt \
      --num-batches 200 --top-k 128
"""

import argparse
import os
import sys

import torch
import yaml


from stellargx.gx_vit import GXDataModule, LitGXViT  # noqa: E402


def _load_model_only(ckpt_dir: str, device: torch.device, ckpt_file: str = "last.ckpt") -> LitGXViT:
    """Mirrors LitGXViT's own weights_path loading (gx_vit.py): build the
    architecture from the run's saved config.yaml, then load .model's weights
    directly from the checkpoint file — sidesteps needing the optimizer/
    lr_scheduler callables (stored as jsonargparse class_path dicts in
    config.yaml, not constructible via plain **kwargs) since this script
    never trains. ckpt_file names the file under <ckpt_dir>/checkpoints
    (e.g. best_stats.ckpt from the stats-checkpoint callback)."""
    with open(os.path.join(ckpt_dir, "config.yaml")) as f:
        cfg = yaml.safe_load(f)
    model_cfg = dict(cfg["model"])
    model_cfg.pop("optimizer", None)
    model_cfg.pop("lr_scheduler", None)
    # a finished run: its warm start (weights_path, e.g. aes-S / L / XL3 from aes-XS2, a path relative to the training worktree)
    # would only be overwritten by the strict load of ckpt_file below, and does not exist outside that worktree (-ae2 2026-10-23)
    model_cfg["weights_path"] = None
    model_cfg["init_encoder_decoder_from"] = None

    lit = LitGXViT(**model_cfg)

    ckpt_path = os.path.join(ckpt_dir, "checkpoints", ckpt_file)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt.get("state_dict", ckpt)
    model_state = {
        k[len("model.") :]: v for k, v in state.items() if k.startswith("model.")
    }
    missing, unexpected = lit.model.load_state_dict(model_state, strict=True)
    if missing:
        raise RuntimeError(f"Missing keys loading {ckpt_path}: {missing}")
    if unexpected:
        raise RuntimeError(f"Unexpected keys loading {ckpt_path}: {unexpected}")
    print(f"Loaded encoder/decoder weights from {ckpt_path}")

    lit.eval()
    return lit.to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--ckpt-dir",
        required=True,
        help="logs/gx-vit/<EXPID> — reads config.yaml and checkpoints/last.ckpt from here",
    )
    ap.add_argument("--out", required=True, help="output .pt path")
    ap.add_argument(
        "--num-batches", type=int, default=200, help="train batches to sample z from"
    )
    ap.add_argument(
        "--top-k",
        type=int,
        default=128,
        help="PCA components to keep (largest hnode_dim you might ever slice to; "
        "components are nested/ordered so smaller hnode_dim just uses a prefix)",
    )
    ap.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = ap.parse_args()

    device = torch.device(args.device)
    lit = _load_model_only(args.ckpt_dir, device)
    model = lit.model

    with open(os.path.join(args.ckpt_dir, "config.yaml")) as f:
        cfg = yaml.safe_load(f)
    data_cfg = dict(cfg["data"])
    # The checkpoint's saved config.yaml has use_ddstore=true (needed for its
    # original multi-node training job); reused verbatim here it makes
    # GXDataModule wrap the dataset in the DDStore-backed loader on a single
    # GPU — catastrophically slow single-rank preload of the whole dataset
    # instead of a plain DataLoader. Force it off, matching job-predict.sh (not included in this repository)'s
    # own convention (--data.use_ddstore=false) for single-GPU eval/inference.
    data_cfg["use_ddstore"] = False

    dm = GXDataModule(**data_cfg)
    dm.prepare_data()
    dm.setup("fit")
    loader = dm.train_dataloader()

    zs = []
    n_seen = 0
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if i >= args.num_batches:
                break
            x_in, y_tgt, meta = batch
            x_in = x_in.to(device)
            geo = lit._geo_from_meta(meta, x_in)
            if geo is not None:
                geo = geo.to(device)
            z, _grid_shape, _orig_shape = model.encode(x_in, geo=geo)
            B, N, E = z.shape
            zs.append(z.reshape(B * N, E).cpu())
            n_seen += B * N
            if (i + 1) % 20 == 0:
                print(f"  batch {i + 1}/{args.num_batches}, samples so far: {n_seen}")

    Z = torch.cat(zs, dim=0).double()
    print(f"Collected Z: {tuple(Z.shape)}")

    mean = Z.mean(dim=0)
    Zc = Z - mean
    # Economy SVD is cheap at this scale (num_samples up to ~1e5, E=512).
    _U, S, Vh = torch.linalg.svd(Zc, full_matrices=False)
    k = min(args.top_k, Vh.shape[0])
    components = Vh[:k].float()  # (k, E) — rows are orthonormal principal directions
    mean = mean.float()

    explained = (S[:k] ** 2).sum() / (S**2).sum()
    print(f"Kept top {k} components, explained variance ratio: {explained.item():.4f}")

    torch.save({"mean": mean, "components": components}, args.out)
    print(f"Saved PCA basis to {args.out}")


if __name__ == "__main__":
    main()
