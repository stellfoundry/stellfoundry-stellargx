import collections
import hashlib
import json
import logging
import math
import os
import time
import re
import sys
from typing import List, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.utils.data import Dataset, DataLoader, random_split
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import ShardingStrategy
import lightning as L
from lightning.pytorch.cli import LightningCLI, OptimizerCallable, LRSchedulerCallable
from lightning.pytorch.strategies import DDPStrategy, FSDPStrategy
from lightning.pytorch.trainer.states import TrainerFn
from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors

import xarray as xr
import numpy as np
import glob

try:
    # gptl4py (in the gx env since 2026-11-05) imports mpi4py.MPI, which runs MPI_Init at import: set the thread level DDStore asks
    # for (distdataset.py) first, and GX_GPTL=0 skips it where MPI_Init must not run (the HPO MPMD step's core and trial tasks: 5837555)
    if os.environ.get("GX_GPTL", "1") == "0":
        raise ImportError
    import mpi4py

    mpi4py.rc.thread_level = "serialized"
    mpi4py.rc.threads = False
    import gptl4py as gp
except ImportError:
    gp = None

log = logging.getLogger(__name__)

# HNODE (PIMILab, arXiv:2604.21101; collaborators) is imported from its own
# checkout rather than copied into this repo. Appended, not prepended, so its
# generic module names (neural_networks, soap, ...) never shadow ours.
# Optional: set HNODE_SRC to an HNODE checkout to enable the HNODE propagator and baseline. Without it, everything
# else in this module works and the HNODE classes raise ImportError when built.
HNODE_SRC = os.environ.get("HNODE_SRC", "")
if HNODE_SRC and HNODE_SRC not in sys.path:
    sys.path.append(HNODE_SRC)
try:
    from neural_networks import CrossAttnTransformer  # noqa: E402
    from hybrid_node_solver import HybridNODESolver  # noqa: E402
    HAVE_HNODE = True
except ImportError:
    HAVE_HNODE = False

    class CrossAttnTransformer(nn.Module):  # placeholder base class so that the HNODE classes below still define
        def __init__(self, *args, **kwargs):
            raise ImportError("HNODE is not available: set HNODE_SRC to an HNODE checkout")

    HybridNODESolver = None



def _hnode_src_version() -> str:
    """Commit (+ '-dirty') of the HNODE checkout, for run provenance."""
    import subprocess

    try:
        rev = subprocess.run(
            ["git", "-C", HNODE_SRC, "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", HNODE_SRC, "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip()
        return f"{rev}{'-dirty' if dirty else ''}"
    except Exception as e:  # provenance only; never block a run on it
        return f"unknown ({e})"


class GPTLTracer:
    """Thin wrapper around gptl4py that initializes on construction."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.hist = dict()
        self.last = dict()
        if gp is not None:
            gp.initialize()

    def enable(self):
        self.enabled = True
        if gp is not None:
            gp.enable()

    def disable(self):
        self.enabled = False
        if gp is not None:
            gp.disable()

    def reset(self):
        if gp is not None:
            gp.reset()
        self.hist = dict()
        self.last = dict()

    def start(self, name: str):
        if self.enabled and gp is not None:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            gp.start(name)

    def stop(self, name: str):
        if self.enabled and gp is not None:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            gp.stop(name)

            count, wallclock = gp.query_raw(name)
            if name not in self.hist:
                self.hist[name] = list()
                self.last[name] = 0.0
            self.hist[name].append((count, wallclock - self.last[name]))
            self.last[name] = wallclock

    def save(self, output_dir, rank=0):
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
        if gp is not None:
            pr_file_name = f"gptl_rank{rank:04d}.txt"
            pr_summary_name = f"gptl_summary.txt"
            pr_full_name = f"gptl_full_rank{rank:04d}.txt"

            gp.pr_file(os.path.join(output_dir, pr_file_name))
            gp.pr_summary_file(os.path.join(output_dir, pr_summary_name))
            with open(os.path.join(output_dir, pr_full_name), "w") as f:
                f.write("rank,label,count,wallclock\n")
                for key, value_list in self.hist.items():
                    for count, wallclock in value_list:
                        f.write(f"{rank},{key},{count},{wallclock}\n")

    def finalize(self):
        if gp is not None:
            gp.finalize()


class DynamicHSDPStrategy(FSDPStrategy):
    """FSDPStrategy that builds the HYBRID_SHARD device mesh at runtime.

    The mesh shape (num_nodes, gpus_per_node) is derived from the live
    world_size after the process group is initialized, so no hardcoded
    mesh dimensions are needed in the config.
    """

    def __init__(self, gpus_per_node: int = 8, **kwargs):
        kwargs.setdefault("sharding_strategy", ShardingStrategy.HYBRID_SHARD)
        # HNODE's N_theta gets its own unit so its (possibly float64) params never
        # share a flat parameter with the fp32 model.
        kwargs.setdefault("auto_wrap_policy", {TransformerBlock, CrossAttnTransformer})
        kwargs.setdefault("activation_checkpointing_policy", {TransformerBlock})
        # ADAPTED for freeze_encoder_decoder: explicit rather than relying on
        # Lightning's own default. Required for FSDP to track requires_grad per
        # original (unflattened) parameter — without it, a flat-parameter unit that
        # mixes frozen encoder/decoder params with a trainable propagator (e.g.
        # LSTMPropagator/KoopmanPropagator, which get no auto_wrap_policy unit of
        # their own and so land in the same root unit as everything else) cannot
        # correctly skip gradient/optimizer updates for the frozen subset. Harmless
        # when nothing is frozen.
        kwargs.setdefault("use_orig_params", True)
        super().__init__(**kwargs)
        gpus_per_node = gpus_per_node

    def setup_distributed(self) -> None:
        super().setup_distributed()
        world_size = dist.get_world_size()
        if world_size % gpus_per_node != 0:
            raise ValueError(
                f"world_size={world_size} is not divisible by "
                f"gpus_per_node={gpus_per_node}"
            )
        num_nodes = world_size // gpus_per_node
        self._device_mesh = init_device_mesh(
            "cuda",
            (num_nodes, gpus_per_node),
            mesh_dim_names=("replicate", "shard"),
        )


class ManualSyncStrategy(DDPStrategy):
    """Data parallel without a DDP or FSDP wrapper, for propagator_type=hnode.

    Every rank holds the full model. After each backward, the gradients of all
    trainable parameters are averaged with one NCCL all-reduce per dtype (hnode's
    N_theta is float64). hnode calls its network many times per loss backward
    (Newton iterations, vmap(jacrev), a double backward through the final step),
    which DDP's reducer and FSDP's hooks do not expect; this is the scheme of
    HNODE's own 03_shear_flow_ddp.py. Rank 0's parameters and buffers are
    broadcast at setup, and replicas are checksummed every check_every
    optimizer steps (re-broadcast from rank 0 if they ever differ).

    Select with STRATEGY=manual in reproduce/slurm/job-frontier.sh (-c config/strategy-manual.yaml).
    """

    def __init__(self, gpus_per_node: int = 8, check_every: int = 200, **kwargs):
        kwargs.setdefault("process_group_backend", "nccl")
        super().__init__(**kwargs)
        self.check_every = check_every
        self._opt_steps = 0

    def configure_ddp(self) -> None:
        pass  # keep the plain LightningModule; gradients are synced in post_backward

    def setup(self, trainer: "L.Trainer") -> None:
        super().setup(trainer)
        if trainer.state.fn == TrainerFn.FITTING:  # other stages already sync states
            self._broadcast_from_rank0()

    def _trainable(self):
        return [p for p in self.lightning_module.parameters() if p.requires_grad]

    def _broadcast_from_rank0(self) -> None:
        if self.world_size == 1:
            return
        module = self.lightning_module
        tensors = [p.data for p in module.parameters()] + [b for b in module.buffers()]
        with torch.no_grad():
            for group in _group_by_dtype_device(tensors):
                flat = _flatten_dense_tensors(group)
                dist.broadcast(flat, src=0)
                for t, f in zip(group, _unflatten_dense_tensors(flat, group)):
                    t.copy_(f)

    def post_backward(self, closure_loss: torch.Tensor) -> None:
        if self.world_size == 1:
            return
        params = self._trainable()
        if not params:
            return
        # Which params have a gradient on any rank: keep None where none do, so
        # the optimizer skips them exactly as it would without syncing.
        has = torch.tensor(
            [0.0 if p.grad is None else 1.0 for p in params], device=self.root_device
        )
        dist.all_reduce(has)
        present = [p for p, h in zip(params, has.tolist()) if h > 0]
        with torch.no_grad():
            for group in _group_by_dtype_device(present):
                grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in group]
                flat = _flatten_dense_tensors(grads)
                dist.all_reduce(flat)
                flat.div_(self.world_size)
                for p, g in zip(group, _unflatten_dense_tensors(flat, grads)):
                    if p.grad is None:
                        p.grad = g.clone()
                    else:
                        p.grad.copy_(g)

    def optimizer_step(self, optimizer, closure, model=None, **kwargs):
        out = super().optimizer_step(optimizer, closure, model, **kwargs)
        self._opt_steps += 1
        if self.check_every and self.world_size > 1 and self._opt_steps % self.check_every == 1:
            self._check_replicas()
        return out

    def _check_replicas(self) -> None:
        with torch.no_grad():
            local = torch.stack(
                [p.detach().double().sum() for p in self.lightning_module.parameters()]
            ).sum()
            lo, hi = local.clone(), local.clone()
            dist.all_reduce(lo, op=dist.ReduceOp.MIN)
            dist.all_reduce(hi, op=dist.ReduceOp.MAX)
            spread = float(hi - lo)
        if self.global_rank == 0:
            log.info(f"replica checksum spread at optimizer step {self._opt_steps}: {spread:.3e}")
        if spread != 0.0:
            if self.global_rank == 0:
                log.warning("replicas diverged; re-broadcasting rank 0's weights")
            self._broadcast_from_rank0()


def _group_by_dtype_device(tensors):
    groups = {}
    for t in tensors:
        groups.setdefault((t.dtype, t.device), []).append(t)
    return list(groups.values())


def _natural_sort_key(path):
    name = os.path.basename(path)
    return [int(s) if s.isdigit() else s.lower() for s in re.split(r"(\d+)", name)]


# ============================================================
# Differentiable (batched, torch) heat-flux / particle-flux.
#
# Batched torch port of stellargx/compute_moments_and_field.py's field_solve /
# compute_heat_flux_st / compute_particle_flux_st (validated there against
# native GX HeatFlux_st/ParticleFlux_st to ~1e-7 relative error). Same
# formulas, just: (a) per-sample geometry (kperp2 etc. vary by which source
# simulation a training sample came from, so this batches over B rather than
# assuming one shared geometry), and (b) autograd-compatible.
# ============================================================


def _torch_kperp2(kx_fft, ky, gds2, gds21, gds22, bmag, shat, eps=1e-10):
    """kx_fft: (B,Nkx) ky: (B,Nky) gds2/gds21/gds22/bmag: (B,Nz) shat: (B,)
    Returns (B, Nz, Nkx, Nky). Mirrors compute_moments_and_field.compute_kperp2."""
    kx_ = kx_fft[:, None, :, None]  # (B,1,Nkx,1)
    ky_ = ky[:, None, None, :]  # (B,1,1,Nky)
    g2 = gds2[:, :, None, None]
    g21 = gds21[:, :, None, None]
    g22 = gds22[:, :, None, None]
    bInv2 = (1.0 / bmag[:, :, None, None]) ** 2
    shat_ = shat[:, None, None, None]
    si = torch.where(shat_.abs() < eps, torch.zeros_like(shat_), 1.0 / shat_)
    use_shat = (shat_.abs() >= eps).float()
    term_shat = (ky_ * (ky_ * g2 + 2.0 * kx_ * si * g21) + (kx_ * si) ** 2 * g22) * bInv2
    term_noshat = (ky_ * (ky_ * g2 + 2.0 * kx_ * g21) + kx_**2 * g22) * bInv2
    return use_shat * term_shat + (1.0 - use_shat) * term_noshat


def _torch_Jflr(l, b):
    if l < 0:
        return torch.zeros_like(b)
    return ((-0.5 * b) ** l) / math.factorial(l) * torch.exp(-0.5 * b)


def _torch_JflrB(l, b):
    return _torch_Jflr(l, b) + _torch_Jflr(l - 1, b)


def _torch_JflrA(l, b):
    return l * _torch_Jflr(l - 1, b) + 2 * l * _torch_Jflr(l, b) + (l + 1) * _torch_Jflr(l + 1, b)


def _torch_Jfac(l, b):
    return 1.5 * _torch_Jflr(l, b) + _torch_JflrA(l, b)


def _torch_field_solve(G_vals, kperp2, bmag, species, beta, Nl, fphi=1.0, fapar=1.0, fbpar=1.0):
    """G_vals: complex (B, Nsp, Nm, Nl, Nz, Nkx, Nky). kperp2/bmag: (B, Nz[,Nkx,Nky]).
    species: list of dicts of (B,) tensors: z, mass, dens, temp. beta: (B,).
    Returns Phi, Apar, Bpar: complex (B, Nz, Nkx, Nky). Mirrors
    compute_moments_and_field.field_solve exactly, batched over B."""
    shape = kperp2.shape  # (B, Nz, Nkx, Nky)
    B = shape[0]
    bmag_ = bmag[:, :, None, None]  # (B,Nz,1,1)
    bInv2 = (1.0 / bmag_) ** 2
    beta_ = beta[:, None, None, None]

    nbar = torch.zeros(shape, dtype=G_vals.dtype, device=G_vals.device)
    jparbar = torch.zeros_like(nbar)
    jperpbar = torch.zeros_like(nbar)
    QPhi = torch.zeros(shape, dtype=kperp2.dtype, device=kperp2.device)
    QB = torch.zeros_like(QPhi)
    APhi = torch.zeros_like(QPhi)
    AB = torch.ones_like(QPhi)
    ampFac = kperp2 * bmag_[..., 0, 0][:, :, None, None] ** 2

    for s, sp in enumerate(species):
        z = sp["z"][:, None, None, None]
        m = sp["mass"][:, None, None, None]
        n = sp["dens"][:, None, None, None]
        T = sp["temp"][:, None, None, None]
        rho2 = T * m / (z * z)
        nz_s = n * z
        jparfac = nz_s * torch.sqrt(T / m) * beta_ / 2.0
        jperpfac = -n * T * beta_ / 2.0
        b_s = kperp2 * rho2
        g0 = torch.zeros_like(b_s)
        g01 = torch.zeros_like(b_s)
        g11 = torch.zeros_like(b_s)
        for l in range(Nl):
            Jl = _torch_Jflr(l, b_s)
            JlB = _torch_JflrB(l, b_s)
            g0 = g0 + Jl * Jl
            g01 = g01 + Jl * JlB
            g11 = g11 + JlB * JlB
            nbar = nbar + nz_s * Jl * G_vals[:, s, 0, l]
            jparbar = jparbar + jparfac * Jl * G_vals[:, s, 1, l]
            jperpbar = jperpbar + jperpfac * JlB * bInv2[:, :, 0, 0][:, :, None, None] * G_vals[:, s, 0, l]
        # z/m/n/T/nz_s/beta_ are (B,1,1,1) — broadcast directly against the (B,Nz,Nkx,Nky)
        # g0/g01/g11 tensors below. (Do NOT slice to [...,0,0]: that drops to a 2-D (B,1)
        # tensor whose dims then misalign against a 4-D tensor for any B > 1 — this bug
        # was masked in the validation run because it only ever used B=1, where the
        # resulting shape mismatch broadcasts trivially instead of erroring.)
        QPhi = QPhi + nz_s * (z / T) * (1.0 - g0)
        ampFac = ampFac + nz_s * z / m * beta_ / 2.0 * g0
        if fbpar > 0:
            QB = QB + -nz_s * g01
            APhi = APhi + nz_s * beta_ / 2.0 * bInv2[:, :, 0, 0][:, :, None, None] * g01
            AB = AB + n * T * beta_ / 2.0 * bInv2[:, :, 0, 0][:, :, None, None] * g11

    eps = 1e-30

    def _safe_div(num, den):
        # As compute_moments_and_field.field_solve's safe_div (and GX): the field is 0
        # where the solve is singular (the k = 0 mode), not num / 1e-30, which made the
        # torch |phi|^2 of any reconstruction with G(k = 0) != 0 ~1e58x the true one.
        ok = den.abs() > eps
        return torch.where(ok, num / torch.where(ok, den, torch.ones_like(den)), torch.zeros_like(num))

    if fbpar > 0:
        denom = QPhi * AB - QB * APhi
        Phi = fphi * _safe_div(AB * nbar - QB * jperpbar, denom)
        Bpar = fbpar * _safe_div(QPhi * jperpbar - APhi * nbar, denom)
    else:
        Phi = fphi * _safe_div(nbar, QPhi)
        Bpar = torch.zeros_like(nbar)

    Apar = fapar * _safe_div(jparbar, ampFac) if fapar > 0 else torch.zeros_like(nbar)

    return Phi, Apar, Bpar


def _torch_heat_and_particle_flux(G_vals, Phi, Apar, Bpar, kperp2, flux_fac, ky, species, Nl, per_ky=False):
    """Batched torch port of compute_heat_flux_st + compute_particle_flux_st.
    Returns HQ, HP: real (B, Nsp) each (one flux value per species per sample); per_ky=True also returns
    HQk (B, Nsp, Nky), the heat flux per k_y (HQ = HQk summed over k_y)."""
    B = G_vals.shape[0]
    ky_ = ky[:, None, None, :]  # (B,1,1,Nky)
    ff_ = flux_fac[:, :, None, None]  # (B,Nz,1,1)
    ikyPhi = 1j * ky_ * Phi
    ikyApar = 1j * ky_ * Apar
    ikyBpar = 1j * ky_ * Bpar

    n_sp = len(species)
    HQ = torch.zeros(B, n_sp, dtype=kperp2.dtype, device=kperp2.device)
    HP = torch.zeros(B, n_sp, dtype=kperp2.dtype, device=kperp2.device)
    HQk = torch.zeros(B, n_sp, ky.shape[-1], dtype=kperp2.dtype, device=kperp2.device) if per_ky else None
    for s, sp in enumerate(species):
        z = sp["z"][:, None, None, None]
        m = sp["mass"][:, None, None, None]
        n = sp["dens"][:, None, None, None]
        T = sp["temp"][:, None, None, None]
        b_s = kperp2 * T * m / (z * z)
        # Keep (B,1,1,1) for the broadcasts against (B,Nz,Nkx,Nky) tensors below (see
        # the same-shaped fix in _torch_field_solve); reduce to (B,) only at the final
        # per-species scalar multiply further down.
        pres = n * T
        vts = torch.sqrt(T / m)
        tzs = T / z
        n_s_scalar = n

        p_bar = torch.zeros_like(Phi)
        q_bar = torch.zeros_like(Phi)
        qB_bar = torch.zeros_like(Phi)
        nb_bar = torch.zeros_like(Phi)
        u_bar = torch.zeros_like(Phi)
        uB_bar = torch.zeros_like(Phi)
        for l in range(Nl):
            Jl = _torch_Jflr(l, b_s)
            JlB = _torch_JflrB(l, b_s)
            Jl_f = _torch_Jfac(l, b_s)
            Jl1_f = _torch_Jfac(l - 1, b_s)
            G0l, G1l = G_vals[:, s, 0, l], G_vals[:, s, 1, l]
            G2l, G3l = G_vals[:, s, 2, l], G_vals[:, s, 3, l]
            p_bar = p_bar + Jl_f * G0l + (1 / math.sqrt(2)) * Jl * G2l
            q_bar = q_bar + Jl_f * G1l + Jl * (math.sqrt(1.5) * G3l + G1l)
            qB_bar = qB_bar + (Jl_f + Jl1_f) * G0l + (1 / math.sqrt(2)) * JlB * G2l
            nb_bar = nb_bar + Jl * G0l
            u_bar = u_bar + Jl * G1l
            uB_bar = uB_bar + JlB * G0l

        q_summand = (
            torch.real(torch.conj(ikyPhi) * p_bar - vts * torch.conj(ikyApar) * q_bar + tzs * torch.conj(ikyBpar) * qB_bar)
            * 2.0 * ff_
        )
        p_summand = (
            torch.real(torch.conj(ikyPhi) * nb_bar - vts * torch.conj(ikyApar) * u_bar + tzs * torch.conj(ikyBpar) * uB_bar)
            * 2.0 * ff_
        )
        HQ[:, s] = pres.reshape(B) * q_summand.sum(dim=(1, 2, 3))
        HP[:, s] = n_s_scalar.reshape(B) * p_summand.sum(dim=(1, 2, 3))
        if per_ky:
            HQk[:, s] = pres.reshape(B, 1) * q_summand.sum(dim=(1, 2))
    return (HQ, HP, HQk) if per_ky else (HQ, HP)


class MultiGXDataset(Dataset):
    def __init__(self, paths, **gx_kwargs):
        """
        paths: list of file paths
        gx_kwargs: arguments passed to GXSingleFileDataset (Tin, Nm, etc.)
        """
        self.datasets = [GXSingleFileDataset(path=p, **gx_kwargs) for p in paths]

        # build cumulative sizes for indexing
        self.cum_sizes = []
        total = 0
        for d in self.datasets:
            total += len(d)
            self.cum_sizes.append(total)

    def __len__(self):
        return self.cum_sizes[-1] if self.cum_sizes else 0

    def __getitem__(self, idx):
        # find which dataset this index belongs to
        for i, cs in enumerate(self.cum_sizes):
            if idx < cs:
                if i == 0:
                    local_idx = idx
                else:
                    local_idx = idx - self.cum_sizes[i - 1]
                return self.datasets[i][local_idx]

        raise IndexError("Index out of range")


class GXNormalizer:
    """RMS-based normalizer for GX data tensors.

    Computes a scale factor from a reference tensor (x_in) and applies it to
    any number of tensors.  Compatible with both ChunkGXDataset and GXDataset.

    Args:
        norm_global: scalar scale per sample (global RMS).  False = per-mode RMS
                     with a quantile floor.
        norm_per_species: one scalar per species (RMS over all dims except species=dim1).
                          Takes precedence over norm_global when True.
        norm_min_scale: absolute minimum scale, prevents division by zero.
        norm_ref_quantile: quantile of per-mode scales used as the floor baseline.
        norm_ref_weight: multiplier on the quantile value to set the scale floor.

    Usage::

        normalizer = GXNormalizer(norm_global=True)
        x_norm, scale          = normalizer(x_in)
        x_norm, y_norm, scale  = normalizer(x_in, y_seq)
        # scale is a detached tensor suitable for meta["mode_scale"]:
        #   scalar ()  for norm_global=True
        #   (Nsp,)     for norm_per_species=True
        #   (1,Nsp,…)  for norm_global=False (per-mode)
    """

    def __init__(
        self,
        norm_global: bool = False,
        norm_per_species: bool = False,
        norm_min_scale: float = 1e-3,
        norm_ref_quantile: float = 0.5,
        norm_ref_weight: float = 0.1,
    ):
        self.norm_global = norm_global
        self.norm_per_species = norm_per_species
        self.norm_min_scale = float(norm_min_scale)
        self.norm_ref_quantile = float(norm_ref_quantile)
        self.norm_ref_weight = float(norm_ref_weight)

    def scale_from(self, ref: torch.Tensor) -> torch.Tensor:
        """Compute mode_scale from the reference tensor (typically x_in).

        ref shape: (Tin, Nsp, Nm, Nl, theta, kx, ky, ri) — species is always dim 1.
        Returns:
            norm_per_species=True  → (Nsp,)
            norm_global=True       → scalar ()
            else                   → (1, Nsp, Nm, Nl, theta, kx, ky, ri)
        """
        if self.norm_per_species:
            # Average over every dim except species (dim 1).
            dims = [d for d in range(ref.ndim) if d != 1]
            scale = torch.sqrt(torch.mean(ref**2, dim=dims))  # (Nsp,)
            return torch.clamp(scale, min=self.norm_min_scale)
        if self.norm_global:
            return torch.clamp(torch.sqrt(torch.mean(ref**2)), min=self.norm_min_scale)
        # Per-mode RMS with quantile floor
        mode_scale = torch.sqrt(torch.mean(ref**2, dim=0, keepdim=True))
        flat_scale = mode_scale.reshape(-1)
        if flat_scale.numel() > 200_000:
            step = math.ceil(flat_scale.numel() / 200_000)
            flat_scale = flat_scale[::step]
        q = min(1.0, max(0.0, self.norm_ref_quantile))
        try:
            ref_scale = torch.quantile(flat_scale, q)
        except RuntimeError:
            ref_scale = flat_scale.mean()
        scale_floor = torch.clamp(
            ref_scale * self.norm_ref_weight, min=self.norm_min_scale
        )
        return torch.maximum(mode_scale, scale_floor)

    def __call__(self, ref: torch.Tensor, *others: torch.Tensor):
        """Normalize ref and additional tensors by scale computed from ref.

        Returns:
            (*normalized_tensors, mode_scale) — one normalized tensor per input,
            followed by the detached scale factor.
        """
        scale = self.scale_from(ref)
        if self.norm_per_species and scale.ndim == 1:
            # scale: (Nsp,) — broadcast over (Tin, Nsp, Nm, Nl, theta, kx, ky, ri)
            scale_bc = scale.view(1, scale.shape[0], *([1] * (ref.ndim - 2)))
            normalized = tuple(t / scale_bc for t in (ref, *others))
            return (*normalized, scale.detach())
        normalized = tuple(t / scale for t in (ref, *others))
        squeezed = scale.detach().squeeze(0) if scale.ndim > 0 else scale.detach()
        return (*normalized, squeezed)


class GXDataset(Dataset):
    """
    Sliding-window access across multiple gx-output.nc files.

    When Tin=1 and rollout_steps=0, each sample is a single frame
    G[t] with shape (Nsp, Nm, Nl, theta, kx, ky, ri).
    Default is Tin=8, rollout_steps=1.

    When Tin>1 or rollout_steps>0 the dataset returns:
      x_in  : (Tin, Nsp, Nm, Nl, theta, kx, ky, ri)  — input window
      y_seq : (rollout_steps, Nsp, Nm, Nl, theta, kx, ky, ri)  — target window

    __len__ = sum over files of max(0, n_times - Tin - rollout_steps + 1).
    With Tin=1, rollout_steps=0 this equals the total number of timesteps.

    Args:
        glob_patterns: list of glob strings, e.g.
            ["exp-w7x_ref_21/group1.0/exp-n125-fp1.0-1.0-tp*.0-5.0/gx-output.nc"]
        data_root: prepended to each glob pattern (default ".")
        paths: explicit list of file paths; used instead of glob_patterns if given
        Tin: number of input timesteps (default 1)
        rollout_steps: number of target timesteps after the input window (default 0)
    """

    def __init__(
        self,
        glob_patterns=None,
        data_root=".",
        paths=None,
        Tin: int = 8,
        rollout_steps: int = 1,
        normalizer: Optional["GXNormalizer"] = None,
    ):
        super().__init__()
        self.Tin = Tin
        self.rollout_steps = rollout_steps
        self.normalizer = normalizer

        if paths is not None:
            self.files = sorted(set(paths))
        elif glob_patterns is not None:
            found = []
            for pat in glob_patterns:
                found.extend(glob.glob(os.path.join(data_root, pat), recursive=True))
            self.files = sorted(set(found))
        else:
            raise ValueError("Provide either glob_patterns or paths.")

        if not self.files:
            raise RuntimeError(
                f"No files found for patterns={glob_patterns}, data_root={data_root}"
            )

        # Read per-file sample counts without loading data (xarray is lazy)
        self.n_times = []
        self.n_samples = []
        for path in self.files:
            ds = xr.open_dataset(path)
            nt = ds["G"].shape[0]
            ds.close()
            self.n_times.append(nt)
            self.n_samples.append(max(0, nt - Tin - rollout_steps + 1))

        self.cum_sizes = list(np.cumsum(self.n_samples))

    def __len__(self):
        return self.cum_sizes[-1]

    def _locate(self, idx):
        file_idx = int(np.searchsorted(self.cum_sizes, idx, side="right"))
        offset = self.cum_sizes[file_idx - 1] if file_idx > 0 else 0
        return file_idx, idx - offset

    def __getitem__(self, idx):
        file_idx, local_t = self._locate(idx)
        path = self.files[file_idx]
        ds = xr.open_dataset(path)
        G = ds["G"]
        meta = {
            "path": path,
            "file_idx": file_idx,
            "time_start": local_t,
            "global_idx": idx,
        }

        if self.rollout_steps > 0:
            x_in = torch.from_numpy(
                G[local_t : local_t + self.Tin].values
            ).float()  # (Tin, Nsp, Nm, Nl, theta, kx, ky, ri)
            y_seq = torch.from_numpy(
                G[local_t + self.Tin : local_t + self.Tin + self.rollout_steps].values
            ).float()  # (rollout_steps, Nsp, Nm, Nl, theta, kx, ky, ri)
            ds.close()
            if self.normalizer is not None:
                x_in, y_seq, meta["mode_scale"] = self.normalizer(x_in, y_seq)
            return x_in, y_seq, meta
        else:
            x_in = torch.from_numpy(
                G[local_t : local_t + self.Tin].values
            ).float()  # (Tin, Nsp, Nm, Nl, theta, kx, ky, ri)
            if self.Tin == 1:
                x_in = x_in.squeeze(0)  # (Nsp, Nm, Nl, theta, kx, ky, ri)
            ds.close()
            if self.normalizer is not None:
                x_in, meta["mode_scale"] = self.normalizer(x_in)
            return x_in, meta


class ChunkGXDataset(Dataset):
    """
    Read pre-saved GX chunk files from a directory (e.g., gx_chunks).

    Supported filename example:
      ref172_s0.567_z0.000_fp0.9-0.9_tp4.0-5.0_t000.npz

    Each sample returns:
      x_in  : (Tin, Nsp, Nm, Nl, theta, kx, ky, ri)
      y_seq : (rollout_steps, Nsp, Nm, Nl, theta, kx, ky, ri)
      meta  : dict with parsed/loaded metadata

    target_gap: number of frames between the end of x_in and the start of
      y_seq. Default 1: y_seq starts at the frame immediately after x_in
      (today's behavior). 0: y_seq's first frame coincides with x_in's last
      frame (a reconstruction target before extrapolation begins).
    """

    def __init__(
        self,
        chunk_dir="gx_chunks",
        patterns=("*.npz",),
        files=None,
        Tin=8,
        rollout_steps=1,
        target_gap=1,
        normalizer: Optional[GXNormalizer] = None,
    ):
        super().__init__()
        self.chunk_dir = chunk_dir
        self.Tin = Tin
        self.rollout_steps = rollout_steps
        self.target_gap = target_gap
        self.normalizer = normalizer

        if self.Tin <= 0:
            raise ValueError(f"Tin must be > 0, got {self.Tin}")
        if self.rollout_steps <= 0:
            raise ValueError(f"rollout_steps must be > 0, got {self.rollout_steps}")
        if self.target_gap < 0:
            raise ValueError(f"target_gap must be >= 0, got {self.target_gap}")

        if files is None:
            self.files = []
            for pat in patterns:
                self.files.extend(glob.glob(os.path.join(chunk_dir, pat)))
            self.files = sorted(set(self.files), key=_natural_sort_key)
        else:
            self.files = sorted(set(files), key=_natural_sort_key)
        if len(self.files) == 0:
            raise RuntimeError(
                f"No chunk files found in {chunk_dir} with patterns {patterns}"
            )

    def __len__(self):
        return len(self.files)

    def _parse_name_meta(self, path):
        name = os.path.basename(path)

        # Current format: ref172_s0.567_z0.000_fp0.9-0.9_tp4.0-5.0_t000.npz
        m = re.search(
            r"ref(?P<ref_id>\d+)_s[0-9.]+_z[-0-9.]+"
            r"_fp(?P<fprim0>[-+0-9.eE]+)-(?P<fprim1>[-+0-9.eE]+)"
            r"_tp(?P<tprim0>[-+0-9.eE]+)-(?P<tprim1>[-+0-9.eE]+)"
            r"_t(?P<tidx>\d+)",
            name,
        )
        if m:
            return {
                "path": path,
                "ref_id": int(m.group("ref_id")),
                "fprims": [float(m.group("fprim0")), float(m.group("fprim1"))],
                "tprims": [float(m.group("tprim0")), float(m.group("tprim1"))],
                "time_start": int(m.group("tidx")),
            }

        return {"path": path}

    def __getitem__(self, idx):
        path = self.files[idx]
        meta = self._parse_name_meta(path)
        with np.load(path, allow_pickle=True) as d:
            if "G" not in d:
                raise KeyError(f"Missing key 'G' in chunk file: {path}")
            chunk = torch.from_numpy(
                d["G"]
            ).float()  # (chunk_size, Nsp, Nm, Nl, theta, kx, ky, ri)

            window_size = self.Tin - 1 + self.target_gap + self.rollout_steps
            if chunk.shape[0] < window_size:
                raise ValueError(
                    f"Chunk {path} has only {chunk.shape[0]} time steps, "
                    f"but requires at least {window_size} "
                    f"for Tin={self.Tin}, target_gap={self.target_gap}, "
                    f"rollout_steps={self.rollout_steps}."
                )

            y_start = self.Tin - 1 + self.target_gap
            x_in = chunk[: self.Tin]
            y_seq = chunk[y_start : y_start + self.rollout_steps]

            x_in, y_seq, meta["mode_scale"] = self.normalizer(x_in, y_seq)

            if "time_start" in d:
                meta["time_start"] = int(np.asarray(d["time_start"]).item())
            if "time_end" in d:
                meta["time_end"] = int(np.asarray(d["time_end"]).item())
            if "chunk_size" in d:
                meta["chunk_size"] = int(np.asarray(d["chunk_size"]).item())
            if "ref_id" in d:
                meta["ref_id"] = int(np.asarray(d["ref_id"]).item())
            for k in ("q", "shat", "beta", "fphi", "fapar", "fbpar"):
                if k in d:
                    meta[k] = float(np.asarray(d[k]).item())
            if "tprim_s" in d:
                meta["tprims"] = d["tprim_s"].tolist()
            if "fprim_s" in d:
                meta["fprims"] = d["fprim_s"].tolist()

        meta["Tin"] = self.Tin
        meta["rollout_steps"] = self.rollout_steps
        meta["target_gap"] = self.target_gap
        return x_in, y_seq, meta


class GXDatasetWithIndices(Dataset):
    def __init__(
        self,
        dataset,
        indices,
        Tin=8,
        rollout_steps=1,
        target_gap=1,
        normalizer: Optional[GXNormalizer] = None,
    ):
        self.dataset = dataset
        self.indices = indices
        self.Tin = Tin
        self.rollout_steps = rollout_steps
        self.target_gap = target_gap
        self.window_size = Tin - 1 + target_gap + rollout_steps
        self.normalizer = normalizer

        try:
            from stellargx.distdataset import GXDistDataset as _GXDistDataset
        except ImportError:
            _GXDistDataset = type(None)
        if isinstance(dataset, _GXDistDataset):
            self.ddstore = dataset.ddstore

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        meta = dict()
        local_idx = self.indices[idx]
        chunk, meta = self.dataset[local_idx]
        y_start = self.Tin - 1 + self.target_gap
        x_in = chunk[: self.Tin]
        y_seq = chunk[y_start : y_start + self.rollout_steps]
        x_in, y_seq, meta["mode_scale"] = self.normalizer(x_in, y_seq)

        meta["Tin"] = self.Tin
        meta["rollout_steps"] = self.rollout_steps
        meta["target_gap"] = self.target_gap

        return x_in, y_seq, meta


# ============================================================
# Model pieces
# ============================================================


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, dim: int, max_len: int = 2048):
        super().__init__()
        pe = torch.zeros(max_len, dim)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class NoiseLevelEmbedding(nn.Module):
    """Sinusoidal embedding of a per-frame noise level (sigma), for diffusion-forcing
    style conditioning: sigma=None or all-zero is defined to be a no-op (embeds to the
    same value as sigma=0), so the model behaves identically to before this feature
    existed when no noise is injected.

    Input sigma: (B, T) or None. Output: (B, T, dim).
    """

    def __init__(self, dim: int, max_period: float = 1.0, min_period: float = 1e-4):
        super().__init__()
        self.dim = dim
        half = dim // 2
        freqs = torch.exp(
            torch.linspace(math.log(1.0 / min_period), math.log(1.0 / max_period), half)
        )
        self.register_buffer("freqs", freqs, persistent=False)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        # Zero-init the last layer so sigma conditioning starts as a no-op (adds
        # zero to time_pe) and the model must learn to use it, rather than starting
        # from a random perturbation to every forward pass.
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(
        self,
        sigma: Optional[torch.Tensor],
        shape: tuple,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        # shape=(B, T): used only when sigma is None, so callers don't need to
        # special-case the no-conditioning path (sigma=0 for every frame).
        if sigma is None:
            sigma = torch.zeros(shape, device=device, dtype=dtype)
        # log-sigma sinusoidal features; clamp avoids log(0) for the sigma=0 case.
        log_sigma = torch.log(sigma.clamp(min=1e-6))
        args = log_sigma.unsqueeze(-1) * self.freqs.view(1, 1, -1)  # (B, T, dim//2)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)  # (B, T, dim)
        if emb.shape[-1] < self.dim:
            emb = F.pad(emb, (0, self.dim - emb.shape[-1]))
        return self.mlp(emb)


class GeometryEmbedding(nn.Module):
    """Embeds the 12-value geometry + gradient-drive conditioning vector (see
    distdataset.GEO_FEATURE_NAMES/compute_geo_features — which flux surface,
    field-line position, local magnetic geometry, and tprim/fprim drive
    produced this sample) and adds it to z_next, broadcast across all spatial
    tokens, after the temporal encoder. G alone doesn't reveal which
    equilibrium/drive a window came from; this gives the model that context
    directly instead of forcing it to infer context-dependent dynamics from
    an 8-frame window alone.

    Zero-init last layer, same convention as NoiseLevelEmbedding: conditioning
    starts as an exact no-op (adds zero to z_next) and the model must learn to
    use it, rather than perturbing a checkpoint trained without it.

    Input geo: (B, n_geo) already dataset-wide z-scored (meta["geo"], see
    attach_geo_conditioning). Output: (B, embed_dim).
    """

    def __init__(self, n_geo: int, embed_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(n_geo, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, geo: torch.Tensor) -> torch.Tensor:
        return self.mlp(geo)


class LSTMPropagator(nn.Module):
    """Advances the post-temporal-encoder bottleneck z_next forward in latent
    space, one step at a time, instead of decoding to G and re-running the
    full encode (patch_embed -> spatial_encoder -> temporal_encoder) on a
    shifted window. Each of the N spatial tokens is treated as an
    independently-evolving state: z (B, N, E) is flattened to (B*N, E) as
    the LSTMCell's batch dimension, so dynamics are local per spatial patch
    (consistent with StellarFormer's own factorization of space vs. velocity
    attention) but shared weights across all patches.

    Interface shared by every propagator variant (LSTM/Koopman/NODE/HNODE):
    forward(z, state) -> (z_next, state_next), where state is None to start
    a fresh rollout (from an encode() call) and carries forward across
    repeated calls within one autoregressive rollout.

    h is used directly as z (no separate readout head): initializing h_0 = z
    (below, in StellarFormer.propagate) gives the LSTM a sensible starting
    point in the same representation space it's asked to evolve, rather than
    starting from zeros.
    """

    def __init__(self, embed_dim: int):
        super().__init__()
        self.cell = nn.LSTMCell(embed_dim, embed_dim)

    def forward(
        self, z: torch.Tensor, state: Optional[tuple] = None
    ) -> tuple:
        B, N, E = z.shape
        z_flat = z.reshape(B * N, E)
        if state is None:
            h, c = z_flat, torch.zeros_like(z_flat)
        else:
            h, c = state
        h, c = self.cell(z_flat, (h, c))
        return h.view(B, N, E), (h, c)


class KoopmanPropagator(nn.Module):
    """Advances z_next forward via a learned linear Koopman operator: a small
    nonlinear encoder lifts z (per spatial token, same (B*N, E) flattening as
    LSTMPropagator) into a `koopman_dim`-wide space where the dynamics are
    *exactly* linear, then a small nonlinear decoder projects back to z's
    space (embed_dim).

    The Koopman operator K is block-diagonal in 2x2 rotation-scaling blocks
    (the "real Jordan form" parameterization, Lusch et al. 2018): block i is
    r_i * [[cos(theta_i), -sin(theta_i)], [sin(theta_i), cos(theta_i)]], with
    r_i = sigmoid(raw_r_i) in (0, 1). This makes every block's eigenvalues
    r_i * exp(+-i*theta_i) strictly stable *by construction* — no runtime
    clipping or spectral normalization needed, unlike an unconstrained linear
    layer, which is the whole point of using a Koopman-style operator here
    instead of e.g. a plain nn.Linear. theta_i != 0 still allows oscillatory
    per-mode dynamics; theta_i == 0 gives pure exponential decay/growth-free
    scaling. Applied as elementwise per-pair rotation (O(koopman_dim)) rather
    than a dense (koopman_dim, koopman_dim) matmul (O(koopman_dim^2)).

    state carries the koopman-space representation z_koop forward across
    repeated calls within one rollout: state=None (start of a rollout) lifts
    the caller's z via the encoder once; every subsequent call evolves state
    directly with K, without re-lifting — the encoder/decoder are each used
    once per decode() the caller performs, not once per K application.
    """

    def __init__(self, embed_dim: int, koopman_dim: int = 128, hidden_dim: int = 64):
        super().__init__()
        if koopman_dim % 2 != 0:
            raise ValueError(
                f"koopman_dim must be even (paired rotation-scaling blocks), got {koopman_dim}"
            )
        self.embed_dim = embed_dim
        self.koopman_dim = koopman_dim
        self.encoder = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, koopman_dim)
        )
        self.decoder = nn.Sequential(
            nn.Linear(koopman_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, embed_dim)
        )
        n_blocks = koopman_dim // 2
        # raw_r initialized so sigmoid(raw_r) ~= 0.95 (mildly contracting, close
        # to identity magnitude) and theta initialized to 0 (no rotation) at
        # init — a stable-but-inert starting point for K, not an exact no-op
        # (unlike the zero-init conditioning modules: a literal identity K is
        # on the boundary of the stable region, r=1, which this
        # parameterization deliberately never allows).
        self.raw_r = nn.Parameter(torch.full((n_blocks,), 3.0))
        self.theta = nn.Parameter(torch.zeros(n_blocks))

    def _apply_K(self, z_koop: torch.Tensor) -> torch.Tensor:
        Bflat = z_koop.shape[0]
        pairs = z_koop.view(Bflat, -1, 2)
        x, y = pairs[..., 0], pairs[..., 1]
        r = torch.sigmoid(self.raw_r)  # (n_blocks,) in (0, 1) — always stable
        cos_t = torch.cos(self.theta)
        sin_t = torch.sin(self.theta)
        new_x = r * cos_t * x - r * sin_t * y
        new_y = r * sin_t * x + r * cos_t * y
        return torch.stack([new_x, new_y], dim=-1).view(Bflat, -1)

    def forward(self, z: torch.Tensor, state: Optional[torch.Tensor] = None) -> tuple:
        B, N, E = z.shape
        if state is None:
            z_koop = self.encoder(z.reshape(B * N, E))
        else:
            z_koop = state
        z_koop_next = self._apply_K(z_koop)
        z_next = self.decoder(z_koop_next).view(B, N, E)
        return z_next, z_koop_next


class _LiftProject(nn.Module):
    """Uniform lift()/project() interface shared by NODEPropagator and
    HNODEPropagator's entry/exit maps between z's embed_dim space and the
    hnode_dim-wide space the RHS network/integrator operates in.

    pca_lift_path=None (default): a learned nn.Linear pair, trained jointly
    with the rest of the propagator — the original behavior. With hidden=H, a
    nonlinear pair instead: Linear -> GELU -> Linear each way, through width H.

    pca_lift_path=<path to a .pt saved by compute_pca_basis.py, {"mean":
    (E,), "components": (k>=hnode_dim, E)}>: fixed, non-trainable maps
    derived from PCA on the frozen encoder's own z output (see
    compute_pca_basis.py and freeze_encoder_decoder). Since PCA components
    are orthonormal, project() is exactly lift()'s pseudo-inverse — there is
    no separate learned decoder the way KoopmanPropagator has one. Combined
    with freeze_encoder_decoder, this leaves the RHS network as the *only*
    trainable part of the whole model.

    scope="token" (default): each of the N tokens is its own hnode_dim-wide
    state (the propagator runs B*N independent systems; bases from
    compute_pca_basis.py, dim E). scope="frame": the whole frame latent,
    flattened to N*E, is ONE hnode_dim-wide state (B systems), as in the HNODE
    paper's single latent vector per frame; needs a PCA basis of dim N*E
    (global_pca_bottleneck.py). lift_z/project_z do the reshaping for both.
    """

    def __init__(
        self,
        embed_dim: int,
        hnode_dim: int,
        pca_lift_path: Optional[str] = None,
        scope: str = "token",
        n_tokens: Optional[int] = None,
        hidden: Optional[int] = None,
    ):
        super().__init__()
        if scope not in ("token", "frame"):
            raise ValueError(f"lift scope must be 'token' or 'frame', got {scope!r}")
        self.scope = scope
        self.learned = pca_lift_path is None
        if self.learned:
            # token: Linear(E -> F) shared by all tokens; frame: Linear(N*E -> F)
            # over the flattened frame latent (needs the token count N)
            if scope == "frame" and not n_tokens:
                raise ValueError("a learned frame-scope lift needs n_tokens (tokens per frame)")
            self.frame_dim = embed_dim * n_tokens if scope == "frame" else embed_dim
            if hidden:
                # nonlinear lift: one hidden GELU layer each way
                self._lift = nn.Sequential(nn.Linear(self.frame_dim, hidden), nn.GELU(), nn.Linear(hidden, hnode_dim))
                self._project = nn.Sequential(nn.Linear(hnode_dim, hidden), nn.GELU(), nn.Linear(hidden, self.frame_dim))
            else:
                self._lift = nn.Linear(self.frame_dim, hnode_dim)
                self._project = nn.Linear(hnode_dim, self.frame_dim)
        else:
            if hidden:
                raise ValueError("lift_hidden (nonlinear lift) applies only to a learned lift, not a PCA basis")
            basis = torch.load(pca_lift_path, map_location="cpu")
            mean = basis["mean"]
            components = basis["components"]
            D = mean.shape[-1]
            if scope == "token" and D != embed_dim:
                raise ValueError(
                    f"PCA basis has dim {D}, expected embed_dim={embed_dim} for pca_lift_scope='token'"
                    + (" (it looks like a frame-level basis: use pca_lift_scope='frame')" if D % embed_dim == 0 else "")
                )
            if scope == "frame" and (D % embed_dim != 0 or D == embed_dim):
                raise ValueError(
                    f"PCA basis has dim {D}, expected n_tokens*embed_dim for pca_lift_scope='frame'"
                    + (" (it looks like a per-token basis: use pca_lift_scope='token')" if D == embed_dim else "")
                )
            if components.shape[0] < hnode_dim:
                raise ValueError(
                    f"PCA basis has only {components.shape[0]} components, "
                    f"need at least hnode_dim={hnode_dim}"
                )
            if components.shape[1] != D:
                raise ValueError(f"PCA basis components have dim {components.shape[1]}, mean has {D}")
            self.register_buffer("pca_mean", mean.float().contiguous())
            self.register_buffer("pca_components", components[:hnode_dim].float().contiguous())
            self.frame_dim = D

    def lift(self, z_flat: torch.Tensor) -> torch.Tensor:
        if self.learned:
            return self._lift(z_flat)
        return (z_flat - self.pca_mean) @ self.pca_components.T

    def project(self, u_flat: torch.Tensor) -> torch.Tensor:
        if self.learned:
            return self._project(u_flat)
        return u_flat @ self.pca_components + self.pca_mean

    def lift_z(self, z: torch.Tensor) -> torch.Tensor:
        """(B, N, E) -> states: (B*N, F) per token, or (B, F) per frame."""
        B, N, E = z.shape
        if self.scope == "frame":
            if N * E != self.frame_dim:
                raise ValueError(f"frame-level lift has input dim {self.frame_dim}, but z is {N} tokens x {E}")
            return self.lift(z.reshape(B, N * E))
        return self.lift(z.reshape(B * N, E))

    def project_z(self, u: torch.Tensor, B: int, N: int, E: int) -> torch.Tensor:
        """Inverse of lift_z: states -> (B, N, E)."""
        return self.project(u).reshape(B, N, E)

    def states_per_sample(self, N: int) -> int:
        return 1 if self.scope == "frame" else N


class HNODERHS(CrossAttnTransformer):
    """The HNODE CrossAttnTransformer (N_theta) plus a Jacobian-free path.

    forward(J_hat, u_hat, z) is the HNODE call used by HybridNODESolver:
    per-cell forcing plus its input Jacobian via vmap(jacrev). With
    forcing_only=True it returns just the per-cell forcing (B, C, F), batched,
    with no Jacobian: identical math, far cheaper, for explicit integrators.
    Kept inside forward() so wrapped-module call hooks still apply.
    """

    def forward(self, J_hat, u_hat, z=None, forcing_only=False):
        if not forcing_only:
            return super().forward(J_hat, u_hat, z)
        B, C, F = u_hat.shape
        u = u_hat.reshape(B * C, F)
        u_emb = self.u_embedding(u)
        kv = torch.stack(
            [
                u_emb + self.time_embedding(self.center),
                self.J_embedding(J_hat[:, :-1].reshape(B * C, F)) + self.time_embedding(self.left),
                self.J_embedding(J_hat[:, 1:].reshape(B * C, F)) + self.time_embedding(self.right),
            ],
            dim=1,
        )
        if z is not None:
            zc = z.unsqueeze(1).expand(B, C, z.shape[-1]).reshape(B * C, -1)
            z_emb = self.z_embedding(zc).reshape(B * C, self.z_dim, self.latent_dim)
            kv = self.self_attention_z_block(torch.cat([kv, z_emb], dim=1))
        q = u_emb.unsqueeze(1)
        for block in self.transformer_blocks:
            q = block(q, z=kv)
        return self.final_projection(q.squeeze(1)).reshape(B, C, F)


def _line_fit(lift_project, z, z_prev):
    """Least-squares line through the lifted latents of the current and past
    frames: L(s) ~ a + b * (s - s_mean), s = 0 (frame t), -1, -2, ... (frames).

    z_prev is one latent (frame t-1) or a list [z_{t-1}, z_{t-2}, ...]. Returns
    (a, b, s_mean): b is the change per frame, a the fitted value at s_mean.
    With two frames the line passes through both: b = L1 - L0, a = (L0+L1)/2.
    """
    zs = [z] + (list(z_prev) if isinstance(z_prev, (list, tuple)) else [z_prev])
    L = torch.stack([lift_project.lift_z(x) for x in zs])  # (k, states, F)
    s = -torch.arange(len(zs), dtype=L.dtype, device=L.device)
    s_mean = s.mean()
    ds = (s - s_mean).view(-1, *([1] * (L.dim() - 1)))
    a = L.mean(0)
    b = (ds * (L - a)).sum(0) / ds.square().sum()
    return a, b, float(s_mean)


def _second_order_init(lift_project, z, z_prev, h):
    """Paper's two-frame initial condition, per lifted state (per token, or
    per frame with a frame-level lift).

    L0 = lift(z_prev) (frame t-1), L1 = lift(z) (frame t). Returns the state
    at t-1/2: u = (L0+L1)/2, J = (L1-L0)/h. Without z_prev, falls back to
    zero velocity at frame t. With a list of past latents (hnode_init_frames >
    2), u and J come from a least-squares line through all of them (_line_fit),
    evaluated at t-1/2, which damps frame-to-frame noise in J.
    """
    if z_prev is None:
        L1 = lift_project.lift_z(z)
        return L1, torch.zeros_like(L1), False
    a, b, s_mean = _line_fit(lift_project, z, z_prev)
    return a + b * (-0.5 - s_mean), b / h, True


def _per_token_cond(cond, n):
    """Per-sample conditioning repeated for each of a sample's n lifted states."""
    return None if cond is None or n == 1 else cond.repeat_interleave(n, dim=0)


class NODEPropagator(nn.Module):
    """Explicit-integrator counterpart of HNODEPropagator.

    Same latent model and same RHS network (HNODERHS): each spatial token's
    z is lifted to an F=hnode_dim state u with velocity J, evolving as
    du/dt = J, dJ/dt = -N_theta(u, J, J; geo) (HybridNODESolver's sign
    convention). One classical RK4 step of size h = dt per frame. Only the
    integrator differs from HNODEPropagator, so node vs hnode isolates it.

    State: (u, J) at the current frame. Initial condition from two frames:
    u = lift(z), J = (lift(z) - lift(z_prev)) / h.
    """

    needs_prev_latent = True

    def __init__(
        self,
        embed_dim: int,
        hnode_dim: int = 64,
        rhs_latent_dim: int = 128,
        rhs_num_blocks: int = 2,
        rhs_num_heads: int = 4,
        dt: float = 0.1,
        pca_lift_path: Optional[str] = None,
        z_dim: Optional[int] = None,
        pca_lift_scope: str = "token",
        n_tokens: Optional[int] = None,
        lift_hidden: Optional[int] = None,
    ):
        super().__init__()
        self.hnode_dim = hnode_dim
        self.dt = dt
        self.lift_project = _LiftProject(embed_dim, hnode_dim, pca_lift_path, scope=pca_lift_scope, n_tokens=n_tokens, hidden=lift_hidden)
        self.rhs = HNODERHS(
            problem_dim=hnode_dim,
            latent_dim=rhs_latent_dim,
            num_blocks=rhs_num_blocks,
            num_heads=rhs_num_heads,
            activation=nn.Tanh(),
            z_dim=z_dim,
        )

    def _accel(self, u, J, cond):
        J_hat = J.unsqueeze(1).expand(-1, 2, -1)
        return -self.rhs(J_hat, u.unsqueeze(1), cond, forcing_only=True).squeeze(1)

    def forward(self, z, state=None, z_prev=None, cond=None):
        B, N, E = z.shape
        c = _per_token_cond(cond, self.lift_project.states_per_sample(N)) if self.rhs.z_dim is not None else None
        if state is None:
            if z_prev is None:
                u = self.lift_project.lift_z(z)
                J = torch.zeros_like(u)
            else:  # line through the frames, at frame t (two frames: u = L1)
                a, b, s_mean = _line_fit(self.lift_project, z, z_prev)
                u, J = a - b * s_mean, b / self.dt
        else:
            u, J = state
        h = self.dt
        k1u, k1J = J, self._accel(u, J, c)
        k2u, k2J = J + 0.5 * h * k1J, self._accel(u + 0.5 * h * k1u, J + 0.5 * h * k1J, c)
        k3u, k3J = J + 0.5 * h * k2J, self._accel(u + 0.5 * h * k2u, J + 0.5 * h * k2J, c)
        k4u, k4J = J + h * k3J, self._accel(u + h * k3u, J + h * k3J, c)
        u = u + (h / 6.0) * (k1u + 2 * k2u + 2 * k3u + k4u)
        J = J + (h / 6.0) * (k1J + 2 * k2J + 2 * k3J + k4J)
        return self.lift_project.project_z(u, B, N, E), (u, J)


class HNODEPropagator(nn.Module):
    """HNODE (arXiv:2604.21101) time integrator over per-token latents.

    Each spatial token's z is lifted to an F=hnode_dim state. HNODE's
    HybridNODESolver advances it with a mixed finite-element scheme in time:
    u piecewise constant per cell, J = du/dt piecewise linear, windows glued
    by the trace multipliers lambda, each window solved by damped Newton,
    gradients by implicit differentiation (final Newton step with autograd).

    Following the paper's setup (see HNODE_OVERVIEW.md):
      - cell size h = dt equals one frame; cells are centred on frames, and
        the decoded quantity is the cell value u_c (not the trace lambda_2);
      - initial state at t-1/2 from two frames: u_init = (L0+L1)/2,
        J_init = (L1-L0)/h, so cell 0 reproduces frame t and cell k predicts
        frame t+k;
      - geometry enters N_theta as extra key/value tokens (z_dim).
    cells_per_window changes only speed/memory, not the solution (the dense
    Jacobian per token is (F*(2*cells+3))^2). The solver and N_theta run in
    float64; lift/project stay in the model's dtype.

    State: (J, u, queue) = velocity and trace at the last window edge, plus
    solved cells not yet returned.

    Per-window stats (Newton iterations and, when stiffness_reg is set and the
    module is training, the stiffness penalty) accumulate over a rollout and
    are collected with pop_window_stats().
    """

    needs_prev_latent = True
    stiffness_reg = False
    checkpoint_windows = False

    def __init__(
        self,
        embed_dim: int,
        hnode_dim: int = 64,
        rhs_latent_dim: int = 128,
        rhs_num_blocks: int = 2,
        rhs_num_heads: int = 4,
        dt: float = 0.1,
        cells_per_window: int = 5,
        max_iters: int = 100,
        tol: float = 1e-12,
        linear_solver: str = "dense",
        pca_lift_path: Optional[str] = None,
        z_dim: Optional[int] = None,
        pca_lift_scope: str = "token",
        n_tokens: Optional[int] = None,
        lift_hidden: Optional[int] = None,
    ):
        super().__init__()
        self.hnode_dim = hnode_dim
        self.dt = dt
        self.cells = cells_per_window
        self.lift_project = _LiftProject(embed_dim, hnode_dim, pca_lift_path, scope=pca_lift_scope, n_tokens=n_tokens, hidden=lift_hidden)
        self.rhs = HNODERHS(
            problem_dim=hnode_dim,
            latent_dim=rhs_latent_dim,
            num_blocks=rhs_num_blocks,
            num_heads=rhs_num_heads,
            activation=nn.Tanh(),
            z_dim=z_dim,
        ).double()
        self._solver_kwargs = dict(
            delta_t=dt * cells_per_window,
            N_t=cells_per_window + 1,
            num_fields=hnode_dim,
            num_training_rollouts=1,
            max_iters=max_iters,
            tol=tol,
            verbose=False,
            backprop_type="matrix_free",
            use_manual_jacobian=True,
            use_sparse_solver=False,  # cuDSS path is NVIDIA-only
            use_cpu_solver=False,
            linear_solver=linear_solver,
        )
        self.solver = None
        self._solver_device = None
        self._newton_calls = 0
        self._window_stats = []

    def _ensure_solver(self, device):
        # HybridNODESolver keys all of its internal (partly lazily built)
        # tensors off the device given at construction, so build it on the
        # real device rather than moving it afterwards.
        if next(self.rhs.parameters()).dtype != torch.float64:
            self.rhs.double()
        if self.solver is not None and self._solver_device == device:
            return
        self.solver = HybridNODESolver(self.rhs, device=device, **self._solver_kwargs)
        self.solver.store_last_jacobian = False
        self._solver_device = device
        # Count residual/Jacobian evaluations: a window that takes k Newton
        # steps makes k+1 of them (the last one is the differentiable final step).
        evaluate = self.solver._compute_J_and_residual

        def counted(*args, **kwargs):
            self._newton_calls += 1
            return evaluate(*args, **kwargs)

        self.solver._compute_J_and_residual = counted

    def _solve_window(self, J, u, cond):
        # MATH SDPA: the final Newton step differentiates through
        # vmap(jacrev(N_theta)); fused attention kernels lack that double
        # backward.
        self._newton_calls = 0
        if self.checkpoint_windows and torch.is_grad_enabled():
            # Keep only (J, u) per window in the forward pass and re-solve the
            # window with autograd during backward: peak memory is one window's
            # graph instead of every window's (N_theta's per-token Jacobian graph
            # is several GiB at 588 tokens). Reentrant checkpoint: functorch's
            # vmap/jacrev inside N_theta does not support saved-tensor hooks.
            # The dummy input makes sure N_theta's parameters get gradients when
            # neither J nor u requires grad (first window from a frozen encoder).
            dummy = torch.ones((), device=J.device, requires_grad=True)
            params = torch.utils.checkpoint.checkpoint(
                self._timestep_params, J, u, cond, dummy, use_reentrant=True
            )
        else:
            params = self._timestep_params(J, u, cond)
        n_t = self.cells + 1
        p = params.reshape(params.shape[0], self.hnode_dim, -1).transpose(-2, -1)
        if not torch.is_grad_enabled():
            self.last_window_resid = self._max_residual(params, p, J, u, cond)
        penalty = None
        if self.stiffness_reg and self.training and torch.is_grad_enabled():
            penalty = self._stiffness_penalty(p, cond)
        self._window_stats.append((self._newton_calls - 1, penalty))
        cells = p[:, n_t : 2 * n_t - 1, :]
        return p[:, n_t - 1, :], p[:, -1, :], cells

    def _stiffness_penalty(self, p, cond):
        """Hutchinson estimate of ||h^2 dN/du||_F^2 + ||h dN/dJ||_F^2 at the
        solved window states, per cell, averaged over tokens and cells.

        N_theta's Jacobian sets how far the window's solution is from the
        solver's initial guess (free motion, N = 0) and how quickly Newton's
        linearisation goes stale; scaled by the cell size it is dimensionless
        (h^2 for the u' = J, J' = -N second-order structure). For a random
        probe v, E||J^T v||^2 = ||J||_F^2, so one extra vector-Jacobian product
        per window suffices. States are detached: this shapes N_theta, not the
        trajectory.
        """
        n_t, h = self.cells + 1, self.dt
        J_hat = p[:, :n_t].detach().requires_grad_(True)
        u_hat = p[:, n_t:-2].detach().requires_grad_(True)
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            forcing = self.rhs(J_hat, u_hat, cond, forcing_only=True)
            probe = torch.randn_like(forcing)
            g_J, g_u = torch.autograd.grad(forcing, (J_hat, u_hat), probe, create_graph=True)
        # g_u: (tokens, cells, F); g_J: (tokens, nodes, F). Sum each token's
        # squares, then average over tokens and cells.
        u_term = (h * h * g_u).square().sum((-2, -1)).mean()
        J_term = (h * g_J).square().sum((-2, -1)).mean()
        return (u_term + J_term) / (n_t - 1)

    def pop_window_stats(self):
        """(mean Newton iterations, mean stiffness penalty or None) over the
        windows solved since the last call; clears them."""
        stats, self._window_stats = self._window_stats, []
        if not stats:
            return None, None
        iters = sum(s[0] for s in stats) / len(stats)
        pens = [s[1] for s in stats if s[1] is not None]
        return iters, (torch.stack(pens).mean() if pens else None)

    def _timestep_params(self, J, u, cond, _dummy=None):
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            params, _ = self.solver._timestep(J, u, z=cond, use_cpu_solver=False)
        return params

    def _max_residual(self, params, p, J_init, u_init, cond):
        """max |H(p)| over tokens for a solved window (inference only): the
        solver does not report its final residual. One Jacobian-free N_theta
        forward, same formula as HybridNODESolver._compute_J_and_residual."""
        s, n_t = self.solver, self.cells + 1
        forcing = self.rhs(p[:, :n_t], p[:, n_t:-2], cond, forcing_only=True)
        nonlin = torch.cat(
            [torch.zeros_like(p[:, :n_t]), s.M_p0 @ forcing, torch.zeros_like(p[:, -2:])], dim=1
        )
        b = torch.zeros_like(p)
        b[:, -2], b[:, -1] = J_init, u_init
        H = s.apply_A(params) + (nonlin - b).transpose(-2, -1).reshape(
            params.shape[0], -1
        )
        return float(H.abs().max())

    def forward(self, z, state=None, z_prev=None, cond=None):
        # Lightning runs predict/validate/test under torch.inference_mode(),
        # where N_theta's vmap(jacrev) Jacobian comes out wrong: Newton then
        # wanders (max|H| ~0.1-1 after 60+ iterations) instead of converging
        # quadratically as it does under no_grad (~5 iterations). Solve outside
        # inference mode, keeping the caller's grad mode; inference tensors
        # cannot enter autograd, so clone the inputs first.
        if torch.is_inference_mode_enabled():
            grad = torch.is_grad_enabled()
            with torch.inference_mode(False), torch.set_grad_enabled(grad):
                z = z.clone()
                if isinstance(z_prev, (list, tuple)):
                    z_prev = [x.clone() for x in z_prev]
                elif z_prev is not None:
                    z_prev = z_prev.clone()
                cond = None if cond is None else cond.clone()
                if state is not None:
                    state = tuple(t.clone() for t in state)
                return self._forward(z, state, z_prev, cond)
        return self._forward(z, state, z_prev, cond)

    def _forward(self, z, state, z_prev, cond):
        B, N, E = z.shape
        dtype = z.dtype
        self._ensure_solver(z.device)
        c = _per_token_cond(cond, self.lift_project.states_per_sample(N)) if self.rhs.z_dim is not None else None
        if c is not None:
            c = c.double()
        if state is None:
            u, J, mid = _second_order_init(self.lift_project, z, z_prev, self.dt)
            u, J = u.double(), J.double()
            queue = u.new_zeros(u.shape[0], 0, self.hnode_dim)
            skip = 1 if mid else 0
        else:
            J, u, queue = state
            skip = 0
        while queue.shape[1] < skip + 1:
            J, u, cells = self._solve_window(J, u, c)
            queue = torch.cat([queue, cells], dim=1)
        out = queue[:, skip]
        queue = queue[:, skip + 1 :]
        z_next = self.lift_project.project_z(out.to(dtype), B, N, E)
        return z_next, (J, u, queue)


class PatchEmbed3D(nn.Module):
    def __init__(self, in_chans: int, embed_dim: int, patch_size=(8, 12, 6)):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv3d(
            in_channels=in_chans,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def pad_input(self, x: torch.Tensor):
        _, _, D, H, W = x.shape
        pz, px, py = self.patch_size

        D_pad = (pz - D % pz) % pz
        H_pad = (px - H % px) % px
        W_pad = (py - W % py) % py

        x = F.pad(x, (0, W_pad, 0, H_pad, 0, D_pad))
        return x, (D, H, W), (D + D_pad, H + H_pad, W + W_pad)

    def forward(self, x: torch.Tensor):
        x, original_shape, padded_shape = self.pad_input(x)
        x = self.proj(x)  # (B, E, Dz, Dx, Dy)
        grid_shape = x.shape[2:]
        x = x.flatten(2).transpose(1, 2)  # (B, N, E)
        return x, grid_shape, original_shape, padded_shape


class SeparablePatchEmbed3D(nn.Module):
    """
    Physically-motivated factorized patch embedding that separates the two
    distinct spatial axes in GX data:

      Stage 1 — theta only (real-space field line, locality is physical):
        Conv3d(C → mid_dim, kernel=(pz,1,1), stride=(pz,1,1))
        → (B, mid_dim, Nz, kx, ky)

      Stage 2 — (kx, ky) only (Fourier modes, grouped but not locally mixed):
        Conv3d(mid_dim → E, kernel=(1,px,py), stride=(1,px,py))
        → (B, E, Nz, Nx, Ny)

    The two-stage factorization explicitly prevents the theta convolution kernel
    from mixing information across kx/ky Fourier modes, and vice-versa.
    Token count, grid_shape, and the PatchDecode3D decoder are all identical
    to PatchEmbed3D — the two embeddings are drop-in compatible.
    """

    def __init__(
        self,
        in_chans: int,
        embed_dim: int,
        patch_size=(8, 12, 6),
        mid_dim: Optional[int] = None,
    ):
        super().__init__()
        self.patch_size = patch_size
        pz, px, py = patch_size
        if mid_dim is None:
            mid_dim = embed_dim // 2

        # Stage 1: patch along theta (field-line direction only). The modules
        # keep their kz_* names (the axis used to be called kz) so existing
        # checkpoints' state-dict keys still match.
        self.kz_proj = nn.Conv3d(
            in_chans, mid_dim, kernel_size=(pz, 1, 1), stride=(pz, 1, 1)
        )
        self.kz_norm = nn.LayerNorm(mid_dim)

        # Stage 2: aggregate (kx, ky) modes within each perpendicular patch
        self.kxy_proj = nn.Conv3d(
            mid_dim, embed_dim, kernel_size=(1, px, py), stride=(1, px, py)
        )

    def pad_input(self, x: torch.Tensor):
        _, _, D, H, W = x.shape
        pz, px, py = self.patch_size
        D_pad = (pz - D % pz) % pz
        H_pad = (px - H % px) % px
        W_pad = (py - W % py) % py
        x = F.pad(x, (0, W_pad, 0, H_pad, 0, D_pad))
        return x, (D, H, W), (D + D_pad, H + H_pad, W + W_pad)

    def forward(self, x: torch.Tensor):
        x, original_shape, padded_shape = self.pad_input(x)

        # Stage 1: theta patching — each (kx, ky) mode processed independently
        x = self.kz_proj(x)  # (B, mid_dim, Nz, kx, ky)
        # LayerNorm over mid_dim at each (Nz, kx, ky) position
        x = x.permute(0, 2, 3, 4, 1).contiguous()  # (B, Nz, kx, ky, mid_dim)
        x = self.kz_norm(x)
        x = x.permute(0, 4, 1, 2, 3).contiguous()  # (B, mid_dim, Nz, kx, ky)

        # Stage 2: (kx, ky) aggregation — each theta patch processed independently
        x = self.kxy_proj(x)  # (B, E, Nz, Nx, Ny)

        grid_shape = x.shape[2:]
        x = x.flatten(2).transpose(1, 2)  # (B, N, E)
        return x, grid_shape, original_shape, padded_shape


class PatchDecode3D(nn.Module):
    def __init__(self, embed_dim: int, out_chans: int, patch_size=(8, 12, 6)):
        super().__init__()
        self.patch_size = patch_size
        self.out_chans = out_chans
        patch_volume = patch_size[0] * patch_size[1] * patch_size[2]
        self.proj = nn.Linear(embed_dim, out_chans * patch_volume)

    def forward(self, x: torch.Tensor, grid_shape, crop_shape):
        B, N, E = x.shape
        Dz, Dx, Dy = grid_shape
        pz, px, py = self.patch_size

        x = self.proj(x)
        x = x.view(B, Dz, Dx, Dy, self.out_chans, pz, px, py)
        x = x.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
        x = x.view(B, self.out_chans, Dz * pz, Dx * px, Dy * py)

        D, H, W = crop_shape
        x = x[:, :, :D, :H, :W]
        return x


class TransformerBlock(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.block = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SpatialEncoder(nn.Module):
    def __init__(
        self,
        embed_dim=192,
        depth=2,
        num_heads=6,
        mlp_ratio=4.0,
        dropout=0.0,
        use_activation_checkpointing=False,
    ):
        super().__init__()
        self.use_activation_checkpointing = use_activation_checkpointing
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            if self.use_activation_checkpointing and self.training:
                x = checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        return self.norm(x)


class TemporalEncoder(nn.Module):
    def __init__(
        self,
        embed_dim=192,
        depth=2,
        num_heads=6,
        mlp_ratio=4.0,
        dropout=0.0,
        max_len=256,
        use_activation_checkpointing=False,
    ):
        super().__init__()
        self.use_activation_checkpointing = use_activation_checkpointing
        self.time_pe = SinusoidalPositionalEncoding(embed_dim, max_len=max_len)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout)
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor, sigma_emb: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.time_pe(x)
        if sigma_emb is not None:
            # sigma_emb: (B, T, E) -> broadcast over the spatial-token axis folded
            # into the batch dim here (x is (B*N, T, E)).
            N = x.shape[0] // sigma_emb.shape[0]
            x = x + sigma_emb.repeat_interleave(N, dim=0)
        for blk in self.blocks:
            if self.use_activation_checkpointing and self.training:
                x = checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        return self.norm(x)


class VelocityEncoder(nn.Module):
    """
    Attention across the Nm×Nl Hermite-Laguerre velocity-coefficient axis.

    Each spatial token z (B, N, E) is projected into Nm×Nl sub-tokens of
    dimension vel_dim, self-attention is applied over those 64 velocity modes,
    and the result is projected back to E and added as a residual.

    This lets the model learn Hermite-Laguerre coupling explicitly:
    how G[m, l] is driven by G[m±1, l] (parallel streaming) and G[m, l±1]
    (FLR/gyroaveraging), without any change to the spatial or temporal stages.

    Sequence length for attention: Nm × Nl = 64 (very cheap).
    """

    def __init__(
        self,
        embed_dim: int,
        Nm: int,
        Nl: int,
        vel_dim: int = 32,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        depth: int = 1,
        use_activation_checkpointing: bool = False,
    ):
        super().__init__()
        self.n_vel = Nm * Nl
        self.vel_dim = vel_dim
        self.use_activation_checkpointing = use_activation_checkpointing

        # Bottleneck: E → n_vel separate velocity tokens of size vel_dim
        self.to_vel = nn.Linear(embed_dim, self.n_vel * vel_dim)
        # Learnable (m, l) positional embedding — analogous to spatial_pos
        self.vel_pos = nn.Parameter(torch.zeros(1, self.n_vel, vel_dim))
        nn.init.trunc_normal_(self.vel_pos, std=0.02)
        # Transformer blocks over the 64-token velocity sequence
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(vel_dim, num_heads, mlp_ratio, dropout)
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(vel_dim)
        # Project back from velocity token space to embed_dim
        self.from_vel = nn.Linear(self.n_vel * vel_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N, E)
        B, N, E = x.shape

        v = self.to_vel(x)  # (B, N, n_vel*vel_dim)
        v = v.view(B * N, self.n_vel, self.vel_dim)  # (B*N, 64, vel_dim)
        v = v + self.vel_pos  # add (m,l) positional embedding

        for blk in self.blocks:
            if self.use_activation_checkpointing and self.training:
                v = checkpoint(blk, v, use_reentrant=False)
            else:
                v = blk(v)
        v = self.norm(v)

        v = v.view(B, N, self.n_vel * self.vel_dim)  # (B, N, n_vel*vel_dim)
        return x + self.from_vel(v)  # residual add → (B, N, E)


class GainHead(nn.Module):
    """
    Predicts per-(species, m, l) log-amplitude gain from the spatial token context.

    Pools over spatial tokens → lightweight MLP → (B, Nsp, Nm, Nl) log_gain.
    Applied in _forward_with_residual after residual addition:
      pred = (decoder_out [+ x_in_last]) * exp(log_gain).view(B, Nsp, Nm, Nl, 1,1,1,1)
    Applying gain after residual ensures it targets absolute G amplitude, not delta scale.
    """

    def __init__(self, embed_dim: int, n_species: int, Nm: int, Nl: int):
        super().__init__()
        self.n_species = n_species
        self.Nm = Nm
        self.Nl = Nl
        self.net = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, n_species * Nm * Nl),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(
            self.net[-1].bias
        )  # initialise to zero gain (exp(0)=1, no scaling)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z.mean(dim=1)).view(
            -1, self.n_species, self.Nm, self.Nl
        )  # (B, Nsp, Nm, Nl)


def _resolve_ntheta(ntheta, kz):
    """Size of the field-line axis (GX's theta grid; "Nz" in its files).

    This axis is real space along the magnetic field line, not a Fourier
    mode; it used to be called kz. kz is still accepted as an alias so the
    configs of earlier runs load; given both, they must agree.
    """
    if kz is None:
        return 96 if ntheta is None else ntheta
    if ntheta is not None and ntheta != kz:
        raise ValueError(f"ntheta={ntheta} and its deprecated alias kz={kz} disagree")
    return kz


class LatentBottleneck(nn.Module):
    """Compact latent state between encoder and decoder (bottleneck_dim > 0).

    compress: n_queries learned queries cross-attend to the encoder's N tokens,
    then a linear map takes the (n_queries x E) result to dim numbers u — the
    whole frame's state, and the only path to the decoder.
    expand: u (plus an optional geometry embedding, the run's static
    description) becomes n_queries memory tokens; N learned token queries
    cross-attend to them, followed by `depth` transformer blocks, giving the
    (N, E) tokens the existing decode path takes.
    predictor: a linear map (u(t), u(t-1)) -> u(t+1) trained alongside, for the
    latent-predictability loss (LitGXViT.latent_pred_weight).
    """

    def __init__(self, embed_dim, n_tokens, dim, n_queries=8, num_heads=8, depth=2,
                 mlp_ratio=4.0, dropout=0.0, n_geo=None, df=False):
        super().__init__()
        self.dim = dim
        # diffusion forcing on the latent (joint training): expand() takes the noise level sigma of the latent it is
        # given (in units of the latent's per-dimension std) as a conditioning embedding on the memory tokens, next to the geometry;
        # NoiseLevelEmbedding is zero-initialized and embeds sigma=None / 0 as a no-op, so checkpoints without df and the consumers'
        # expand(u, geo) calls (sigma=None) are unchanged. Training corrupts u with sigma eps (LitGXViT._bottleneck_step, df_latent_noise).
        self.sigma_embed = NoiseLevelEmbedding(embed_dim) if df else None
        self.queries = nn.Parameter(torch.zeros(1, n_queries, embed_dim))
        nn.init.trunc_normal_(self.queries, std=0.02)
        self.attn_in = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_kv = nn.LayerNorm(embed_dim)
        self.norm_q = nn.LayerNorm(embed_dim)
        self.to_u = nn.Linear(n_queries * embed_dim, dim)
        self.from_u = nn.Linear(dim, n_queries * embed_dim)
        self.geo = GeometryEmbedding(n_geo, embed_dim) if n_geo else None
        self.token_queries = nn.Parameter(torch.zeros(1, n_tokens, embed_dim))
        nn.init.trunc_normal_(self.token_queries, std=0.02)
        self.attn_out = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_mem = nn.LayerNorm(embed_dim)
        self.mlp_out = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, int(embed_dim * mlp_ratio)),
                                     nn.GELU(), nn.Linear(int(embed_dim * mlp_ratio), embed_dim))
        self.blocks = nn.ModuleList([TransformerBlock(embed_dim, num_heads, mlp_ratio, dropout) for _ in range(depth)])
        self.predictor = nn.Linear(2 * dim, dim)
        self.n_queries = n_queries
        self.xi_head = None  # optional noise head (add_noise_head), the generative decoder of PROB-PLAN.md 2.3

    def add_noise_head(self, n_xi: int):
        """Add the noise head xi (B, n_xi) -> n_queries memory tokens (PROB-PLAN.md 2.3), AFTER the
        strict checkpoint load: weight std 0.02 (not zero: the spread term of a proper score needs a
        gradient at step 0), zero bias. expand(u, geo) is unchanged while xi is None."""
        E = self.from_u.out_features // self.n_queries
        head = nn.Linear(n_xi, self.n_queries * E)
        nn.init.normal_(head.weight, std=0.02)
        nn.init.zeros_(head.bias)
        self.xi_head = head.to(self.from_u.weight.device, self.from_u.weight.dtype)
        return self.xi_head

    def compress(self, tokens):
        """(B, N, E) -> u (B, dim)."""
        B = tokens.shape[0]
        kv = self.norm_kv(tokens)
        q = self.norm_q(self.queries.expand(B, -1, -1))
        h, _ = self.attn_in(q, kv, kv, need_weights=False)
        return self.to_u((h + self.queries).reshape(B, -1))

    def expand(self, u, geo=None, xi=None, sigma=None):
        """u (B, dim) [+ geo (B, n_geo)] [+ xi (B, n_xi) noise, needs add_noise_head] [+ sigma (B,) noise level of u, df only] -> tokens (B, N, E)."""
        B = u.shape[0]
        mem = self.from_u(u).view(B, self.n_queries, -1)
        if self.geo is not None:
            if geo is None:
                raise ValueError("bottleneck_geo=True needs geometry (meta['geo']) in the batch")
            mem = mem + self.geo(geo).unsqueeze(1)
        if self.sigma_embed is not None:
            s = None if sigma is None else sigma.reshape(B, 1).to(mem.dtype)
            mem = mem + self.sigma_embed(s, shape=(B, 1), device=mem.device, dtype=mem.dtype)  # (B, 1, E) over the memory tokens
        elif sigma is not None and bool((sigma != 0).any()):
            raise ValueError("expand(sigma=...) needs a bottleneck built with df=True (model.df_latent_noise)")
        if xi is not None:
            if self.xi_head is None:
                raise ValueError("expand(xi=...) needs LatentBottleneck.add_noise_head(n_xi) first")
            mem = mem + self.xi_head(xi).view(B, self.n_queries, -1)
        mem = self.norm_mem(mem)
        q = self.token_queries.expand(B, -1, -1)
        h, _ = self.attn_out(q, mem, mem, need_weights=False)
        x = q + h
        x = x + self.mlp_out(x)
        for blk in self.blocks:
            x = blk(x)
        return x


# ----------------------------------------------------------------------------------------------------------------------
# Swin backbone (GyroSwin-like, 2026-10-22, AES side experiment aesw-XS): the AE's patch embed / decode pair replaced by a
# hierarchical windowed-attention encoder / decoder in real space, following GyroSwin (arXiv 2510.07314): spectral (kx, ky)
# to real (x, y) by an inverse FFT with the zonal (ky = 0) part in its own channels, shifted-window attention over
# (theta, x, y) at a fine level, patch merging (2x per axis, width doubled) to the token level the rest of StellarFormer
# sees (spatial / temporal encoders, bottleneck, velocity encoder), and the mirror (patch expansion, windowed blocks,
# patch decode, FFT back). Velocity (m, l) and species stay channels (GyroSwin attends over v_par, mu; our velocity
# encoder couples (m, l) at the token level). Everything else (losses, loader, encode / compress / expand / decode and the
# consumers' loaders, which read model.patch_embed.patch_size for the token grid) is unchanged: the embed module's
# patch_size is the EFFECTIVE patch at the merged level.
# ----------------------------------------------------------------------------------------------------------------------
class SpectralRealLayout(nn.Module):
    """Parameter-free, exactly invertible map between the AE's spectral channels and GyroSwin's real-space channels.

    to_real:     (B, M * 2 [re, im], theta, kx sorted, ky)  ->  (B, M * 4 [zonal re, zonal im, rest re, rest im], theta, x, y)
    to_spectral: the inverse.
    M = Nsp * Nm * Nl (channel order (sp, m, l, ri), StellarFormer.encode's). kx goes to FFT order (ifftshift), the zonal
    column (ky = 0) is inverse-transformed over kx alone and broadcast over y, the rest (ky = 0 zeroed) by a complex
    inverse FFT over (kx, ky) (the half-spectrum ky axis is transformed as is, as stellargx/gx_layout.py's complex layout:
    not a physical field but a unitary, invertible change of basis). norm "ortho" keeps the variance. float32 inside.
    """

    def to_real(self, x):
        B, C, th, nkx, nky = x.shape
        x = x.float().view(B, C // 2, 2, th, nkx, nky)
        G = torch.complex(x[:, :, 0], x[:, :, 1])
        G = torch.fft.ifftshift(G, dim=-2)
        zf = torch.fft.ifft(G[..., 0], dim=-1, norm="ortho")  # (B, M, th, x)
        rest = torch.cat([torch.zeros_like(G[..., :1]), G[..., 1:]], dim=-1)
        rr = torch.fft.ifft2(rest, dim=(-2, -1), norm="ortho")  # (B, M, th, x, y)
        zfb = zf.unsqueeze(-1).expand(-1, -1, -1, -1, nky)
        out = torch.stack([zfb.real, zfb.imag, rr.real, rr.imag], dim=2)  # (B, M, 4, th, x, y)
        return out.reshape(B, C * 2, th, nkx, nky)

    chans = 4  # real-space channels per spectral mode (sp, m, l)

    @staticmethod
    def ny(nky):
        return nky

    def to_spectral(self, r):
        B, C4, th, nx, ny = r.shape
        r = r.float().view(B, C4 // 4, 4, th, nx, ny)
        # zonal column = the mean over the ny broadcast copies; forward value unchanged, but the gradient reaching each copy is scaled
        # from 1/ny to 1/sqrt(ny) (aesw-XS learned the zonal flow ~40x slower than the rest and ended with 2% of its share, 2026-10-22)
        zm = torch.complex(r[:, :, 0], r[:, :, 1]).mean(-1)  # (B, M, th, x)
        s = math.sqrt(ny)
        zf = zm * s - (zm * (s - 1)).detach()
        rest = torch.complex(r[:, :, 2], r[:, :, 3])
        G = torch.fft.fft2(rest, dim=(-2, -1), norm="ortho")
        G0 = torch.fft.fft(zf, dim=-1, norm="ortho")
        G = torch.cat([G0.unsqueeze(-1), G[..., 1:]], dim=-1)
        G = torch.fft.fftshift(G, dim=-2)
        out = torch.stack([G.real, G.imag], dim=2)  # (B, M, 2, th, kx, ky)
        return out.reshape(B, C4 // 2, th, nx, ny)


class PhysicalRealLayout(nn.Module):
    """The PHYSICAL real-space field (aesw-XS3 / aeswdf-XS2, 2026-10-23): GX stores the half ky spectrum of a real field, so the
    field is the Hermitian inverse FFT, f(x, y) = irfft2(G) over (kx, ky) with ky the half axis (ny = 2 nky - 1 points, no
    Nyquist bin), one REAL channel per mode (sp, m, l): (B, M * 2 [re, im], theta, kx sorted, ky) -> (B, M, theta, x, y).
    The zonal column (ky = 0) is part of the same transform (GX's ky = 0 column is Hermitian in kx to 4e-4, checked on a
    Campaign 3 frame; its kx = 0 mode is zero), so no separate zonal channels and no gradient trick. to_spectral is rfft2
    (exact inverse for a real field). norm "ortho". Against SpectralRealLayout, whose complex iFFT treats the half ky axis
    as a full one (a unitary basis change, not the physical field), the field here has the physical phase relations
    between modes, which the heat flux (sum over ky of ky Im(conj(phi) G)) depends on."""

    chans = 1

    @staticmethod
    def ny(nky):
        return 2 * nky - 1

    def to_real(self, x):
        B, C, th, nkx, nky = x.shape
        x = x.float().view(B, C // 2, 2, th, nkx, nky)
        G = torch.complex(x[:, :, 0], x[:, :, 1])
        G = torch.fft.ifftshift(G, dim=-2)
        return torch.fft.irfft2(G, s=(nkx, 2 * nky - 1), dim=(-2, -1), norm="ortho")  # (B, M, th, x, y)

    def to_spectral(self, r):
        B, M, th, nx, ny = r.shape
        G = torch.fft.rfft2(r.float(), dim=(-2, -1), norm="ortho")  # (B, M, th, kx, ky), ky = ny // 2 + 1
        G = torch.fft.fftshift(G, dim=-2)
        out = torch.stack([G.real, G.imag], dim=2)
        return out.reshape(B, 2 * M, th, nx, G.shape[-1])


class HybridRealLayout(nn.Module):
    """Physical field for the non-zonal modes plus explicit zonal channels (aesw-XS5 / aeswdf-XS4, 2026-10-23): gate aesw-XS4 showed the
    physical layout gets the flux signs right (Q_i 1.00) but loses the zonal flow (share 0.01, as aesw-XS did), while the complex layout
    with the broadcast zonal channels and the sqrt(ny) gradient scaling kept it (aesw-XS2: 0.69). Channels per mode: [zonal re, zonal im]
    broadcast over y (SpectralRealLayout's convention, gradient scaling in to_spectral) and the Hermitian irfft2 of the spectrum with the
    ky = 0 column zeroed (PhysicalRealLayout's convention): (B, M * 2, theta, kx sorted, ky) -> (B, M * 3, theta, x, y), y = 2 nky - 1."""

    chans = 3

    @staticmethod
    def ny(nky):
        return 2 * nky - 1

    def to_real(self, x):
        B, C, th, nkx, nky = x.shape
        ny = 2 * nky - 1
        x = x.float().view(B, C // 2, 2, th, nkx, nky)
        G = torch.complex(x[:, :, 0], x[:, :, 1])
        G = torch.fft.ifftshift(G, dim=-2)
        zf = torch.fft.ifft(G[..., 0], dim=-1, norm="ortho")  # (B, M, th, x)
        rest = torch.cat([torch.zeros_like(G[..., :1]), G[..., 1:]], dim=-1)
        rr = torch.fft.irfft2(rest, s=(nkx, ny), dim=(-2, -1), norm="ortho")  # (B, M, th, x, y) real
        zfb = zf.unsqueeze(-1).expand(-1, -1, -1, -1, ny)
        out = torch.stack([zfb.real, zfb.imag, rr], dim=2)  # (B, M, 3, th, x, y)
        return out.reshape(B, 3 * (C // 2), th, nkx, ny)

    def to_spectral(self, r):
        B, C3, th, nx, ny = r.shape
        M = C3 // 3
        r = r.float().view(B, M, 3, th, nx, ny)
        zm = torch.complex(r[:, :, 0], r[:, :, 1]).mean(-1)  # (B, M, th, x)
        s = math.sqrt(ny)
        zf = zm * s - (zm * (s - 1)).detach()  # forward unchanged, gradient per copy 1/sqrt(ny) instead of 1/ny
        G = torch.fft.rfft2(r[:, :, 2], dim=(-2, -1), norm="ortho")  # (B, M, th, kx, nky)
        G0 = torch.fft.fft(zf, dim=-1, norm="ortho")
        G = torch.cat([G0.unsqueeze(-1), G[..., 1:]], dim=-1)
        G = torch.fft.fftshift(G, dim=-2)
        out = torch.stack([G.real, G.imag], dim=2)
        return out.reshape(B, 2 * M, th, nx, G.shape[-1])


def _swin_layout(name):
    if name == "complex":
        return SpectralRealLayout()
    if name == "physical":
        return PhysicalRealLayout()
    if name == "hybrid":
        return HybridRealLayout()
    raise ValueError(f"swin_layout must be 'complex', 'physical' or 'hybrid', got {name!r}")


def _swin_effective_patch(p1, grid1, spectral_shape):
    """The effective patch of the MERGED grid in spectral-axis units: integers p with ceil(axis / p) == ceil(grid1 / 2) on every
    axis (the consumers' token-grid formula, stoch_decoder / latent_hnode read model.patch_embed.patch_size). 2 p1 on an axis
    the layout keeps; on the physical layout's doubled y axis the smallest integer that reproduces the merged grid."""
    out = []
    for p, g1, n in zip(p1, grid1, spectral_shape):
        g2 = math.ceil(g1 / 2)
        cands = [q for q in range(1, n + 1) if math.ceil(n / q) == g2]
        if not cands:
            raise ValueError(f"no integer patch reproduces the merged grid {g2} on an axis of {n} (fine patch {p}, fine grid {g1})")
        out.append(2 * p if 2 * p in cands else cands[0])
    return tuple(out)


def _pad_grid(x, mult):
    """x (B, D, H, W, C): zero-pad D, H, W up to multiples of mult (a 3-tuple); returns x, (Dp, Hp, Wp)."""
    _, D, H, W, _ = x.shape
    pd, ph, pw = ((m - s % m) % m for s, m in zip((D, H, W), mult))
    if pd or ph or pw:
        x = F.pad(x, (0, 0, 0, pw, 0, ph, 0, pd))
    return x, (D + pd, H + ph, W + pw)


def _window_partition(x, ws):
    """(B, D, H, W, C) -> (B * nW, wd * wh * ww, C), D, H, W multiples of ws."""
    B, D, H, W, C = x.shape
    wd, wh, ww = ws
    x = x.view(B, D // wd, wd, H // wh, wh, W // ww, ww, C)
    return x.permute(0, 1, 3, 5, 2, 4, 6, 7).reshape(-1, wd * wh * ww, C)


def _window_reverse(w, ws, B, D, H, W):
    wd, wh, ww = ws
    x = w.view(B, D // wd, H // wh, W // ww, wd, wh, ww, -1)
    return x.permute(0, 1, 4, 2, 5, 3, 6, 7).reshape(B, D, H, W, -1)


class SwinBlock3D(nn.Module):
    """One (shifted-)window attention block over a (D, H, W) token grid, pre-norm, as Swin / Video Swin / GyroSwin's
    W-MSA and SW-MSA: tokens (B, N, C) in grid order; the grid is padded to the window, cyclically rolled by `shift`
    (per axis: ws // 2, or 0 on an axis with a single window), attended within windows with the standard region mask,
    rolled back and cropped. No relative position bias (the embed adds an absolute one)."""

    def __init__(self, dim, num_heads, window, shift, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        self.dim, self.num_heads, self.window, self.shift = dim, num_heads, tuple(window), tuple(shift)
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(), nn.Linear(int(dim * mlp_ratio), dim))
        self.dropout = dropout
        self._mask_cache = {}

    def _mask(self, Dp, Hp, Wp, sh, device):
        """Region mask of the EFFECTIVE shift sh (an axis with a single window is not shifted and not split)."""
        key = (Dp, Hp, Wp, sh, str(device))
        if key in self._mask_cache:
            return self._mask_cache[key]
        ws = self.window
        m = torch.zeros(1, Dp, Hp, Wp, 1, device=device)
        cnt = 0
        for d in (slice(0, -ws[0]), slice(-ws[0], -sh[0]), slice(-sh[0], None)) if sh[0] else (slice(None),):
            for h in (slice(0, -ws[1]), slice(-ws[1], -sh[1]), slice(-sh[1], None)) if sh[1] else (slice(None),):
                for w in (slice(0, -ws[2]), slice(-ws[2], -sh[2]), slice(-sh[2], None)) if sh[2] else (slice(None),):
                    m[:, d, h, w, :] = cnt
                    cnt += 1
        mw = _window_partition(m, ws).squeeze(-1)  # (nW, L)
        mask = (mw[:, None, :] != mw[:, :, None]).float() * -1e4  # (nW, L, L)
        self._mask_cache[key] = mask
        return mask

    def forward(self, x, grid):
        B, N, C = x.shape
        D, H, W = grid
        h = self.norm1(x).view(B, D, H, W, C)
        h, (Dp, Hp, Wp) = _pad_grid(h, self.window)
        sh = tuple(s if p > w else 0 for s, p, w in zip(self.shift, (Dp, Hp, Wp), self.window))
        if any(sh):
            h = torch.roll(h, shifts=(-sh[0], -sh[1], -sh[2]), dims=(1, 2, 3))
        w = _window_partition(h, self.window)  # (B * nW, L, C)
        L = w.shape[1]
        qkv = self.qkv(w).view(w.shape[0], L, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B * nW, heads, L, hd)
        mask = None
        if any(sh):
            nW = w.shape[0] // B
            mask = self._mask(Dp, Hp, Wp, sh, x.device)[None].expand(B, -1, -1, -1).reshape(B * nW, 1, L, L).to(q.dtype)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0)
        a = self.proj(a.transpose(1, 2).reshape(w.shape[0], L, C))
        h = _window_reverse(a, self.window, B, Dp, Hp, Wp)
        if any(sh):
            h = torch.roll(h, shifts=sh, dims=(1, 2, 3))
        h = h[:, :D, :H, :W].reshape(B, N, C)
        x = x + h
        return x + self.mlp(self.norm2(x))


class SwinStage(nn.Module):
    """`depth` SwinBlock3D in W / SW alternation on a fixed grid."""

    def __init__(self, dim, num_heads, window, depth, mlp_ratio=4.0, dropout=0.0, use_activation_checkpointing=False):
        super().__init__()
        window = tuple(window)
        shift = tuple(w // 2 for w in window)
        self.blocks = nn.ModuleList([SwinBlock3D(dim, num_heads, window, shift if i % 2 else (0, 0, 0), mlp_ratio, dropout)
                                     for i in range(depth)])
        self.use_activation_checkpointing = use_activation_checkpointing

    def forward(self, x, grid):
        for blk in self.blocks:
            if self.use_activation_checkpointing and self.training:
                x = checkpoint(blk, x, grid, use_reentrant=False)
            else:
                x = blk(x, grid)
        return x


class SwinPatchEmbed(nn.Module):
    """GyroSwin-like encoder front end, drop-in for SeparablePatchEmbed3D: (B, C, theta, kx, ky) -> tokens (B, N, E) on the
    MERGED grid, with (grid_shape, original_shape, padded_shape) as the other embeds return. Fine level: real-space
    channels -> Conv3d patch p1 -> + absolute position -> SwinStage (width d1, window w1) ; merge 2 x 2 x 2 (width 2 d1 = E).
    patch_size is the effective patch (2 p1) so that ceil(axis / patch) gives the merged grid (the consumers' formula)."""

    def __init__(self, n_species, Nm, Nl, embed_dim, swin_dim=256, swin_patch=(8, 5, 4), swin_window=(4, 9, 11),
                 swin_depth=2, num_heads=8, mlp_ratio=4.0, dropout=0.0, ntheta=96, kx=83, ky=42,
                 use_activation_checkpointing=False, swin_layout="complex"):
        super().__init__()
        if 2 * swin_dim != embed_dim:
            raise ValueError(f"swin_dim ({swin_dim}) must be embed_dim / 2 ({embed_dim // 2}): patch merging doubles the width")
        self.layout = _swin_layout(swin_layout)
        self.p1 = tuple(swin_patch)
        M = n_species * Nm * Nl
        self.proj = nn.Conv3d(self.layout.chans * M, swin_dim, kernel_size=self.p1, stride=self.p1)
        self.grid1 = tuple(math.ceil(n / p) for n, p in zip((ntheta, kx, self.layout.ny(ky)), self.p1))
        self.patch_size = _swin_effective_patch(self.p1, self.grid1, (ntheta, kx, ky))  # effective patch of the merged tokens, in spectral-axis units
        self.n_tokens1 = int(np.prod(self.grid1))
        self.pos1 = nn.Parameter(torch.zeros(1, self.n_tokens1, swin_dim))
        nn.init.trunc_normal_(self.pos1, std=0.02)
        self.norm_in = nn.LayerNorm(swin_dim)
        self.stage = SwinStage(swin_dim, num_heads, swin_window, swin_depth, mlp_ratio, dropout, use_activation_checkpointing)
        self.merge_norm = nn.LayerNorm(8 * swin_dim)
        self.merge = nn.Linear(8 * swin_dim, embed_dim)
        self.grid2 = tuple(math.ceil(g / 2) for g in self.grid1)
        self.n_tokens = int(np.prod(self.grid2))

    def forward(self, x):
        B, C, th, nkx, nky = x.shape
        original_shape = (th, nkx, nky)
        r = self.layout.to_real(x)
        pz, px, py = self.p1
        ny = r.shape[-1]
        r = F.pad(r, (0, (py - ny % py) % py, 0, (px - nkx % px) % px, 0, (pz - th % pz) % pz))
        padded_shape = tuple(r.shape[2:])
        t = self.proj(r)  # (B, d1, D1, H1, W1)
        grid1 = tuple(t.shape[2:])
        assert grid1 == self.grid1, (grid1, self.grid1)
        t = t.flatten(2).transpose(1, 2)  # (B, N1, d1)
        t = self.norm_in(t) + self.pos1
        t = self.stage(t, grid1)
        d1 = t.shape[-1]
        t = t.view(B, *grid1, d1)
        t, (Dp, Hp, Wp) = _pad_grid(t, (2, 2, 2))
        t = t.view(B, Dp // 2, 2, Hp // 2, 2, Wp // 2, 2, d1).permute(0, 1, 3, 5, 2, 4, 6, 7).reshape(B, -1, 8 * d1)
        t = self.merge(self.merge_norm(t))  # (B, N2, E)
        grid2 = (Dp // 2, Hp // 2, Wp // 2)
        assert grid2 == self.grid2, (grid2, self.grid2)
        return t, grid2, original_shape, padded_shape


class SwinPatchDecode(nn.Module):
    """Mirror of SwinPatchEmbed, drop-in for PatchDecode3D: tokens (B, N2, E) on the merged grid -> expand 2 x 2 x 2 to the
    fine grid (width E / 2) -> + position -> SwinStage -> linear patch decode -> real-space channels -> spectral (B, C, theta, kx, ky)."""

    def __init__(self, n_species, Nm, Nl, embed_dim, swin_dim=256, swin_patch=(8, 5, 4), swin_window=(4, 9, 11),
                 swin_depth=2, num_heads=8, mlp_ratio=4.0, dropout=0.0, ntheta=96, kx=83, ky=42,
                 use_activation_checkpointing=False, swin_layout="complex"):
        super().__init__()
        self.layout = _swin_layout(swin_layout)
        self.p1 = tuple(swin_patch)
        M = n_species * Nm * Nl
        self.out_chans = 2 * M
        self.grid1 = tuple(math.ceil(n / p) for n, p in zip((ntheta, kx, self.layout.ny(ky)), self.p1))
        self.patch_size = _swin_effective_patch(self.p1, self.grid1, (ntheta, kx, ky))
        self.n_tokens1 = int(np.prod(self.grid1))
        self.expand = nn.Linear(embed_dim, 8 * swin_dim)
        self.expand_norm = nn.LayerNorm(swin_dim)
        self.pos1 = nn.Parameter(torch.zeros(1, self.n_tokens1, swin_dim))
        nn.init.trunc_normal_(self.pos1, std=0.02)
        self.stage = SwinStage(swin_dim, num_heads, swin_window, swin_depth, mlp_ratio, dropout, use_activation_checkpointing)
        self.norm_out = nn.LayerNorm(swin_dim)
        self.proj = nn.Linear(swin_dim, self.layout.chans * M * int(np.prod(self.p1)))

    def forward(self, x, grid_shape, crop_shape):
        B, N2, E = x.shape
        D2, H2, W2 = grid_shape
        assert N2 == D2 * H2 * W2, (N2, grid_shape)
        d1 = self.expand.out_features // 8
        t = self.expand(x).view(B, D2, H2, W2, 2, 2, 2, d1).permute(0, 1, 4, 2, 5, 3, 6, 7).reshape(B, 2 * D2, 2 * H2, 2 * W2, d1)
        D1, H1, W1 = self.grid1
        t = t[:, :D1, :H1, :W1].reshape(B, -1, d1)
        t = self.expand_norm(t) + self.pos1
        t = self.stage(t, self.grid1)
        t = self.proj(self.norm_out(t))  # (B, N1, 4M * p1 volume)
        pz, px, py = self.p1
        C4 = self.proj.out_features // (pz * px * py)
        t = t.view(B, D1, H1, W1, C4, pz, px, py).permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(B, C4, D1 * pz, H1 * px, W1 * py)
        th, nkx, nky = crop_shape
        t = t[:, :, :th, :nkx, :self.layout.ny(nky)]
        return self.layout.to_spectral(t)  # (B, 2M, theta, kx, ky)


class StellarFormer(nn.Module):
    """
    Input:  (B, T, Nsp, Nm, Nl, theta, kx, ky, ri)   — all species
    Output: (B, Nsp, Nm, Nl, theta, kx, ky, ri)
    """

    def __init__(
        self,
        n_species=2,
        Nm=16,
        Nl=4,
        ntheta=None,
        kx=83,
        ky=42,
        ri=2,
        patch_size=(8, 12, 6),
        embed_dim=192,
        spatial_depth=2,
        temporal_depth=2,
        velocity_depth=1,
        vel_dim=32,
        vel_num_heads=4,
        num_heads=6,
        mlp_ratio=4.0,
        dropout=0.0,
        max_time=32,
        use_separable_patch_embed=False,
        patch_embed_mid_dim: Optional[int] = None,
        use_activation_checkpointing=False,
        use_gain_head=False,
        use_noise_conditioning=False,
        use_geometry_conditioning=False,
        n_geo=12,
        propagator_type="none",
        koopman_dim=128,
        hnode_dim=64,
        node_dt=0.1,
        pca_lift_path=None,
        pca_lift_scope="token",
        lift_hidden=None,
        hnode_cells=5,
        propagator_geo_cond=False,
        hnode_max_iters=100,
        hnode_tol=1e-12,
        hnode_linear_solver="dense",
        bottleneck_dim=0,
        bottleneck_queries=8,
        bottleneck_depth=2,
        bottleneck_geo=False,
        kz=None,  # deprecated alias of ntheta
        backbone="vit",  # "vit": patch embed / decode of the series; "swin": SwinPatchEmbed / SwinPatchDecode (aesw)
        swin_dim=256,
        swin_patch=(8, 5, 4),
        swin_window=(4, 9, 11),
        swin_depth=2,
        bottleneck_df=False,  # diffusion forcing on the latent: sigma conditioning in LatentBottleneck.expand (LitGXViT.df_latent_noise)
        swin_layout="complex",  # "complex": SpectralRealLayout (aesw-XS / XS2, aeswdf-XS); "physical": PhysicalRealLayout (irfft2, aesw-XS3)
        decode_conj_nonzonal=False,  # decode-time conjugation of the non-zonal (ky > 0) spectrum: the point reflection (x, y) -> (-x, -y) of the
        # non-zonal field, which flips the heat-flux sign and nothing else (spectrum, RMS, zonal column, Q std / ACF unchanged); for the
        # hybrid-layout Swin runs that learned the mirrored flux statistics (aesw-XS5 / aeswdf-XS4; AES 2026-10-25, reproduce/analysis/aes_mirror_check.py)
    ):
        super().__init__()
        self.n_species = n_species
        self.backbone = backbone
        self.decode_conj_nonzonal = bool(decode_conj_nonzonal)
        self.Nm = Nm
        self.Nl = Nl
        self.ntheta = ntheta = _resolve_ntheta(ntheta, kz)
        self.kx = kx
        self.ky = ky
        self.ri = ri
        self.channels = n_species * Nm * Nl * ri
        self.embed_dim = embed_dim

        swin_kw = dict(n_species=n_species, Nm=Nm, Nl=Nl, embed_dim=embed_dim, swin_dim=swin_dim, swin_patch=tuple(swin_patch),
                       swin_window=tuple(swin_window), swin_depth=swin_depth, num_heads=num_heads, mlp_ratio=mlp_ratio,
                       dropout=dropout, ntheta=ntheta, kx=kx, ky=ky, use_activation_checkpointing=use_activation_checkpointing,
                       swin_layout=swin_layout)
        if backbone == "swin":
            self.patch_embed = SwinPatchEmbed(**swin_kw)
        elif backbone != "vit":
            raise ValueError(f"backbone must be 'vit' or 'swin', got {backbone!r}")
        elif use_separable_patch_embed:
            self.patch_embed = SeparablePatchEmbed3D(
                in_chans=self.channels,
                embed_dim=embed_dim,
                patch_size=patch_size,
                mid_dim=patch_embed_mid_dim,
            )
        else:
            self.patch_embed = PatchEmbed3D(
                in_chans=self.channels,
                embed_dim=embed_dim,
                patch_size=patch_size,
            )
        self.spatial_encoder = SpatialEncoder(
            embed_dim=embed_dim,
            depth=spatial_depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            use_activation_checkpointing=use_activation_checkpointing,
        )
        self.temporal_encoder = TemporalEncoder(
            embed_dim=embed_dim,
            depth=temporal_depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            max_len=max_time,
            use_activation_checkpointing=use_activation_checkpointing,
        )
        # Diffusion-forcing style noise-level conditioning (opt-in): embeds a
        # per-frame noise level (sigma) and injects it additively into the
        # temporal encoder's input, so the model can tell "recently-generated,
        # possibly noisy" frames apart from clean ones instead of being blindly
        # robust to one fixed noise magnitude. See LitGXViT's train_diffusion_forcing.
        self.noise_embed = (
            NoiseLevelEmbedding(embed_dim) if use_noise_conditioning else None
        )
        # Velocity-space attention over Nm×Nl Hermite-Laguerre modes; depth=0 disables.
        self.velocity_encoder = (
            VelocityEncoder(
                embed_dim=embed_dim,
                Nm=Nm,
                Nl=Nl,
                vel_dim=vel_dim,
                num_heads=vel_num_heads,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
                depth=velocity_depth,
                use_activation_checkpointing=use_activation_checkpointing,
            )
            if velocity_depth > 0
            else None
        )
        if backbone == "swin":
            self.decoder = SwinPatchDecode(**swin_kw)
        else:
            self.decoder = PatchDecode3D(
                embed_dim=embed_dim,
                out_chans=self.channels,
                patch_size=patch_size,
            )

        # pre-compute ntokens so spatial_pos is a proper registered parameter
        if backbone == "swin":
            ntokens = self.patch_embed.n_tokens  # the merged grid, ceil(axis / patch_embed.patch_size)
        else:
            pz, px, py = patch_size
            ntokens = math.ceil(ntheta / pz) * math.ceil(kx / px) * math.ceil(ky / py)
        self.spatial_pos = nn.Parameter(torch.zeros(1, ntokens, embed_dim))
        nn.init.trunc_normal_(self.spatial_pos, std=0.02)

        # Learnable per-(m, l, ri) bias added to G before Conv3d.
        # Gives the patch embedding a learned prior over which (m, l) coefficients
        # matter — analogous to spatial_pos but in velocity-coefficient space.
        self.ml_channel_bias = nn.Parameter(torch.zeros(1, self.channels, 1, 1, 1))

        # Compact latent state (opt-in, see LatentBottleneck): encoder tokens ->
        # bottleneck_dim numbers -> decoder tokens, inside forward().
        self.bottleneck = (
            LatentBottleneck(embed_dim, ntokens, bottleneck_dim, n_queries=bottleneck_queries,
                             num_heads=num_heads, depth=bottleneck_depth, mlp_ratio=mlp_ratio,
                             dropout=dropout, n_geo=n_geo if bottleneck_geo else None, df=bottleneck_df)
            if bottleneck_dim
            else None
        )

        self.gain_head = (
            GainHead(embed_dim, n_species, Nm, Nl) if use_gain_head else None
        )

        # Geometry conditioning (opt-in): see GeometryEmbedding docstring. Injected
        # into z_next, so it's available to both gain_head and the decode path.
        self.geometry_embed = (
            GeometryEmbedding(n_geo, embed_dim) if use_geometry_conditioning else None
        )

        # Latent-only rollout propagator (opt-in): advances z_next forward in
        # latent space instead of decoding to G and re-encoding a shifted
        # window. "none" (default) leaves forward()/encode()+decode() as the
        # only path, unchanged from before this was added.
        self.propagator_type = propagator_type
        if propagator_type == "none":
            self.propagator = None
        elif propagator_type == "lstm":
            self.propagator = LSTMPropagator(embed_dim)
        elif propagator_type == "koopman":
            self.propagator = KoopmanPropagator(embed_dim, koopman_dim=koopman_dim)
        elif propagator_type == "node":
            self.propagator = NODEPropagator(
                embed_dim,
                hnode_dim=hnode_dim,
                dt=node_dt,
                pca_lift_path=pca_lift_path,
                z_dim=n_geo if (use_geometry_conditioning and propagator_geo_cond) else None,
                pca_lift_scope=pca_lift_scope,
                n_tokens=ntokens,
                lift_hidden=lift_hidden,
            )
        elif propagator_type == "hnode":
            self.propagator = HNODEPropagator(
                embed_dim,
                hnode_dim=hnode_dim,
                dt=node_dt,
                cells_per_window=hnode_cells,
                max_iters=hnode_max_iters,
                tol=hnode_tol,
                linear_solver=hnode_linear_solver,
                pca_lift_path=pca_lift_path,
                z_dim=n_geo if (use_geometry_conditioning and propagator_geo_cond) else None,
                pca_lift_scope=pca_lift_scope,
                n_tokens=ntokens,
                lift_hidden=lift_hidden,
            )
        else:
            raise ValueError(f"Unknown propagator_type: {propagator_type!r}")

        # n_params = sum(p.numel() for p in self.parameters())
        # log.info(f"StellarFormer params: {n_params:,} ({n_params / 1e6:.1f} M)")

        self._train_batch_active = False
        self._tracer = GPTLTracer(enabled=False)

    def encode(
        self,
        x: torch.Tensor,
        sigma: Optional[torch.Tensor] = None,
        geo: Optional[torch.Tensor] = None,
    ):
        """patch_embed -> spatial_encoder -> temporal_encoder -> z_next
        (post geometry conditioning, pre gain_head/velocity_encoder).

        Returns (z_next, grid_shape, original_shape); the latter two are
        needed by decode(). Split out of forward() so a latent-only rollout
        (see propagate()) can encode a real window once and then advance
        z_next for many steps without re-running this each time.
        """
        B, T, Nsp, Nm, Nl, ntheta, kx, ky, ri = x.shape
        assert Nsp == self.n_species and Nm == self.Nm and Nl == self.Nl
        assert ntheta == self.ntheta and kx == self.kx and ky == self.ky and ri == self.ri

        # move ri next to species/mode dims: (B,T,Nsp,Nm,Nl,theta,kx,ky,ri) -> (B,T,Nsp,Nm,Nl,ri,theta,kx,ky)
        x = x.permute(0, 1, 2, 3, 4, 8, 5, 6, 7).contiguous()
        x = x.view(B * T, self.channels, ntheta, kx, ky)

        # inject (m, l) coefficient identity before Conv3d
        x = x + self.ml_channel_bias

        tokens, grid_shape, original_shape, _ = self.patch_embed(x)
        tokens = tokens + self.spatial_pos

        tokens = self.spatial_encoder(tokens)

        N, E = tokens.shape[1], tokens.shape[2]
        tokens = tokens.view(B, T, N, E)

        tokens = tokens.permute(0, 2, 1, 3).contiguous().view(B * N, T, E)
        sigma_emb = (
            self.noise_embed(sigma, shape=(B, T), device=tokens.device, dtype=tokens.dtype)
            if self.noise_embed is not None
            else None
        )
        tokens = self.temporal_encoder(tokens, sigma_emb=sigma_emb)

        z_next = tokens[:, -1, :].view(B, N, E)

        if self.geometry_embed is not None:
            if geo is None:
                raise ValueError(
                    "use_geometry_conditioning=True requires geo (meta['geo']) — "
                    "only raw/raw_segmented dataset_type populates it; got None."
                )
            z_next = z_next + self.geometry_embed(geo).unsqueeze(1)  # (B,1,E) broadcasts over N

        return z_next, grid_shape, original_shape

    @property
    def needs_prev_latent(self) -> bool:
        return bool(getattr(self.propagator, "needs_prev_latent", False))

    def propagate(
        self,
        z_next: torch.Tensor,
        state: Optional[tuple] = None,
        z_prev: Optional[torch.Tensor] = None,
        geo: Optional[torch.Tensor] = None,
    ):
        """Advances z_next one step forward in latent space via self.propagator
        (see LSTMPropagator), instead of decode()-ing to G and re-running
        encode() on a shifted window. Requires propagator_type != 'none'.

        state is None to start a fresh rollout (right after encode()); pass
        the returned state back in on each subsequent call within the same
        rollout. node/hnode (needs_prev_latent) also take z_prev, the encoding
        of the window ending one frame earlier, for their two-frame initial
        condition, and geo as conditioning for their dynamics network.
        """
        if self.propagator is None:
            raise RuntimeError(
                "propagate() requires propagator_type != 'none' (got "
                f"{self.propagator_type!r})."
            )
        if self.needs_prev_latent:
            return self.propagator(z_next, state, z_prev=z_prev, cond=geo)
        return self.propagator(z_next, state)

    def decode(self, z_next: torch.Tensor, grid_shape, original_shape):
        """gain_head -> velocity_encoder -> PatchDecode3D. Returns (out,
        log_gain) in forward()'s layout: out is (B, Nsp, Nm, Nl, theta, kx, ky, ri).
        """
        B = z_next.shape[0]

        # Gain head branches off before velocity encoder so it sees
        # the full spatial context without velocity-space mixing.
        log_gain = self.gain_head(z_next) if self.gain_head is not None else None

        if self.velocity_encoder is not None:
            z_next = self.velocity_encoder(z_next)

        out = self.decoder(z_next, grid_shape=grid_shape, crop_shape=original_shape)
        # out: (B, channels, theta, kx, ky) — invert the input permute
        out = out.contiguous().view(
            B, self.n_species, self.Nm, self.Nl, self.ri, self.ntheta, self.kx, self.ky
        )
        out = out.permute(
            0, 1, 2, 3, 5, 6, 7, 4
        ).contiguous()  # (B, Nsp, Nm, Nl, theta, kx, ky, ri)
        if self.decode_conj_nonzonal:  # conj(F) for ky > 0: negate the imaginary part, the ky = 0 column untouched
            out = torch.cat([out[..., :1, :], torch.stack([out[..., 1:, 0], -out[..., 1:, 1]], dim=-1)], dim=-2)

        if log_gain is not None:
            out = out * log_gain.exp().view(
                B, self.n_species, self.Nm, self.Nl, 1, 1, 1, 1
            )
        return out, log_gain

    def forward(
        self,
        x: torch.Tensor,
        sigma: Optional[torch.Tensor] = None,
        geo: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self._train_batch_active:
            self._tracer.stop("dataloading")
        self._tracer.start("forward")
        z_next, grid_shape, original_shape = self.encode(x, sigma=sigma, geo=geo)
        if self.bottleneck is not None:
            z_next = self.bottleneck.expand(self.bottleneck.compress(z_next), geo)
        out, log_gain = self.decode(z_next, grid_shape, original_shape)
        self._tracer.stop("forward")
        return out, log_gain  # log_gain is None when gain_head is disabled


class GXDistWindowDataset(Dataset):
    """Sliding-window viewer over a frame-level store (GXDistDataset or GXFrameDataset).

    Applies GXNormalizer at __getitem__ time and returns the same
    (x_in, y_seq, meta) tuple as GXDataset, making it a drop-in replacement
    for the DDStore-backed training path.
    """

    def __init__(
        self,
        frame_store,
        window_indices: list,
        Tin: int,
        rollout_steps: int,
        normalizer: GXNormalizer,
    ):
        super().__init__()
        self.frame_store = frame_store
        self.window_indices = window_indices
        self.Tin = Tin
        self.rollout_steps = rollout_steps
        self.normalizer = normalizer
        # proxy ddstore so DDStoreDataLoader can call epoch_begin/epoch_end
        if hasattr(frame_store, "ddstore"):
            self.ddstore = frame_store.ddstore

    def __len__(self):
        return len(self.window_indices)

    def __getitem__(self, idx):
        start = self.window_indices[idx]
        x_in, meta = self.frame_store.get_chunk(start, self.Tin)
        y_seq, _ = self.frame_store.get_chunk(start + self.Tin, self.rollout_steps)
        x_in, y_seq, mode_scale = self.normalizer(x_in, y_seq)
        return x_in, y_seq, {**meta, "mode_scale": mode_scale}


class GXDataModule(L.LightningDataModule):
    def __init__(
        self,
        data_root: str = "dataset",
        chunk_patterns: tuple = ("*.npz",),
        batch_size: int = 2,
        num_workers: int = 0,
        Tin: int = 8,
        rollout_steps: int = 1,
        target_gap: int = 1,  # frames between end of x_in and start of y_seq; 1 = next frame
                               # (default), 0 = y_seq's first frame overlaps x_in's last frame
        norm_min_scale: float = 1e-3,
        norm_ref_quantile: float = 0.5,
        norm_ref_weight: float = 0.1,
        norm_global: bool = False,
        norm_per_species: bool = False,
        # raw mode — switch to GXDataset (reads gx-output.nc directly)
        dataset_type: str = "chunk",  # "chunk" (.npz) | "raw" (gx-output.nc) | "raw_segmented" (gx.restart.nc.Time_*.nc or gx.gdist.nc.Time_*.nc segments, no merged file)
        nc_glob_patterns: tuple = ("**/gx-output.nc",),  # raw mode only
        # raw_segmented mode only — glob patterns (under data_root) matching experiment
        # directories, e.g. ("exp3-w7x_ref_*/exp-n125-*-tp[45].0-[45].0",). Metadata for
        # matched experiments is scanned once (see GXDataModule.prepare_data) and cached
        # to manifest_path; setup() (which runs on every DDP rank) only reads that cache.
        expdir_glob_patterns: tuple = (),
        restart_glob: str = "gx.restart.nc.Time_*.nc",  # raw_segmented mode only; "gx.gdist.nc.Time_*.nc" for Campaign #3 snapshots
        geom_glob: str = "gx.out.nc.Time_*.nc",  # raw_segmented mode only
        manifest_path: Optional[str] = None,  # raw_segmented mode only; default: <data_root>/.gx_manifest_cache/<hash>.json
        train_fraction: float = 0.8,  # raw mode split
        val_fraction: float = 0.1,  # raw mode split
        seed: int = 1234,  # raw mode shuffle seed
        split_by: str = "window",  # raw mode: "window" (random windows) | "block" (random blocks of block_len time units per run) | "run" (whole runs); block/run: raw_segmented only
        block_len: float = 40.0,  # split_by=block: block length in GX time units (>= ~1 correlation time)
        t_min: int = 0,  # raw mode only: skip each file's first t_min frames (initial transient)
        frame_stride: int = 1,  # raw_segmented mode: keep every frame_stride-th saved frame
        stage_stride_bounds: Optional[str] = None,  # raw_segmented mode, stage-aware sampling (AES 2026-10-21): a stage-bounds json (config/stages/bounds-c3-all.json); each run keeps every frame_stride-th saved frame before its boundary (ss_start, else t_lin_end, else 0) and every stage_stride_post-th after. None: uniform frame_stride (every earlier checkpoint)
        stage_stride_post: int = 16,  # with stage_stride_bounds: the stride after the boundary, in saved frames (16 x 0.25 units = every 4 units)
        stages_csv: Optional[str] = None,  # raw_segmented mode: <prefix>-stages.csv (relative to data_root); keeps four-stage runs from their stage-4 start
        max_drift: Optional[float] = None,  # with stages_csv: also drop runs whose stage-4 drift (max of Q_i, Q_e) is >= this
        t_range: Optional[list] = None,  # raw_segmented mode: [t_lo, t_hi] kept from every run (instead of stages_csv)
        max_window_starts: Optional[int] = None,  # raw_segmented mode: only the first this many window starts per run
        geo_norm: Optional[str] = None,  # raw_segmented mode: .yaml/.npz with the geometry z-scoring statistics (mean, std) a trained model saw (reproduce/pipeline/geo_norm.py); None: z-score over this module's own runs
        Nm: Optional[int] = None,  # raw/raw_segmented mode: keep only the first Nm Hermite modes (None = keep all; must match model.Nm)
        # DDStore — pre-load dataset into distributed RDMA memory
        use_ddstore: bool = False,
        ddstore_method: int = 1,  # 0: MPI, 1: libfabric (Slingshot), 2: core / reader split (AES2-PLAN 4d, one MPMD step)
        ddstore_width: Optional[int] = None,
        ddstore_role: str = "reader",  # method 2: "reader" (a trial: joins the core's store) or "core" (script/aes_ddstore_core.py (not included in this repository))
        ddstore_handshake_dir: Optional[str] = None,  # method 2: the core group's handshake directory
    ):
        super().__init__()
        self.save_hyperparameters()

    def _manifest_path(self) -> str:
        if self.hparams.manifest_path:
            return self.hparams.manifest_path
        key = "|".join(self.hparams.expdir_glob_patterns)
        if self.hparams.restart_glob != "gx.restart.nc.Time_*.nc":
            key += f"|{self.hparams.restart_glob}"
        h = hashlib.sha1(f"{self.hparams.data_root}|{key}".encode()).hexdigest()[:16]
        return os.path.join(self.hparams.data_root, ".gx_manifest_cache", f"{h}.json")

    def prepare_data(self):
        """Runs once per node (on that node's local rank 0) before setup() — the right
        place for filesystem-heavy metadata discovery, since setup() runs on every DDP
        rank. Only does anything in raw_segmented mode: builds (or reuses) the small JSON
        manifest that setup()/_setup_raw_segmented then loads on every rank instead of
        re-globbing hundreds of files per experiment per rank. Concurrent per-node callers
        are safe (see load_or_build_manifest's atomic write) — this Lightning version has
        no per-node vs. global prepare_data() toggle, so redundant per-node scans (cheap,
        metadata-only) are the accepted cost instead of a single global one.
        """
        if self.hparams.dataset_type != "raw_segmented":
            return
        from stellargx.distdataset import build_segment_manifest, load_or_build_manifest

        load_or_build_manifest(
            self._manifest_path(),
            lambda: build_segment_manifest(
                self.hparams.data_root,
                self.hparams.expdir_glob_patterns,
                restart_glob=self.hparams.restart_glob,
                geom_glob=self.hparams.geom_glob,
            ),
        )

    def setup(self, stage: Optional[str] = None):
        def discover(directory):
            files = []
            for pat in self.hparams.chunk_patterns:
                files.extend(glob.glob(os.path.join(directory, pat)))
            return sorted(set(files), key=_natural_sort_key)

        train_dir = os.path.join(self.hparams.data_root, "train")
        val_dir = os.path.join(self.hparams.data_root, "val")
        test_dir = os.path.join(self.hparams.data_root, "test")

        normalizer = GXNormalizer(
            norm_global=self.hparams.norm_global,
            norm_per_species=self.hparams.norm_per_species,
            norm_min_scale=self.hparams.norm_min_scale,
            norm_ref_quantile=self.hparams.norm_ref_quantile,
            norm_ref_weight=self.hparams.norm_ref_weight,
        )

        if self.hparams.dataset_type == "raw":
            self._setup_raw(stage, normalizer)
            return

        if self.hparams.dataset_type == "raw_segmented":
            self._setup_raw_segmented(stage, normalizer)
            return

        if stage in ("fit", "validate", None):
            train_files = discover(train_dir)
            val_files = discover(val_dir)
            if len(train_files) == 0:
                raise RuntimeError(
                    f"No chunk files found in {train_dir} "
                    f"with patterns {self.hparams.chunk_patterns}"
                )
            if len(val_files) == 0:
                raise RuntimeError(
                    f"No chunk files found in {val_dir} "
                    f"with patterns {self.hparams.chunk_patterns}"
                )
            log.info(
                f"Using {len(train_files)} train files, {len(val_files)} val files"
            )
            self.train_ds = ChunkGXDataset(
                chunk_dir=train_dir,
                patterns=self.hparams.chunk_patterns,
                files=train_files,
                Tin=self.hparams.Tin,
                rollout_steps=self.hparams.rollout_steps,
                target_gap=self.hparams.target_gap,
                normalizer=normalizer,
            )
            self.val_ds = ChunkGXDataset(
                chunk_dir=val_dir,
                patterns=self.hparams.chunk_patterns,
                files=val_files,
                Tin=self.hparams.Tin,
                rollout_steps=self.hparams.rollout_steps,
                target_gap=self.hparams.target_gap,
                normalizer=normalizer,
            )

        if stage in ("test", None):
            test_files = discover(test_dir)
            if len(test_files) == 0:
                raise RuntimeError(
                    f"No chunk files found in {test_dir} "
                    f"with patterns {self.hparams.chunk_patterns}"
                )
            log.info(f"Using {len(test_files)} test files")
            self.test_ds = ChunkGXDataset(
                chunk_dir=test_dir,
                patterns=self.hparams.chunk_patterns,
                files=test_files,
                Tin=self.hparams.Tin,
                rollout_steps=self.hparams.rollout_steps,
                target_gap=self.hparams.target_gap,
                normalizer=normalizer,
            )

        if stage in ("predict", None):
            test_files = discover(test_dir)
            if len(test_files) == 0:
                raise RuntimeError(
                    f"No chunk files found in {test_dir} "
                    f"with patterns {self.hparams.chunk_patterns}"
                )
            log.info(f"Using {len(test_files)} test files")
            self.test_ds = ChunkGXDataset(
                chunk_dir=test_dir,
                patterns=self.hparams.chunk_patterns,
                files=test_files,
                Tin=self.hparams.Tin,
                rollout_steps=self.hparams.rollout_steps,
                target_gap=self.hparams.target_gap,
                normalizer=normalizer,
            )

    def _setup_raw(self, stage: Optional[str], normalizer: GXNormalizer):
        from stellargx.distdataset import GXFrameDataset, GXDistDataset

        hp = self.hparams

        # Collect all matching .nc files
        files = []
        print(
            f"Searching for nc files under {hp.data_root} with patterns {hp.nc_glob_patterns}"
        )
        for pat in hp.nc_glob_patterns:
            files.extend(glob.glob(os.path.join(hp.data_root, pat), recursive=True))
        files = sorted(set(files))
        if not files:
            raise RuntimeError(
                f"No nc files found for patterns {hp.nc_glob_patterns} "
                f"under {hp.data_root}"
            )

        ds = GXFrameDataset(
            hp.nc_glob_patterns,
            hp.data_root,
            window_size=hp.Tin - 1 + hp.target_gap + hp.rollout_steps,
            t_min=hp.t_min,
            Nm=hp.Nm,
        )
        self._finish_raw_setup(ds, stage, normalizer)

    def _setup_raw_segmented(self, stage: Optional[str], normalizer: GXNormalizer):
        """raw_segmented mode: load the manifest prepare_data() already built/cached
        (never re-glob the filesystem here — setup() runs on every DDP rank) and read
        G directly from gx.restart.nc.Time_*.nc segments (see GXSegmentedFrameDataset)."""
        from stellargx.distdataset import GXSegmentedFrameDataset, load_geo_norm

        hp = self.hparams
        manifest_path = self._manifest_path()
        with open(manifest_path) as f:
            manifest = json.load(f)

        t_start = t_end = None
        if hp.stages_csv:
            manifest, t_start = self._stage4_selection(manifest)
        if hp.t_range is not None:
            if hp.stages_csv:
                raise ValueError("use either stages_csv or t_range")
            n = len(manifest["experiments"])
            t_start, t_end = [float(hp.t_range[0])] * n, [float(hp.t_range[1])] * n
        t_boundary = None
        if getattr(hp, "stage_stride_bounds", None):
            # stage-aware sampling: the boundary of each run from the bounds file, keyed by "<ref dir>/<run dir>" (the run names
            # repeat across the Campaign-3 geometries). ss_start, else t_lin_end (the unsaturated runs), else 0 (the stable runs:
            # coarse throughout). A run missing from the file is coarse throughout and counted in the log; none found is an error.
            bd = json.load(open(hp.stage_stride_bounds))
            by_key = {"/".join(str(v["run"]).rstrip("/").split("/")[-2:]): v for v in bd.values() if v.get("run")}
            t_boundary, n_ss, n_lin, n_zero, missing = [], 0, 0, 0, []
            for e in manifest["experiments"]:
                key = "/".join(str(e["expdir"]).rstrip("/").split("/")[-2:])
                v = by_key.get(key)
                if v is None:
                    missing.append(key); t_boundary.append(0.0)
                elif v.get("ss_start") is not None:
                    n_ss += 1; t_boundary.append(float(v["ss_start"]))
                elif v.get("t_lin_end") is not None:
                    n_lin += 1; t_boundary.append(float(v["t_lin_end"]))
                else:
                    n_zero += 1; t_boundary.append(0.0)
            log.info(f"stage-aware sampling from {hp.stage_stride_bounds}: boundary = stage-4 start for {n_ss} runs, linear-stage "
                     f"end for {n_lin}, 0 for {n_zero} (no bounds) + {len(missing)} (not in the file); stride {hp.frame_stride} "
                     f"before, {hp.stage_stride_post} after")
            if missing:
                log.warning(f"stage_stride_bounds: {len(missing)} runs not in the file (coarse throughout), e.g. {missing[:3]}")
            if n_ss + n_lin + n_zero == 0:
                raise RuntimeError(f"stage_stride_bounds {hp.stage_stride_bounds}: none of the {len(manifest['experiments'])} runs "
                                   f"is in the file (first key {missing[0]!r}): path-format mismatch?")

        ds = GXSegmentedFrameDataset(
            manifest,
            window_size=hp.Tin - 1 + hp.target_gap + hp.rollout_steps,
            t_min=hp.t_min,
            Nm=hp.Nm,
            frame_stride=hp.frame_stride,
            t_start=t_start,
            t_end=t_end,
            max_window_starts=hp.max_window_starts,
            geo_norm=load_geo_norm(hp.geo_norm) if getattr(hp, "geo_norm", None) else None,
            t_boundary=t_boundary,
            stride_post=hp.stage_stride_post if t_boundary is not None else None,
        )
        self._finish_raw_setup(ds, stage, normalizer)

    def _stage4_selection(self, manifest):
        """Keep only four-stage runs (optionally with stage-4 drift < max_drift) and
        return each kept run's stage-4 start, max(ss_start_i, ss_start_e), from the
        stage analysis CSV (reproduce/pipeline/analyze_stages.py). Runs are
        matched by their directory relative to data_root (the CSV's exp_dir)."""
        import pandas as pd

        hp = self.hparams
        path = hp.stages_csv if os.path.isabs(hp.stages_csv) else os.path.join(hp.data_root, hp.stages_csv)
        st = pd.read_csv(path).set_index("exp_dir")
        root = os.path.realpath(hp.data_root)
        keep, t_start, skipped = [], [], {}
        for e in manifest["experiments"]:
            key = os.path.relpath(os.path.realpath(e["expdir"]), root)
            if key not in st.index:
                skipped["not in stages_csv"] = skipped.get("not in stages_csv", 0) + 1
                continue
            r = st.loc[key]
            if r["class"] != "four-stage":
                skipped[r["class"]] = skipped.get(r["class"], 0) + 1
                continue
            if hp.max_drift is not None and max(r["drift_i"], r["drift_e"]) >= hp.max_drift:
                skipped["drift"] = skipped.get("drift", 0) + 1
                continue
            keep.append(e)
            t_start.append(float(max(r["ss_start_i"], r["ss_start_e"])))
        if not keep:
            raise RuntimeError(f"No runs left after stage-4 selection ({skipped})")
        log.info(
            f"Stage-4 selection from {path}: kept {len(keep)} runs, skipped {skipped}; "
            f"stage 4 starts at t = {min(t_start):.1f}-{max(t_start):.1f}"
        )
        return {**manifest, "experiments": keep}, t_start

    def _block_split(self, ds, indices, rng):
        """Cut each run's frames into consecutive blocks of block_len time units
        (from its first kept frame), assign whole blocks to train/val/test at random
        (train_fraction / val_fraction of the blocks, at least one val and one test
        block when there are 3 or more), and keep a window only if every frame of it
        lies in blocks of one split. Adjacent blocks of the same split therefore join
        up, so a long rollout window fits wherever same-split blocks are adjacent.
        The assignment depends only on the frames, block_len, the fractions and the
        seed, not on the window size, so fit and predict see the same blocks."""
        hp = self.hparams
        if not hasattr(ds, "frame_times"):
            raise ValueError("split_by=block needs dataset_type=raw_segmented")
        if hp.split_by == "run":  # one block per run
            block_of = [np.zeros(len(t), dtype=int) for t in ds.frame_times]
        else:
            block_of = [np.floor((t - t[0]) / hp.block_len + 1e-6).astype(int) for t in ds.frame_times]
        blocks = [(e, b) for e, bo in enumerate(block_of) for b in np.unique(bo)]
        order = rng.permutation(len(blocks))
        n = len(blocks)
        n_train = max(1, round(n * hp.train_fraction))
        n_val = max(1, min(round(n * hp.val_fraction), n - n_train))
        if n >= 3 and n_train + n_val >= n:
            n_train = n - n_val - 1
        split = {}
        for rank, i in enumerate(order):
            split[blocks[i]] = 0 if rank < n_train else (1 if rank < n_train + n_val else 2)

        out = ([], [], [])
        ws = ds.window_size
        for w in indices:
            e, k = ds._locate(w)
            sp = {split[(e, b)] for b in np.unique(block_of[e][k : k + ws])}
            if len(sp) == 1:
                out[sp.pop()].append(w)
        names = ("train", "val", "test")
        counts = [sum(1 for v in split.values() if v == j) for j in range(3)]
        log.info(
            (f"Run split ({n} runs): " if hp.split_by == "run" else f"Block split ({hp.block_len:g} time units, {n} blocks over {len(block_of)} runs): ")
            + ", ".join(f"{nm} {c} blocks / {len(o)} windows" for nm, c, o in zip(names, counts, out))
            + f"; {len(indices) - sum(map(len, out))} windows straddle splits and are dropped"
        )
        self.block_split = {f"{ds.meta_list[e]['path']}|{b}": names[v] for (e, b), v in split.items()}
        return tuple(rng.permutation(o).tolist() for o in out)

    def _finish_raw_setup(self, ds, stage: Optional[str], normalizer: GXNormalizer):
        """Shared by _setup_raw and _setup_raw_segmented: deterministic window-level
        train/val/test split, optional DDStore wrap, and Dataset assignment."""
        from stellargx.distdataset import GXDistDataset

        hp = self.hparams
        rng = np.random.default_rng(hp.seed)
        indices = ds.window_indices()
        if hp.split_by in ("block", "run"):
            train_indices, val_indices, test_indices = self._block_split(ds, indices, rng)
        elif hp.split_by == "window":
            shuffled = rng.permutation(indices).tolist()
            n = len(shuffled)
            n_train = max(1, round(n * hp.train_fraction))
            n_val = max(1, min(round(n * hp.val_fraction), n - n_train))
            train_indices = shuffled[:n_train]
            val_indices = shuffled[n_train : n_train + n_val]
            test_indices = shuffled[n_train + n_val :]
        else:
            raise ValueError(f"split_by must be 'window', 'block' or 'run', got {hp.split_by!r}")

        if hp.use_ddstore:
            ds = GXDistDataset(
                ds,
                method=hp.ddstore_method,
                ddstore_width=hp.ddstore_width,
                window_size=hp.Tin - 1 + hp.target_gap + hp.rollout_steps,
                role=hp.ddstore_role,
                handshake_dir=hp.ddstore_handshake_dir,
            )
            if hp.ddstore_method == 2 and hp.ddstore_role == "core":
                self.core_store = ds  # the core holds every frame of the preset and serves; no splits, no loaders
                return

        if stage in ("fit", "validate", None):
            if not train_indices:
                raise RuntimeError("No indices in train split.")
            if not val_indices:
                raise RuntimeError("No indices in val split.")
            self.train_ds = GXDatasetWithIndices(
                ds,
                train_indices,
                Tin=hp.Tin,
                rollout_steps=hp.rollout_steps,
                target_gap=hp.target_gap,
                normalizer=normalizer,
            )
            self.val_ds = GXDatasetWithIndices(
                ds,
                val_indices,
                Tin=hp.Tin,
                rollout_steps=hp.rollout_steps,
                target_gap=hp.target_gap,
                normalizer=normalizer,
            )
            log.info(
                f"Raw mode — Train: {len(self.train_ds)} samples, Val: {len(self.val_ds)} samples"
            )

        if stage in ("test", None):
            if not test_indices:
                raise RuntimeError("No indices in test split.")
            self.test_ds = GXDatasetWithIndices(
                ds,
                test_indices,
                Tin=hp.Tin,
                rollout_steps=hp.rollout_steps,
                target_gap=hp.target_gap,
                normalizer=normalizer,
            )
            log.info(f"Raw mode — Test: {len(self.test_ds)} samples")

        if stage in ("predict", None):
            if not test_indices:
                raise RuntimeError("No indices in test split.")
            self.test_ds = GXDatasetWithIndices(
                ds,
                test_indices,
                Tin=hp.Tin,
                rollout_steps=hp.rollout_steps,
                target_gap=hp.target_gap,
                normalizer=normalizer,
            )
            log.info(f"Raw mode — Predict: {len(self.test_ds)} samples")

    def _make_loader(self, ds, shuffle=False):
        if self.hparams.use_ddstore:
            from stellargx.distdataset import DDStoreDataLoader, HydraDataLoader

            num_workers = self.hparams.num_workers
            if num_workers > 0:
                return HydraDataLoader(
                    ds,
                    batch_size=self.hparams.batch_size,
                    shuffle=False,  # shuffling handled by Lightning's DistributedSampler
                    num_workers=num_workers,
                    drop_last=shuffle,  # drop_last=True only for train
                    sampler=(
                        torch.utils.data.distributed.DistributedSampler(ds)
                        if shuffle
                        else None
                    ),
                )
            else:
                return DDStoreDataLoader(
                    ds,
                    batch_size=self.hparams.batch_size,
                    shuffle=False,  # shuffling handled by Lightning's DistributedSampler
                    num_workers=num_workers,
                    pin_memory=torch.cuda.is_available(),
                    drop_last=shuffle,  # drop_last=True only for train
                    sampler=(
                        torch.utils.data.distributed.DistributedSampler(ds)
                        if shuffle
                        else None
                    ),
                )

        # from distdataset import DDStoreDataLoader, HydraDataLoader
        # num_workers=self.hparams.num_workers
        # if num_workers > 0:
        #     return HydraDataLoader(
        #         ds,
        #         batch_size=self.hparams.batch_size,
        #         shuffle=False,  # shuffling handled by Lightning's DistributedSampler
        #         num_workers=num_workers,
        #         drop_last=shuffle,  # drop_last=True only for train
        #         sampler=torch.utils.data.distributed.DistributedSampler(ds) if shuffle else None,
        #     )
        num_workers = self.hparams.num_workers
        return DataLoader(
            ds,
            batch_size=self.hparams.batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            drop_last=shuffle,
            persistent_workers=num_workers > 0,
        )

    def train_dataloader(self):
        return self._make_loader(self.train_ds, shuffle=True)

    def val_dataloader(self):
        return self._make_loader(self.val_ds, shuffle=False)

    def test_dataloader(self):
        return self._make_loader(self.test_ds, shuffle=False)

    def predict_dataloader(self):
        return self._make_loader(self.test_ds, shuffle=False)


class WarmupScheduler(torch.optim.lr_scheduler.LRScheduler):
    """Linear warmup wrapper for any LR scheduler, including ReduceLROnPlateau.

    During the first warmup_epochs epochs the LR rises linearly from
    base_lr/warmup_epochs to base_lr. After that, every step() call is
    forwarded to the inner scheduler (metrics are forwarded too, so RLOP works).
    """

    def __init__(self, optimizer, warmup_epochs: int, inner):
        self.warmup_epochs = warmup_epochs
        self.inner = inner
        super().__init__(optimizer, last_epoch=-1)

    def get_lr(self):
        return [
            base_lr * (self.last_epoch + 1) / self.warmup_epochs
            for base_lr in self.base_lrs
        ]

    def state_dict(self):
        # Save inner scheduler's state separately to preserve optimizer reference on load.
        state = {
            k: v for k, v in self.__dict__.items() if k not in ("optimizer", "inner")
        }
        state["inner_state_dict"] = self.inner.state_dict()
        return state

    def load_state_dict(self, state_dict):
        inner_state = state_dict.pop("inner_state_dict")
        self.__dict__.update(state_dict)
        self.inner.load_state_dict(
            inner_state
        )  # restores inner epoch/state without replacing the object

    def step(self, metrics=None):
        if self.last_epoch < self.warmup_epochs - 1:
            super().step()
        else:
            is_rlop = isinstance(self.inner, torch.optim.lr_scheduler.ReduceLROnPlateau)
            if is_rlop and metrics is not None:
                self.inner.step(metrics)
            elif not is_rlop:
                self.inner.step()
            self.last_epoch += 1
            self._last_lr = [pg["lr"] for pg in self.optimizer.param_groups]


# ============================================================
# Lightning module
# ============================================================


class RolloutStatsCheckpoint(L.Callback):
    """Checkpoint selection by long-rollout statistics instead of validation loss
    (which favours damped, persistence-like models).

    After each validation epoch every rank runs free rollouts (as predict_step)
    over n_windows validation windows of its own (equal work on every rank, so
    sharded strategies stay in step) and compares the per-ky energy E_k(t) =
    mean |G|^2 over all other axes, in normalized units, of steps 1..K with the
    truth's: score = mean_k |log(mean_t E_pred / mean_t E_true)| + mean_k |log(std_t
    E_pred / std_t E_true)|. The first term catches wrong amplitude, the second
    frozen or over-active rollouts. The score is logged as val_stats_score and the
    best epoch saved as <checkpoint dir>/best_stats.ckpt.
    """

    def __init__(self, n_windows: int = 2, filename: str = "best_stats.ckpt"):
        self.n_windows, self.filename, self.best = n_windows, filename, float("inf")

    def state_dict(self):
        return {"best": self.best}

    def load_state_dict(self, state_dict):
        self.best = state_dict.get("best", float("inf"))

    @staticmethod
    def _ky_energy(G):  # (B, T, ..., ky, re/im) -> (B, T, ky)
        e = G.float().pow(2).sum(-1)
        return e.mean(dim=tuple(range(2, e.ndim - 1)))

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        ds = trainer.datamodule.val_ds
        dev = pl_module.device
        idx = [(trainer.global_rank * self.n_windows + j) % len(ds) for j in range(self.n_windows)]
        tot = torch.zeros(2, device=dev, dtype=torch.float64)
        was_training = pl_module.training
        pl_module.eval()
        eps = 1e-12
        with torch.no_grad():
            for i in idx:
                x_in, y_tgt, meta = ds[i]
                x_in, y_tgt = x_in[None].to(dev), y_tgt[None].to(dev)
                geo = None
                if pl_module.hparams.use_geometry_conditioning or pl_module.hparams.get("bottleneck_geo", False):
                    geo = torch.as_tensor(np.asarray(meta["geo"]), dtype=x_in.dtype, device=dev)[None]
                preds = pl_module._free_rollout(x_in, y_tgt.size(1), geo)
                Ep = self._ky_energy(torch.stack(preds, 1)[:, 1:])
                Et = self._ky_energy(y_tgt[:, 1:])
                score = (torch.log((Ep.mean(1) + eps) / (Et.mean(1) + eps)).abs().mean()
                         + torch.log((Ep.std(1) + eps) / (Et.std(1) + eps)).abs().mean())
                tot += torch.stack([score.double(), torch.ones((), device=dev, dtype=torch.float64)])
        if trainer.world_size > 1:
            torch.distributed.all_reduce(tot)
        pl_module.train(was_training)
        score = (tot[0] / tot[1].clamp(min=1)).item()
        pl_module.log("val_stats_score", score, sync_dist=False)
        if score < self.best:
            self.best = score
            trainer.save_checkpoint(os.path.join(trainer.checkpoint_callback.dirpath, self.filename))
            if trainer.is_global_zero:
                log.info(f"val_stats_score {score:.4f}: new best, saved {self.filename} (epoch {trainer.current_epoch})")


class LitGXViT(L.LightningModule):
    def __init__(
        self,
        n_species: int = 2,
        Nm: int = 16,
        Nl: int = 4,
        ntheta: Optional[int] = None,  # points along the field line (GX theta grid); default 96
        kz: Optional[int] = None,  # deprecated alias of ntheta (the theta axis used to be called kz)
        kx: int = 83,
        ky: int = 42,
        ri: int = 2,
        Tin: int = 8,
        patch_size=(8, 12, 6),
        embed_dim: int = 192,
        spatial_depth: int = 2,
        temporal_depth: int = 2,
        velocity_depth: int = 1,
        vel_dim: int = 32,
        vel_num_heads: int = 4,
        use_separable_patch_embed: bool = False,
        patch_embed_mid_dim: Optional[int] = None,
        backbone: str = "vit",  # "swin": the GyroSwin-like real-space windowed embed / decode (SwinPatchEmbed, aesw-XS)
        swin_dim: int = 256,
        swin_patch=(8, 5, 4),
        swin_window=(4, 9, 11),
        swin_depth: int = 2,
        swin_layout: str = "complex",  # "physical": the Hermitian irfft2 field, one real channel per mode (aesw-XS3 / aeswdf-XS2, 2026-10-23)
        decode_conj_nonzonal: bool = False,  # decode-time conjugation of the ky > 0 spectrum (flips the flux sign only; StellarFormer.decode); evaluation of the mirrored hybrid Swin runs
        df_latent_noise: bool = False,  # diffusion forcing on the latent (AES 2026-10-22): train the decoder on u + sigma * std(u) * eps with sigma conditioning
        df_sigma_min: float = 0.02,  # sigma ~ log-uniform [df_sigma_min, df_sigma_max] in units of the latent's per-dimension std (EMA)
        df_sigma_max: float = 1.0,
        df_clean_frac: float = 0.2,  # share of training samples decoded clean (sigma = 0), as every validation sample is
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        warmup_epochs: int = 10,
        optimizer: OptimizerCallable = torch.optim.AdamW,
        lr_scheduler: Optional[LRSchedulerCallable] = None,
        loss_type: str = "charbonnier",
        charbonnier_eps: float = 1e-3,
        loss_amp_weighted: bool = False,
        loss_amp_weight: float = 0.0,
        loss_phase_weight: float = 0.0,
        loss_moment_weight: float = 0.0,
        loss_gain_weight: float = 0.0,
        loss_transport_weight: float = 0.0,
        loss_flux_weight: float = 0.0,
        loss_flux_particle_weight: float = 1.0,  # weight of the particle-flux (Gamma) log-MSE inside the flux loss, relative to the heat-flux one (0: heat flux only)
        loss_flux_sign_weight: float = 0.0,  # sign-aware heat-flux term: relu(-Q_p Q_t) / |Q_t| per species, zero when the sign is right (the log|Q| flux loss is sign-blind; aesw-XS decoded -Q_i, 2026-10-22)
        loss_flux_signed_ky_weight: float = 0.0,  # signed relative L1 of the per-k_y heat flux, sum_ky |Q_p(k_y) - Q_t(k_y)| / sum_ky |Q_t(k_y)| (2026-11-06)
        loss_flux_signed_weight: float = 0.0,  # signed relative L1 on the heat flux, |Q_p - Q_t| / |Q_t| per species (2026-10-23: the relu term let the models shrink the flux instead of flipping it)
        loss_phi_weight: float = 0.0,  # relative L2 error of the complex phi field (computed with the flux loss; needs loss_flux_weight > 0)
        loss_spec_weight: float = 0.0,  # log-MSE over k_y of the |phi|^2 spectrum (physics_scores' metric; computed with the flux loss; needs loss_flux_weight > 0)
        loss_pre_stage4_weight: float = 0.0,  # STAGES-PLAN decision 2a (2026-10-16): > 0 weights the loss of frames before their run's stage-4 start (stages 1-3, from stage_bounds) by this factor
        stage_bounds: str = "config/stages/bounds.json",  # per-run stage bounds (ss_start) for loss_pre_stage4_weight
        loss_ml_decay: float = 0.5,
        loss_species_weights: Optional[List[float]] = None,
        loss_moment_weights: Optional[List[float]] = None,
        loss_amp_weight_per_species: bool = False,
        use_gain_head: bool = False,
        use_geometry_conditioning: bool = False,
        n_geo: int = 12,
        predict_residual: bool = False,
        use_activation_checkpointing: bool = False,
        weights_path: Optional[str] = None,
        train_rollout_steps: int = 1,
        train_noise_std: float = 0.0,
        train_rollout_curriculum_epochs: int = 0,
        train_bptt_window: int = 0,
        train_diffusion_forcing: bool = False,
        train_df_sigma_min: float = 1e-3,
        train_df_sigma_max: float = 0.05,
        propagator_type: str = "none",
        koopman_dim: int = 128,
        hnode_dim: int = 64,
        node_dt: float = 0.1,
        pca_lift_path: Optional[str] = None,
        pca_lift_scope: str = "token",
        lift_hidden: Optional[int] = None,
        hnode_cells: int = 5,
        propagator_geo_cond: bool = False,
        hnode_max_iters: int = 100,
        hnode_tol: float = 1e-12,
        hnode_linear_solver: str = "dense",
        hnode_stiffness_weight: float = 0.0,
        train_loss_frames: int = 0,
        latent_consistency_weight: float = 0.0,  # node/hnode training: weight of ||z_k - encode(true window at k)||^2 / var, target detached
        hnode_init_frames: int = 2,  # node/hnode: frames the initial u, J are fitted to (2 = paper's two-frame start); > 2 needs data.Tin = encoder frames + k - 1
        hnode_checkpoint_windows: bool = False,
        init_encoder_decoder_from: Optional[str] = None,
        freeze_encoder_decoder: bool = False,
        freeze_encoder: bool = False,  # bottleneck AE: freeze encode() and bottleneck.compress (the latent map), train the decoder side only
        flux_flip_stop: float = 0.0,  # stop training when the median train_flux_ky_wrong of the last 100 steps exceeds this (rank 0's, checked every 10 steps; 0 = off)
        save_every_epoch: bool = False,  # also keep checkpoints/epoch-<E>.ckpt for every training epoch (to go back to just before a flip)
        loss_ml_energy_weight: float = 0.0,  # log-MSE of the per-(species, m, l) |G|^2 of the decoded vs the true frame (bottleneck AE)
        loss_ml_energy_split: bool = False,  # that term per (species, m, l) separately for k_y = 0 (zonal) and k_y > 0, averaged (2026-11-07)
        bottleneck_dim: int = 0,  # > 0: compact latent of this many numbers between encoder and decoder (LatentBottleneck)
        bottleneck_queries: int = 8,  # learned queries pooling the encoder tokens into the bottleneck
        bottleneck_depth: int = 2,  # transformer blocks after the bottleneck's token reconstruction
        bottleneck_geo: bool = False,  # feed the geometry vector (meta['geo']) to the decoder side of the bottleneck
        latent_smooth_weight: float = 0.0,  # bottleneck: weight of |u(t+1) - 2u(t) + u(t-1)|^2 / var(u)
        latent_pred_weight: float = 0.0,  # bottleneck: weight of the linear one-step predictor's error / var(u)
        latent_roundtrip_weight: float = 0.0,  # bottleneck: weight of |compress(encode(decode(u))) - u|^2 / var(u)
        latent_scale_weight: float = 0.1,  # bottleneck with latent losses: weight of (mean u^2 - 1)^2, fixes the latent's scale
        train_shift_aug: bool = False,  # training: random binormal (y) shift of each sample, G(ky_j) *= exp(i j phi)
        stats_ckpt_windows: int = 0,  # > 0: RolloutStatsCheckpoint with this many validation windows per rank
    ):
        super().__init__()

        if train_diffusion_forcing and train_noise_std > 0:
            raise ValueError(
                "train_diffusion_forcing and train_noise_std are mutually exclusive: "
                "diffusion forcing supersedes the fixed-noise-std injection with its "
                "own per-frame sampled noise. Set train_noise_std=0 when enabling "
                "train_diffusion_forcing."
            )
        if propagator_type != "none" and train_diffusion_forcing:
            raise ValueError(
                "propagator_type != 'none' (latent-only rollout) and "
                "train_diffusion_forcing are not yet supported together: diffusion "
                "forcing perturbs and re-encodes physical input frames, but the "
                "latent rollout path never re-encodes after the first step. Set "
                "train_diffusion_forcing=False when using a propagator."
            )
        if freeze_encoder_decoder and propagator_type == "none":
            raise ValueError(
                "freeze_encoder_decoder=True requires propagator_type != 'none' — "
                "with 'none' there is no separate propagator submodule, so freezing "
                "everything else would leave nothing trainable."
            )

        self._optimizer_callable = optimizer
        self._lr_scheduler_callable = lr_scheduler
        self.save_hyperparameters(ignore=["optimizer", "lr_scheduler"])

        # (m, l) mode weights: exp(-decay*(m+l)), normalised so sum=1.
        # Lower (m,l) = physical moments = higher weight in the loss.
        m_idx = torch.arange(Nm, dtype=torch.float32)
        l_idx = torch.arange(Nl, dtype=torch.float32)
        ml_w = torch.exp(-float(loss_ml_decay) * (m_idx[:, None] + l_idx[None, :]))
        ml_w = ml_w / ml_w.sum()
        self.register_buffer("ml_weight", ml_w, persistent=False)

        # Per-species loss weight (Option B): boosts gradient signal for under-represented
        # species.  Normalized so mean=1 to keep overall loss scale unchanged.
        if loss_species_weights is not None:
            sw = torch.tensor(loss_species_weights, dtype=torch.float32)
        else:
            sw = torch.ones(n_species, dtype=torch.float32)
        sw = sw / sw.mean()
        self.register_buffer("species_weight", sw, persistent=False)

        # Per-moment loss weight for loss_moment (order: density, upar, tpar, tperp).
        # Normalized so mean=1 to keep loss_moment's overall scale unchanged when
        # only rebalancing which moment gets more gradient. Default (None) is
        # uniform — exp5/exp6/exp7's exact prior behavior (all 4 moments equal).
        if loss_moment_weights is not None:
            if len(loss_moment_weights) != 4:
                raise ValueError(
                    f"loss_moment_weights must have exactly 4 entries "
                    f"(density, upar, tpar, tperp), got {len(loss_moment_weights)}"
                )
            mw = torch.tensor(loss_moment_weights, dtype=torch.float32)
        else:
            mw = torch.ones(4, dtype=torch.float32)
        mw = mw / mw.mean()
        self.register_buffer("moment_weight", mw, persistent=False)

        # kperp² proxy from grid indices — transport-relevant modes have low kperp².
        # kx is centered (both negative and positive), ky is one-sided (0..ky-1).
        kx_c = torch.arange(kx, dtype=torch.float32) - (kx - 1) / 2.0  # (-41..41)
        ky_i = torch.arange(ky, dtype=torch.float32)  # (0..41)
        kperp2_proxy = kx_c[:, None] ** 2 + ky_i[None, :] ** 2  # (kx, ky)
        kperp2_proxy = kperp2_proxy / kperp2_proxy.max().clamp_min(1.0)  # → [0, 1]
        # shape for broadcasting over (B, Nsp, Nm, Nl, theta, kx, ky, ri)
        self.register_buffer(
            "kperp2_proxy",
            kperp2_proxy.view(1, 1, 1, 1, 1, kx, ky, 1),
            persistent=False,
        )
        # ky weights for transport proxy: ky=0 gives no transport
        ky_w = ky_i / ky_i[-1].clamp_min(1.0)  # (ky,) normalised 0..1
        self.register_buffer("ky_grid", ky_w, persistent=False)

        self.model = StellarFormer(
            n_species=n_species,
            Nm=Nm,
            Nl=Nl,
            ntheta=ntheta,
            kz=kz,
            kx=kx,
            ky=ky,
            ri=ri,
            patch_size=patch_size,
            embed_dim=embed_dim,
            spatial_depth=spatial_depth,
            temporal_depth=temporal_depth,
            velocity_depth=velocity_depth,
            vel_dim=vel_dim,
            vel_num_heads=vel_num_heads,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
            max_time=Tin,
            use_separable_patch_embed=use_separable_patch_embed,
            patch_embed_mid_dim=patch_embed_mid_dim,
            backbone=backbone,
            swin_dim=swin_dim,
            swin_patch=swin_patch,
            swin_window=swin_window,
            swin_depth=swin_depth,
            swin_layout=swin_layout,
            decode_conj_nonzonal=decode_conj_nonzonal,
            bottleneck_df=df_latent_noise,
            use_activation_checkpointing=use_activation_checkpointing,
            use_gain_head=use_gain_head,
            use_noise_conditioning=train_diffusion_forcing,
            use_geometry_conditioning=use_geometry_conditioning,
            n_geo=n_geo,
            propagator_type=propagator_type,
            koopman_dim=koopman_dim,
            hnode_dim=hnode_dim,
            node_dt=node_dt,
            pca_lift_path=pca_lift_path,
            pca_lift_scope=pca_lift_scope,
            lift_hidden=lift_hidden,
            hnode_cells=hnode_cells,
            propagator_geo_cond=propagator_geo_cond,
            hnode_max_iters=hnode_max_iters,
            hnode_tol=hnode_tol,
            hnode_linear_solver=hnode_linear_solver,
            bottleneck_dim=bottleneck_dim,
            bottleneck_queries=bottleneck_queries,
            bottleneck_depth=bottleneck_depth,
            bottleneck_geo=bottleneck_geo,
        )
        if bottleneck_dim:
            if propagator_type != "none":
                raise ValueError("bottleneck_dim > 0 is implemented for propagator_type='none' (autoencoder training) only")
            if predict_residual:
                raise ValueError("bottleneck_dim > 0 needs predict_residual=False: the bottleneck must decode whole frames")
            # running mean / variance of the bottleneck latent (normalizes the latent
            # losses); only with a bottleneck, so older checkpoints still load strictly
            self.register_buffer("latent_mean", torch.zeros(bottleneck_dim))
            self.register_buffer("latent_var", torch.ones(bottleneck_dim))
            self.register_buffer("latent_stats_init", torch.zeros(()))

        if weights_path is not None:
            ckpt = torch.load(weights_path, map_location="cpu")
            state = ckpt.get("state_dict", ckpt)
            model_state = {
                k[len("model.") :]: v
                for k, v in state.items()
                if k.startswith("model.")
            }
            missing, unexpected = self.model.load_state_dict(model_state, strict=True)
            if missing:
                raise RuntimeError(f"Missing keys loading weights: {missing}")
            if unexpected:
                raise RuntimeError(f"Unexpected keys loading weights: {unexpected}")
            log.info(f"Loaded model weights from {weights_path}")

        if init_encoder_decoder_from is not None:
            # ADAPTED use case (not in the original weights_path path above): warm-start
            # encode()/decode() from an already-trained checkpoint (typically a
            # propagator_type=none run) while leaving propagator freshly initialized —
            # for isolating how well a propagator learns latent dynamics against a
            # *good* encoder/decoder, instead of both co-adapting from scratch around
            # an initially-random propagator. strict=False: the checkpoint is expected
            # to be missing every "propagator.*" key (new submodule, not yet trained);
            # anything else missing or unexpected indicates a real architecture
            # mismatch and is treated as an error, not silently ignored.
            ckpt = torch.load(init_encoder_decoder_from, map_location="cpu")
            state = ckpt.get("state_dict", ckpt)
            model_state = {
                k[len("model.") :]: v
                for k, v in state.items()
                if k.startswith("model.") and not k.startswith("model.propagator.")
            }
            # a larger bottleneck_dim (round-2 warm grid, AES2-PLAN): the checkpoint's d latent numbers become the first d of the new
            # latent (to_u rows, from_u columns copied; the new from_u columns zero), so the model starts as the checkpoint's function
            # and every size starts from the same model; the new to_u rows and the predictor keep their own initialization
            own = self.model.state_dict()
            resized = [k for k, v in model_state.items()
                       if k.startswith("bottleneck.") and k in own and own[k].shape != v.shape]
            for k in resized:
                v, new = model_state.pop(k), own[k].clone()
                if k in ("bottleneck.to_u.weight", "bottleneck.to_u.bias") and new.shape[0] > v.shape[0]:
                    new[: v.shape[0]] = v
                elif k == "bottleneck.from_u.weight" and new.shape[1] > v.shape[1]:
                    new.zero_()
                    new[:, : v.shape[1]] = v
                elif not k.startswith("bottleneck.predictor."):
                    raise RuntimeError(f"init_encoder_decoder_from: {k} {tuple(v.shape)} -> {tuple(new.shape)} cannot be embedded")
                if not k.startswith("bottleneck.predictor."):
                    model_state[k] = new
            if resized:
                log.info(f"init_encoder_decoder_from: bottleneck {resized} embedded / reinitialized for a larger bottleneck_dim")
            missing, unexpected = self.model.load_state_dict(model_state, strict=False)
            if unexpected:
                raise RuntimeError(
                    f"Unexpected keys loading encoder/decoder weights: {unexpected}"
                )
            # new submodules start from their own initialization: propagator,
            # bottleneck, and geometry_embed (zero-initialized output, so a model
            # gaining geometry conditioning starts exactly as the checkpoint)
            non_propagator_missing = [
                k for k in missing if not k.startswith(("propagator.", "bottleneck.", "geometry_embed."))
            ]
            if non_propagator_missing:
                raise RuntimeError(
                    "Missing non-propagator keys loading encoder/decoder weights "
                    f"(architecture mismatch?): {non_propagator_missing}"
                )
            log.info(
                f"Loaded encoder/decoder weights from {init_encoder_decoder_from} "
                f"({len(model_state)} tensors); new propagator/bottleneck ({len(missing)} tensors) "
                "left randomly initialized."
            )

        if train_loss_frames > 0 and (propagator_type == "none" or train_bptt_window > 0):
            raise ValueError(
                "train_loss_frames > 0 needs a latent rollout (propagator_type != 'none') and "
                "train_bptt_window = 0: frames without a loss are decoded under no_grad"
            )

        if hnode_checkpoint_windows:
            if propagator_type != "hnode":
                raise ValueError("hnode_checkpoint_windows requires propagator_type='hnode'")
            self.model.propagator.checkpoint_windows = True

        if hnode_stiffness_weight > 0:
            if propagator_type != "hnode":
                raise ValueError("hnode_stiffness_weight > 0 requires propagator_type='hnode'")
            self.model.propagator.stiffness_reg = True

        if freeze_encoder_decoder:
            n_frozen = n_trainable = 0
            for name, p in self.model.named_parameters():
                if name.startswith("propagator."):
                    n_trainable += p.numel()
                else:
                    p.requires_grad_(False)
                    n_frozen += p.numel()
            log.info(
                f"freeze_encoder_decoder=True: froze {n_frozen:,} encoder/decoder "
                f"params, left {n_trainable:,} propagator params trainable."
            )

        if freeze_encoder:
            # decoder-only retraining on a fixed latent (AES2 decoder test, 2026-11-06): every parameter of encode() and of
            # bottleneck.compress (plus the unused-for-decoding predictor) is frozen, so the latent map is the checkpoint's own
            if not bottleneck_dim:
                raise ValueError("freeze_encoder=True needs bottleneck_dim > 0")
            enc = ("ml_channel_bias", "patch_embed.", "spatial_pos", "spatial_encoder.", "noise_embed.", "temporal_encoder.",
                   "geometry_embed.", "bottleneck.queries", "bottleneck.attn_in.", "bottleneck.norm_kv.", "bottleneck.norm_q.",
                   "bottleneck.to_u.", "bottleneck.predictor.")
            n_frozen = n_trainable = 0
            for name, p in self.model.named_parameters():
                if name.startswith(enc):
                    p.requires_grad_(False)
                    n_frozen += p.numel()
                else:
                    n_trainable += p.numel()
            log.info(f"freeze_encoder=True: froze {n_frozen:,} encoder / compress params, {n_trainable:,} decoder-side params trainable")

        n_params = sum(p.numel() for p in self.parameters())
        log.info(
            f"LitGXViT total params (pre-FSDP): {n_params:,} ({n_params / 1e6:.1f} M)"
        )

    def forward(
        self,
        x: torch.Tensor,
        sigma: Optional[torch.Tensor] = None,
        geo: Optional[torch.Tensor] = None,
    ):
        out, log_gain = self.model(x, sigma=sigma, geo=geo)
        return out, log_gain

    def _forward_with_residual(
        self,
        x_in: torch.Tensor,
        sigma: Optional[torch.Tensor] = None,
        geo: Optional[torch.Tensor] = None,
    ):
        out, log_gain = self(x_in, sigma=sigma, geo=geo)
        if self.hparams.predict_residual:
            out = x_in[:, -1] + out
        return out, log_gain

    def _geo_from_meta(self, meta: dict, x_in: torch.Tensor) -> Optional[torch.Tensor]:
        """Extract meta['geo'] (dataset-wide z-scored geometry vector, see
        distdataset.attach_geo_conditioning) as a (B, n_geo) tensor matching x_in's
        device/dtype, or None if geometry conditioning is disabled. Raises if enabled
        but the batch's meta lacks 'geo' — only raw/raw_segmented dataset_type
        populates it, so this catches a dataset_type/config mismatch early instead of
        failing deep inside StellarFormer.forward with a less informative error."""
        if not (self.hparams.use_geometry_conditioning or self.hparams.get("bottleneck_geo", False)):
            return None
        if "geo" not in meta:
            raise RuntimeError(
                "use_geometry_conditioning=True requires meta['geo'], which only "
                "dataset_type raw/raw_segmented populates — check data.dataset_type."
            )
        return meta["geo"].to(device=x_in.device, dtype=x_in.dtype)

    def _match_rollout_dim(
        self, pred: torch.Tensor, y_tgt: torch.Tensor
    ) -> torch.Tensor:
        """Ensure prediction has the same rank as target for consistent saving."""
        if pred.ndim == y_tgt.ndim - 1:
            return pred.unsqueeze(1)
        if pred.ndim == y_tgt.ndim:
            return pred
        raise ValueError(
            f"Unexpected pred/target ranks: pred.ndim={pred.ndim}, y_tgt.ndim={y_tgt.ndim}"
        )

    def _align_target_for_loss(
        self, pred: torch.Tensor, y_tgt: torch.Tensor
    ) -> torch.Tensor:
        """Match target rank to prediction rank for loss computation.

        Always uses the first target frame — the one-step-ahead loss is defined
        against that frame regardless of how many frames y_tgt carries (data.rollout_steps
        may exceed 1, e.g. to give predict_step's autoregressive rollout ground truth).
        """
        if y_tgt.ndim == pred.ndim + 1:
            return y_tgt[:, 0]
        if y_tgt.ndim == pred.ndim:
            return y_tgt
        raise ValueError(
            f"Unexpected pred/target ranks for loss: pred.ndim={pred.ndim}, y_tgt.ndim={y_tgt.ndim}"
        )

    def _to_complex_view_input(self, x: torch.Tensor) -> torch.Tensor:
        """Cast to float32 and contiguous for view_as_complex (bf16 not supported)."""
        if x.dtype not in (torch.float16, torch.float32, torch.float64):
            x = x.float()
        return x.contiguous()

    def _meta_value_to_numpy(self, value):
        """Convert potentially nested metadata values to CPU numpy arrays."""
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()
        if isinstance(value, np.ndarray):
            return value
        if isinstance(value, (list, tuple)):
            converted = [self._meta_value_to_numpy(v) for v in value]
            if len(converted) == 0:
                return np.array([])
            try:
                return np.array(converted)
            except Exception:
                return np.array(converted, dtype=object)
        if isinstance(value, dict):
            return np.array([value], dtype=object)
        return np.array(value)

    def _merge_meta_batches(self, meta_batches):
        if not meta_batches:
            return {}
        meta_out = {}
        for k in meta_batches[0]:
            arrays = []
            for m in meta_batches:
                arr = self._meta_value_to_numpy(m[k])
                arrays.append(np.atleast_1d(arr))
            try:
                meta_out[f"meta_{k}"] = np.concatenate(arrays)
            except ValueError:
                # Shape mismatch across batches (e.g. last batch smaller) — flatten each
                meta_out[f"meta_{k}"] = np.concatenate([a.ravel() for a in arrays])
        return meta_out

    def _phys_scale_pred_true(self, pred_all, true_all, meta_out, species_dim=2):
        """Physical-unit pred/true via mode_scale. Pops meta_mode_scale out of meta_out.

        species_dim: axis in pred_all/true_all holding species, when mode_scale is
        per-species (N, Nsp). Default 2 assumes a rollout axis at dim 1 (val/test,
        where pred always carries a rollout axis via _match_rollout_dim). Pass 1 for
        arrays with no rollout axis (single-step predict saves).
        """
        if "meta_mode_scale" not in meta_out:
            return pred_all, true_all
        ms = meta_out.pop("meta_mode_scale")  # (N,) or (N, Nsp)
        if ms.ndim == 1:
            ms_exp = ms.reshape(ms.shape + (1,) * (pred_all.ndim - 1))
        else:
            lead = (1,) * (species_dim - 1)
            trail = (1,) * (pred_all.ndim - species_dim - 1)
            ms_exp = ms.reshape((ms.shape[0],) + lead + (ms.shape[1],) + trail)
        return pred_all * ms_exp, true_all * ms_exp

    def configure_callbacks(self):
        if self.hparams.get("stats_ckpt_windows", 0) > 0:
            return [RolloutStatsCheckpoint(self.hparams.stats_ckpt_windows)]
        return []

    def _free_rollout(self, x_in, steps, geo=None):
        """Free rollout as predict_step, without saving: the list of `steps`
        predictions (step 0 = the frame at the end of x_in)."""
        preds = []
        if self.hparams.propagator_type != "none":
            z, grid_shape, original_shape, z_prev = self._encode_for_rollout(x_in, geo=geo)
            state, last = None, x_in[:, -1]
            for k in range(steps):
                if k > 0:
                    z, state = self.model.propagate(z, state, z_prev=z_prev, geo=geo)
                dec, _ = self.model.decode(z, grid_shape, original_shape)
                pred = last + dec if self.hparams.predict_residual else dec
                preds.append(pred)
                last = pred
        else:
            window = x_in
            for k in range(steps):
                pred, _ = self._forward_with_residual(window, geo=geo)
                preds.append(pred)
                window = torch.cat([window[:, 1:], pred.unsqueeze(1)], dim=1)
        return preds

    def _random_y_shift(self, *tensors):
        """Random binormal (y) translation of each sample, the same for all its frames:
        mode ky_j (j = 0..Nky-1, ky = j * ky_min) is multiplied by exp(i j phi), phi
        uniform in [0, 2 pi). An exact symmetry of the flux-tube equations (the
        twist-and-shift boundary links modes of equal ky); heat flux and spectra are
        unchanged. Tensors end in (..., kx, ky, re/im); global or per-mode RMS
        normalization is unaffected (both are phase invariant)."""
        B = tensors[0].shape[0]
        phi = torch.rand(B, device=tensors[0].device, dtype=torch.float32) * (2 * math.pi)
        j = torch.arange(tensors[0].shape[-2], device=phi.device, dtype=torch.float32)
        rot = torch.polar(torch.ones_like(phi[:, None] * j), phi[:, None] * j)  # (B, Nky)
        out = []
        for t in tensors:
            c = torch.view_as_complex(t.float().contiguous())
            r = rot.view(B, *([1] * (c.ndim - 2)), -1)
            out.append(torch.view_as_real(c * r).to(t.dtype))
        return out

    def _bottleneck_step(self, batch, stage: str):
        """Autoencoder step with a latent bottleneck (bottleneck_dim > 0).

        Each of the R target frames (data.Tin = 1, target_gap = 0, data.rollout_steps
        = R; frame 0 is the input frame) is encoded on its own, compressed to u,
        expanded and decoded back to the whole frame; the reconstruction losses are
        averaged over the R frames. With R >= 3 consecutive latents u0, u1, u2, ...
        also:
          smooth     |u(t+1) - 2u(t) + u(t-1)|^2 / var(u)   (small acceleration)
          pred       |P(u(t), u(t-1)) - u(t+1)|^2 / var(u)   (P: bottleneck.predictor)
          roundtrip  |compress(encode(decode(u))) - u|^2 / var(u)
          scale      (mean u^2 - 1)^2   (fixes the latent's scale)
        var(u) is a running (EMA) per-dimension variance. Logged diagnostics:
        latent_step_ratio = rms one-step change / std(u) (want << 1) and
        latent_pred_skill = 1 - pred / persistence error (want > 0).
        """
        x_in, y_tgt, meta = batch
        hp = self.hparams
        is_train = stage == "train"
        geo = self._geo_from_meta(meta, x_in)
        if is_train and hp.get("train_shift_aug", False):
            x_in, y_tgt = self._random_y_shift(x_in, y_tgt)
        frames = y_tgt
        B, R = frames.shape[:2]
        bn = self.model.bottleneck
        xf = frames.reshape(B * R, 1, *frames.shape[2:])
        geo_r = geo.repeat_interleave(R, dim=0) if geo is not None else None
        with torch.set_grad_enabled(torch.is_grad_enabled() and not hp.get("freeze_encoder", False)):
            z, grid_shape, original_shape = self.model.encode(xf, geo=geo_r)
            u = bn.compress(z)
        sigma = None
        if is_train and hp.get("df_latent_noise", False):
            # diffusion forcing on the latent: decode u + sigma * std(u) * eps, conditioned on sigma; the latent regularizers below use the
            # clean u. sigma log-uniform in [df_sigma_min, df_sigma_max] (units of the latent's EMA per-dimension std, 1 before the EMA
            # is initialized), a df_clean_frac share at 0. Validation decodes clean (sigma None), so val_loss stays comparable.
            n = u.shape[0]
            lo, hi = math.log(float(hp.df_sigma_min)), math.log(float(hp.df_sigma_max))
            sigma = torch.exp(lo + (hi - lo) * torch.rand(n, device=u.device))
            sigma = torch.where(torch.rand(n, device=u.device) < float(hp.df_clean_frac), torch.zeros_like(sigma), sigma)
            std = (self.latent_var.clamp_min(1e-8).sqrt() if self.latent_stats_init.item() > 0 else torch.ones(u.shape[1], device=u.device))
            u_dec = u + (sigma[:, None] * std[None, :]).to(u.dtype) * torch.randn_like(u)
        else:
            u_dec = u
        out, log_gain = self.model.decode(bn.expand(u_dec, geo_r, sigma=sigma), grid_shape, original_shape)
        pred = out.view(B, R, *out.shape[1:])

        losses = [0.0] * 7  # main, amp, phase, moment, gain, transport, flux
        for j in range(R):
            terms = list(self._compute_losses(pred[:, j], frames[:, j], B, None))
            terms.append(self._compute_flux_loss(pred[:, j], frames[:, j], meta, B)
                         if hp.loss_flux_weight > 0 else torch.zeros((), device=pred.device))
            losses = [a + b / R for a, b in zip(losses, terms)]
        loss_main, loss_amp, loss_phase, loss_moment, loss_gain, loss_transport, loss_flux = losses
        total = (loss_main + hp.loss_amp_weight * loss_amp + hp.loss_phase_weight * loss_phase
                 + hp.loss_moment_weight * loss_moment + hp.loss_transport_weight * loss_transport
                 + hp.loss_flux_weight * loss_flux)
        w_mlE = float(hp.get("loss_ml_energy_weight", 0.0) or 0.0)
        if w_mlE > 0 or not is_train:
            # per-(species, m, l) energy (2026-11-06): the released AEs decode ion (m 2, l 1-3) at x27-650 of the true |G|^2 and most low
            # moments short (AES-LOG). log-MSE of the mean |G|^2 per (species, m, l), scale-free per frame and species; the floor (1e-3 of
            # the species' mean per-mode energy) keeps near-empty true modes from dominating unless the decoded energy exceeds it
            def _mlE(p2, t2, dims):  # p2, t2: |G|^2 slices; dims: everything below (species, m, l)
                Ep, Et = p2.mean(dim=dims), t2.mean(dim=dims)  # (B, R, Nsp, Nm, Nl)
                fl = 1e-3 * Et.mean(dim=(-2, -1), keepdim=True).clamp_min(1e-30)
                return ((Ep + fl).log() - (Et + fl).log()).pow(2).mean()
            p2, t2 = pred.float().pow(2), frames.float().pow(2)  # (B, R, Nsp, Nm, Nl, th, kx, ky, 2)
            loss_mlE = _mlE(p2, t2, (-4, -3, -2, -1))
            # zonal split (2026-11-07): with one total per moment, runs with little zonal energy gave it up first (zonal |G|^2 x0.2-0.4 on
            # gate runs B and C at XS and XL) while the non-zonal excess went; the zonal column gets its own per-moment match
            loss_mlE_z = _mlE(p2[..., 0, :], t2[..., 0, :], (-3, -2, -1))
            loss_mlE_nz = _mlE(p2[..., 1:, :], t2[..., 1:, :], (-4, -3, -2, -1))
            if hp.get("loss_ml_energy_split", False):
                loss_mlE = 0.5 * (loss_mlE_z + loss_mlE_nz)
            if w_mlE > 0:
                total = total + w_mlE * loss_mlE
        else:
            loss_mlE = None

        U = u.float().view(B, R, -1)
        if is_train:
            with torch.no_grad():
                m, v = U.mean(dim=(0, 1)), U.var(dim=(0, 1), unbiased=False) if B * R > 1 else None
                if self.latent_stats_init.item() == 0:
                    self.latent_mean.copy_(m)
                    self.latent_var.copy_(v if v is not None else torch.ones_like(m))
                    self.latent_stats_init.fill_(1.0)
                else:
                    d = 0.99
                    self.latent_var.mul_(d).add_((1 - d) * ((U - self.latent_mean) ** 2).mean(dim=(0, 1)))
                    self.latent_mean.mul_(d).add_((1 - d) * m)
        var = self.latent_var.mean().clamp_min(1e-8)
        log = {}
        lat_w = hp.latent_smooth_weight + hp.latent_pred_weight + hp.latent_roundtrip_weight
        if R >= 2:
            step = U[:, 1:] - U[:, :-1]
            log["latent_step_ratio"] = torch.sqrt((step ** 2).mean() / var).detach()
        if R >= 3:
            smooth = ((U[:, 2:] - 2 * U[:, 1:-1] + U[:, :-2]) ** 2).mean() / var
            P = bn.predictor(torch.cat([U[:, 1:-1], U[:, :-2]], dim=-1).to(u.dtype)).float()
            pred_err = ((P - U[:, 2:]) ** 2).mean() / var
            pers_err = ((U[:, 1:-1] - U[:, 2:]) ** 2).mean() / var
            total = total + hp.latent_smooth_weight * smooth + hp.latent_pred_weight * pred_err
            log.update(latent_smooth=smooth.detach(), latent_pred=pred_err.detach(),
                       latent_pred_skill=(1 - pred_err / pers_err.clamp_min(1e-12)).detach())
        if hp.latent_roundtrip_weight > 0:
            z2, _, _ = self.model.encode(out.detach().unsqueeze(1), geo=geo_r)
            rt = ((bn.compress(z2).float() - U.view(B * R, -1).detach()) ** 2).mean() / var
            total = total + hp.latent_roundtrip_weight * rt
            log["latent_roundtrip"] = rt.detach()
        if lat_w > 0:
            scale = (U.pow(2).mean() - 1) ** 2
            total = total + hp.latent_scale_weight * scale
        log["latent_rms"] = U.pow(2).mean().sqrt().detach()
        w_pre = float(getattr(hp, "loss_pre_stage4_weight", 0.0) or 0.0)
        if w_pre > 0 and is_train:  # frames before the run's stage-4 start (stages 1-3) weighted w_pre; weight 1 after
            if getattr(self, "_ss_start", None) is None:
                import json as _json
                bd = _json.load(open(hp.stage_bounds))
                # keyed by "<ref dir>/<run dir>" (AES, 2026-10-21): the run names repeat across the Campaign-3 geometries, so a
                # basename key would mix their stage-4 starts; runs with no stage-4 start (ss_start null) get weight 1 throughout
                self._ss_start = {"/".join(str(v["run"]).rstrip("/").split("/")[-2:]): float(v["ss_start"])
                                  for v in bd.values() if v.get("run") and v.get("ss_start") is not None}
                # guard (-ae2 fourth check, F): a key that misses the file silently gets weight 1, so a path-format mismatch would
                # train every run unweighted with no error. Count the module's training runs found in the file; none found with
                # w_pre != 1 is an error. The logged train_pre_frac is the second check (XS1: ~0.69 = 212 / 309 of the frames).
                try:
                    ds = self.trainer.datamodule.train_ds
                    for _ in range(6):  # GXDatasetWithIndices -> GXDistDataset (DDStore) -> GXSegmentedFrameDataset
                        if hasattr(ds, "meta_list") or not hasattr(ds, "dataset"):
                            break
                        ds = ds.dataset
                    metas = getattr(ds, "meta_list", None) or []
                    run_keys = sorted({"/".join(str(m["path"]).rstrip("/").split("/")[-2:]) for m in metas if "path" in m})
                except Exception:  # no datamodule (e.g. a manual training loop): only the file's size is known
                    run_keys = []
                found = [k for k in run_keys if k in self._ss_start]
                logging.getLogger(__name__).info(  # `log` is the metrics dict here
                    f"loss_pre_stage4_weight {w_pre}: {hp.stage_bounds} holds a stage-4 start for {len(found)} of "
                    f"{len(run_keys)} training runs ({len(self._ss_start)} entries in the file)")
                if run_keys and not found and w_pre != 1.0:
                    raise RuntimeError(f"loss_pre_stage4_weight {w_pre} but none of the {len(run_keys)} training runs is in "
                                       f"{hp.stage_bounds} (first key {run_keys[0]!r}): path-format mismatch?")
                if not run_keys and w_pre != 1.0:  # the check is blind (no datamodule, or an unexpected wrapper): say so (-ae2 G2)
                    logging.getLogger(__name__).warning(
                        f"loss_pre_stage4_weight {w_pre}: could not list the training runs from the datamodule "
                        f"({type(getattr(self.trainer, 'datamodule', None)).__name__}); the stage-4 lookup is unchecked")
            paths = meta["path"] if isinstance(meta["path"], (list, tuple)) else [meta["path"]]
            ts = torch.as_tensor(meta["t_start"]).detach().to("cpu", torch.float32).view(-1)
            # a run with no stage-4 start (not in the file, or ss_start null) is weighted 1 throughout: default -inf, so pre = 0
            # (the earlier +inf default made every frame of such a run "pre-stage-4", -prob review of d77225a)
            ss = torch.tensor([self._ss_start.get("/".join(str(pp).rstrip("/").split("/")[-2:]), float("-inf")) for pp in paths], dtype=torch.float32)
            pre = (ts < ss).to(total.device, total.dtype)
            total = total * (1.0 + (w_pre - 1.0) * pre).mean()
            log["pre_frac"] = pre.mean()

        log_kw = dict(on_step=is_train, on_epoch=not is_train, batch_size=B, sync_dist=not is_train)
        self.log(f"{stage}_loss", total, prog_bar=True, **log_kw)
        self.log(f"{stage}_loss_main", loss_main, **log_kw)
        self.log(f"{stage}_loss_transport", loss_transport, **log_kw)
        self.log(f"{stage}_loss_flux", loss_flux, **log_kw)
        if loss_mlE is not None:
            self.log(f"{stage}_loss_ml_energy", loss_mlE, **log_kw)
            self.log(f"{stage}_loss_ml_energy_z", loss_mlE_z, **log_kw)
            self.log(f"{stage}_loss_ml_energy_nz", loss_mlE_nz, **log_kw)
        if hp.loss_flux_weight > 0 and getattr(self, "_flux_ky_wrong", None) is not None:
            self.log(f"{stage}_flux_ky_wrong", self._flux_ky_wrong, **log_kw)  # last of the R frames
            for sp, v in enumerate(self._flux_ky_wrong_sp):
                self.log(f"{stage}_flux_ky_wrong_s{sp}", v, **log_kw)  # 0 ions, 1 electrons: a one-species flip reads ~0.5 in the mean
        for k, v in log.items():
            self.log(f"{stage}_{k}", v, **log_kw)
        return total

    def _shared_step(self, batch, stage: str):
        x_in, y_tgt, meta = batch
        if self.model.bottleneck is not None:
            return self._bottleneck_step(batch, stage)
        if stage == "train" and self.hparams.get("train_shift_aug", False):
            x_in, y_tgt = self._random_y_shift(x_in, y_tgt)
        geo = self._geo_from_meta(meta, x_in)

        if not torch.isfinite(x_in).all():
            raise RuntimeError(
                f"Non-finite values found in input batch at epoch={self.current_epoch}, stage={stage}."
            )

        is_train = stage == "train"
        bs = x_in.size(0)

        window_sigma = None
        if is_train and self.hparams.train_noise_std > 0:
            # The model only ever sees clean, real windows during single-step teacher
            # forcing, but at predict time it's fed its own (imperfect) predictions
            # autoregressively. Perturbing the input here narrows that train/test gap
            # without the cost of a full multi-step rollout.
            x_in = x_in + self.hparams.train_noise_std * torch.randn_like(x_in)
        elif is_train and self.hparams.train_diffusion_forcing:
            # Diffusion-forcing style noise injection: an independently-sampled noise
            # level per frame in the window (not one shared magnitude for the whole
            # window like train_noise_std), with the model told what that level is
            # via StellarFormer's noise_embed. Generalizes train_noise_std so the
            # model can learn "this frame is nearly clean" vs. "this frame is my own
            # several-steps-old guess" instead of being blindly robust to one fixed
            # corruption magnitude.
            Tin = x_in.size(1)
            log_min = math.log(self.hparams.train_df_sigma_min)
            log_max = math.log(self.hparams.train_df_sigma_max)
            window_sigma = torch.exp(
                torch.rand(bs, Tin, device=x_in.device, dtype=x_in.dtype)
                * (log_max - log_min)
                + log_min
            )
            x_in = x_in + window_sigma.view(bs, Tin, 1, 1, 1, 1, 1, 1, 1) * torch.randn_like(x_in)

        rollout_steps = 1
        if is_train and self.hparams.train_rollout_steps > 1:
            target_steps = self.hparams.train_rollout_steps
            warmup = self.hparams.train_rollout_curriculum_epochs
            if warmup > 0:
                # Ramp 1 -> target_steps linearly over `warmup` epochs instead of
                # fixing the full rollout from epoch 0, so early training isn't
                # spent unrolling a still-garbage model. 0 = original behavior
                # (immediate target_steps).
                frac = min(1.0, self.current_epoch / warmup)
                rollout_steps = 1 + int(round((target_steps - 1) * frac))
            else:
                rollout_steps = target_steps
            if y_tgt.size(1) < rollout_steps:
                raise RuntimeError(
                    f"train_rollout_steps={rollout_steps} requires y_tgt with at least "
                    f"that many target frames, got {y_tgt.size(1)}. Check data.rollout_steps."
                )

        # Latent-only rollout (propagator_type != "none"): encode the real window
        # once, then advance z in latent space for steps k>0 instead of decoding
        # to G and re-running encode() on a shifted window each step (see
        # StellarFormer.propagate). window_sigma is guaranteed None here — the
        # two are mutually exclusive, enforced at __init__.
        use_latent_rollout = self.hparams.propagator_type != "none"
        if use_latent_rollout:
            z, grid_shape, original_shape, z_prev = self._encode_for_rollout(x_in, sigma=window_sigma, geo=geo)
            prop_state = None
            last_frame = x_in[:, -1]
        else:
            window = x_in
        # train_loss_frames > 0 (latent rollout only): the whole rollout still
        # runs, but only a random subset of frames k >= 1 is decoded with grad
        # and gets a loss (an unbiased estimate of the mean over frames, as in
        # HNODE's training). The other frames are decoded under no_grad only to
        # advance predict_residual's base, or not at all without it.
        loss_frames = None
        if is_train and use_latent_rollout and self.hparams.train_loss_frames > 0 and rollout_steps > 1:
            g = torch.Generator().manual_seed(1_000_003 * self.global_step + self.global_rank)
            n_pick = min(self.hparams.train_loss_frames, rollout_steps - 1)
            loss_frames = set((torch.randperm(rollout_steps - 1, generator=g)[:n_pick] + 1).tolist())
        n_loss_terms = rollout_steps if loss_frames is None else len(loss_frames)

        # latent consistency (training only): the propagated latent at a loss frame
        # is compared with the encoder's latent of the true window ending at that
        # frame, built from x_in and the target frames (y_tgt[:, 0] repeats
        # x_in's last frame when target_gap = 0). The target is detached.
        lc_w = self.hparams.latent_consistency_weight if (is_train and use_latent_rollout) else 0.0
        loss_lc, n_lc = 0.0, 0
        if lc_w > 0:
            gap0 = torch.allclose(y_tgt[:, 0], x_in[:, -1])
            seq = torch.cat([x_in, y_tgt[:, 1:] if gap0 else y_tgt], dim=1)
            Te = x_in.size(1) - max(0, self.hparams.hnode_init_frames - 2)
            last0 = x_in.size(1) - 1 + (0 if gap0 else 1)

        total = 0.0
        loss_main = loss_amp = loss_phase = loss_moment = loss_gain = loss_transport = (
            loss_flux
        ) = 0.0
        for k in range(rollout_steps):
            has_loss = loss_frames is None or k in loss_frames
            if use_latent_rollout:
                if k > 0:
                    z, prop_state = self.model.propagate(z, prop_state, z_prev=z_prev, geo=geo)
                if not has_loss and not self.hparams.predict_residual:
                    continue
                with torch.set_grad_enabled(torch.is_grad_enabled() and has_loss):
                    dec_out, log_gain = self.model.decode(z, grid_shape, original_shape)
                pred = last_frame + dec_out if self.hparams.predict_residual else dec_out
            else:
                pred, log_gain = self._forward_with_residual(window, sigma=window_sigma, geo=geo)

            if not torch.isfinite(pred).all():
                raise RuntimeError(
                    f"Model produced non-finite prediction at epoch={self.current_epoch}, "
                    f"stage={stage}, rollout step={k}."
                )

            if has_loss:
                y_loss = (
                    y_tgt[:, k]
                    if rollout_steps > 1
                    else self._align_target_for_loss(pred, y_tgt)
                )
                (
                    step_loss_main,
                    step_loss_amp,
                    step_loss_phase,
                    step_loss_moment,
                    step_loss_gain,
                    step_loss_transport,
                ) = self._compute_losses(pred, y_loss, bs, log_gain)

                step_loss_flux = torch.tensor(0.0, device=pred.device)
                if self.hparams.loss_flux_weight > 0:
                    step_loss_flux = self._compute_flux_loss(pred, y_loss, _meta, bs)

                if lc_w > 0 and k > 0:
                    i = last0 + k
                    with torch.no_grad():
                        z_true, _, _ = self.model.encode(seq[:, i - Te + 1 : i + 1], geo=geo)
                    z_true = z_true.detach()
                    step_lc = (z - z_true).square().mean() / z_true.var().clamp(min=1e-12)
                    total = total + lc_w * step_lc
                    loss_lc = loss_lc + step_lc.detach()
                    n_lc += 1
                total = total + (
                    step_loss_main
                    + self.hparams.loss_amp_weight * step_loss_amp
                    + self.hparams.loss_phase_weight * step_loss_phase
                    + self.hparams.loss_moment_weight * step_loss_moment
                    + self.hparams.loss_gain_weight * step_loss_gain
                    + self.hparams.loss_transport_weight * step_loss_transport
                    + self.hparams.loss_flux_weight * step_loss_flux
                )
                loss_main = loss_main + step_loss_main
                loss_amp = loss_amp + step_loss_amp
                loss_phase = loss_phase + step_loss_phase
                loss_moment = loss_moment + step_loss_moment
                loss_gain = loss_gain + step_loss_gain
                loss_transport = loss_transport + step_loss_transport
                loss_flux = loss_flux + step_loss_flux

            if k < rollout_steps - 1:
                # Feed the model's own prediction back in: this exposes it to the
                # kind of imperfect input it sees during autoregressive rollout at
                # predict time, without paying for full backprop-through-time
                # (which would multiply activation memory by rollout_steps for one
                # combined backward pass under Lightning's automatic optimization).
                # By default every transition is detached (train_bptt_window=0),
                # matching the original behavior. Keeping the last
                # train_bptt_window transitions attached lets a later step's loss
                # backprop into an earlier step's prediction/weights — direct
                # signal for how today's error affects tomorrow's loss, on top of
                # the exposure-bias fix above.
                transitions_from_end = (rollout_steps - 2) - k
                keep_grad = transitions_from_end < self.hparams.train_bptt_window
                fed = pred if keep_grad else pred.detach()
                if use_latent_rollout:
                    # z itself already carries the propagated state forward (via
                    # propagate() at the top of the next iteration); only the
                    # residual base needs updating here.
                    last_frame = fed
                else:
                    if window_sigma is not None:
                        # Assign the newly fed-back frame its own sampled noise level
                        # (independent of the levels already in the window) and inject
                        # matching noise, so every frame the model ever conditions on
                        # — whether from real data or its own rollout — carries a known,
                        # explicit corruption level rather than an assumed-clean one.
                        log_min = math.log(self.hparams.train_df_sigma_min)
                        log_max = math.log(self.hparams.train_df_sigma_max)
                        step_sigma = torch.exp(
                            torch.rand(bs, device=fed.device, dtype=fed.dtype)
                            * (log_max - log_min)
                            + log_min
                        )
                        fed = fed + step_sigma.view(bs, 1, 1, 1, 1, 1, 1, 1) * torch.randn_like(fed)
                        window_sigma = torch.cat(
                            [window_sigma[:, 1:], step_sigma.unsqueeze(1)], dim=1
                        )
                    window = torch.cat([window[:, 1:], fed.unsqueeze(1)], dim=1)

        total = total / n_loss_terms
        loss_main = loss_main / n_loss_terms
        loss_amp = loss_amp / n_loss_terms
        loss_phase = loss_phase / n_loss_terms
        loss_moment = loss_moment / n_loss_terms
        loss_gain = loss_gain / n_loss_terms
        loss_transport = loss_transport / n_loss_terms
        loss_flux = loss_flux / n_loss_terms

        hnode_iters = hnode_stiffness = None
        if use_latent_rollout and self.hparams.propagator_type == "hnode":
            hnode_iters, hnode_stiffness = self.model.propagator.pop_window_stats()
            if hnode_stiffness is not None:
                total = total + self.hparams.hnode_stiffness_weight * hnode_stiffness.to(total.dtype)

        log_kw = dict(
            on_step=is_train,
            on_epoch=not is_train,
            batch_size=bs,
            sync_dist=not is_train,
        )
        if is_train and self.hparams.train_rollout_steps > 1:
            self.log(
                "train_rollout_steps_effective",
                float(rollout_steps),
                on_step=False,
                on_epoch=True,
                batch_size=bs,
                sync_dist=False,
            )
        self.log(f"{stage}_loss", total, prog_bar=True, **log_kw)
        if n_lc:
            self.log(f"{stage}_latent_consistency", loss_lc / n_lc, **log_kw)
        self.log(f"{stage}_loss_main", loss_main, **log_kw)
        self.log(f"{stage}_loss_amp", loss_amp, **log_kw)
        self.log(f"{stage}_loss_phase", loss_phase, **log_kw)
        self.log(f"{stage}_loss_moment", loss_moment, **log_kw)
        self.log(f"{stage}_loss_transport", loss_transport, **log_kw)
        self.log(f"{stage}_loss_flux", loss_flux, **log_kw)
        if hnode_iters is not None:
            self.log(f"{stage}_hnode_newton_iters", float(hnode_iters), **log_kw)
        if hnode_stiffness is not None:
            self.log(f"{stage}_hnode_stiffness", hnode_stiffness.detach().float(), **log_kw)
        return total

    def _compute_losses(
        self, pred: torch.Tensor, y_loss: torch.Tensor, bs: int, log_gain=None
    ):
        pred_c = torch.view_as_complex(self._to_complex_view_input(pred))
        tgt_c = torch.view_as_complex(self._to_complex_view_input(y_loss))
        diff_c = pred_c - tgt_c

        eps_sq = float(self.hparams.charbonnier_eps) ** 2
        magnitude_sq = torch.clamp(torch.abs(diff_c) ** 2, min=0.0)

        if self.hparams.loss_type == "mse":
            per_elem = magnitude_sq
        elif self.hparams.loss_type == "charbonnier":
            per_elem = torch.sqrt(magnitude_sq + eps_sq)
        elif self.hparams.loss_type == "log_mse":
            # Equal gradient weight across the full dynamic range of amplitudes.
            # Clamp prevents log(~0) → gradient explosion near zero.
            eps_log = float(self.hparams.charbonnier_eps)
            per_elem = (
                torch.log(pred_c.abs().clamp(min=eps_log))
                - torch.log(tgt_c.abs().clamp(min=eps_log))
            ) ** 2
        else:
            raise ValueError(
                f"Unsupported loss_type={self.hparams.loss_type}. "
                "Use one of: mse, charbonnier, log_mse"
            )

        # Weight each element by target amplitude^2 so extreme events contribute
        # more gradient than the floor, pulling the scatter slope toward 1.
        if self.hparams.loss_amp_weighted:
            amp_w = (tgt_c.abs().detach() + 1e-3) ** 2
            if self.hparams.loss_amp_weight_per_species:
                # Option C: normalize per-species so each species contributes equally
                # regardless of absolute amplitude differences.
                amp_w = amp_w / amp_w.mean(
                    dim=(0, 2, 3, 4, 5, 6), keepdim=True
                ).clamp_min(1e-6)
            else:
                amp_w = amp_w / amp_w.mean().clamp_min(1e-6)
            per_elem = per_elem * amp_w

        # (m, l) weighted average: lower-order modes weighted more.
        weight = self.ml_weight.view(1, 1, self.hparams.Nm, self.hparams.Nl, 1, 1, 1)
        # Option B: per-species loss weight — broadcasts over (B, Nsp, theta, kx, ky)
        sp_w = self.species_weight.view(1, -1, 1, 1, 1)
        loss = ((per_elem * weight).sum(dim=(2, 3)) * sp_w).mean()

        if not torch.isfinite(loss):
            raise RuntimeError(
                "Non-finite main loss detected: "
                f"epoch={self.current_epoch}, "
                f"pred_abs_max={pred.abs().max().item():.6e}, "
                f"target_abs_max={y_loss.abs().max().item():.6e}"
            )

        # ml_weight-weighted log-amplitude error, suppresses spurious high-order mode growth.
        eps_amp = 1e-6
        log_amp_err = (
            torch.log(pred_c.abs() + eps_amp) - torch.log(tgt_c.abs() + eps_amp)
        ) ** 2  # (B, Nsp, Nm, Nl, theta, kx, ky)
        loss_amp = ((log_amp_err * weight).sum(dim=(2, 3)) * sp_w).mean()
        # kperp²-weighted phase loss — low-kperp (transport-relevant) modes weighted more.
        kperp_w_sqrt = (1.0 / (1.0 + self.kperp2_proxy)).sqrt()  # (1,1,1,1,1,kx,ky,1)
        pred_wf = (pred * kperp_w_sqrt).reshape(bs, -1).float()
        tgt_wf = (y_loss * kperp_w_sqrt).reshape(bs, -1).float()
        dot = torch.sum(pred_wf * tgt_wf, dim=1)
        pred_norm = torch.linalg.vector_norm(pred_wf, dim=1).clamp_min(1e-6)
        tgt_norm = torch.linalg.vector_norm(tgt_wf, dim=1).clamp_min(1e-6)
        cos = torch.clamp(dot / (pred_norm * tgt_norm), min=-1.0, max=1.0)
        loss_phase = 1.0 - cos.mean()

        # Charbonnier on the 4 physical moments: n (0,0), upar (1,0), tpar (2,0,×√2), tperp (0,1).
        sqrt2 = math.sqrt(2.0)

        def _moment_charbonnier(p_slice, t_slice, scale=1.0):
            p_c = torch.view_as_complex(
                self._to_complex_view_input((p_slice * scale).contiguous())
            )
            t_c = torch.view_as_complex(
                self._to_complex_view_input((t_slice * scale).contiguous())
            )
            d_sq = torch.clamp(torch.abs(p_c - t_c) ** 2, min=0.0)
            return torch.mean(torch.sqrt(d_sq + eps_sq))

        n_sp = self.hparams.n_species
        loss_moment = sum(
            self.species_weight[sp]
            * (
                self.moment_weight[0]
                * _moment_charbonnier(pred[:, sp, 0, 0], y_loss[:, sp, 0, 0])  # density
                + self.moment_weight[1]
                * _moment_charbonnier(pred[:, sp, 1, 0], y_loss[:, sp, 1, 0])  # upar
                + self.moment_weight[2]
                * _moment_charbonnier(
                    pred[:, sp, 2, 0], y_loss[:, sp, 2, 0], sqrt2
                )  # tpar
                + self.moment_weight[3]
                * _moment_charbonnier(pred[:, sp, 0, 1], y_loss[:, sp, 0, 1])  # tperp
            )
            for sp in range(n_sp)
        ) / (4.0 * n_sp)

        # Transport proxy: Q ∝ Σ_ky ky · Im(Φ*×T_perp), Φ_approx = n/(1+kperp²).
        loss_transport = torch.tensor(0.0, device=pred.device)
        if self.hparams.loss_transport_weight > 0:
            kperp2 = self.kperp2_proxy[0, 0, 0, 0, 0, :, :, 0]  # (kx, ky)
            ky_w = self.ky_grid  # (ky,)
            eps_q = float(self.hparams.charbonnier_eps)
            for sp in range(n_sp):
                n_p = pred_c[:, sp, 0, 0]  # density (B, theta, kx, ky) complex
                T_p = pred_c[:, sp, 0, 1]  # Tperp   (B, theta, kx, ky) complex
                n_t = tgt_c[:, sp, 0, 0]
                T_t = tgt_c[:, sp, 0, 1]
                denom = 1.0 + kperp2
                Phi_p = n_p / denom
                Phi_t = n_t / denom
                Q_p = ((torch.conj(Phi_p) * T_p).imag * ky_w).mean(
                    dim=(-3, -2, -1)
                )  # (B,)
                Q_t = ((torch.conj(Phi_t) * T_t).imag * ky_w).mean(dim=(-3, -2, -1))
                # log-magnitude loss: penalises relative amplitude of transport proxy
                loss_transport = loss_transport + self.species_weight[sp] * F.mse_loss(
                    torch.log(Q_p.abs() + eps_q),
                    torch.log(Q_t.abs() + eps_q),
                )
            loss_transport = loss_transport / n_sp

        # Gain auxiliary loss: supervise log_gain toward per-mode log-RMS of target.
        # With predict_residual=True the gain is applied AFTER residual addition (in
        # _forward_with_residual), so pred already includes x_in[-1] and log_gain
        # correctly targets the absolute G_next amplitude.
        loss_gain = torch.tensor(0.0, device=pred.device)
        if log_gain is not None and self.hparams.loss_gain_weight > 0:
            eps_gain = 1e-6
            tgt_mode_rms = (
                tgt_c.abs().mean(dim=(-3, -2, -1)).detach()
            )  # (B, Nsp, Nm, Nl)
            loss_gain = F.mse_loss(log_gain, torch.log(tgt_mode_rms + eps_gain))

        for tag, val in [
            ("amp", loss_amp),
            ("phase", loss_phase),
            ("moment", loss_moment),
            ("gain", loss_gain),
            ("transport", loss_transport),
        ]:
            if not torch.isfinite(val):
                raise RuntimeError(
                    f"Non-finite {tag} loss detected at epoch={self.current_epoch}."
                )
        return loss, loss_amp, loss_phase, loss_moment, loss_gain, loss_transport

    _FLUX_META_KEYS = (
        "gds2", "gds21", "gds22", "bmag", "jacobian", "grho_big", "kx_fft", "ky",
        "shat", "beta", "fphi", "fapar", "fbpar",
        "species_z", "species_mass", "species_dens", "species_temp", "mode_scale",
    )

    def _compute_flux_loss(self, pred: torch.Tensor, y_loss: torch.Tensor, meta: dict, bs: int):
        """Real transport loss: differentiable heat-flux/particle-flux computed from the
        actual predicted vs. true G (via _torch_field_solve/_torch_heat_and_particle_flux,
        validated to ~1e-7 rel err against native GX HeatFlux_st/ParticleFlux_st), using
        per-sample geometry loaded into batch meta by distdataset.GXFrameDataset. Replaces
        the crude index-based Φ_approx=n/(1+kperp²) proxy used by loss_transport.
        """
        missing = [k for k in self._FLUX_META_KEYS if k not in meta]
        if missing:
            raise RuntimeError(
                f"loss_flux_weight > 0 requires geometry in batch meta, missing: {missing}. "
                "This dataset was likely built before distdataset.GXFrameDataset started "
                "loading geometry/species arrays into meta — regenerate it, or set "
                "loss_flux_weight=0."
            )

        device = pred.device
        dt = torch.float64

        def g(k):
            return meta[k].to(device=device, dtype=dt)

        gds2, gds21, gds22, bmag = g("gds2"), g("gds21"), g("gds22"), g("bmag")
        jacobian, grho_big = g("jacobian"), g("grho_big")
        kx_fft, ky, shat, beta = g("kx_fft"), g("ky"), g("shat"), g("beta")

        # fphi/fapar/fbpar select field_solve's control flow (Python floats, not tensor
        # ops) — assumed constant across a batch since it's a fixed physics setting per
        # simulation family, not something that varies per-sample within one training run.
        fphi = float(meta["fphi"].reshape(-1)[0])
        fapar = float(meta["fapar"].reshape(-1)[0])
        fbpar = float(meta["fbpar"].reshape(-1)[0])

        n_sp = self.hparams.n_species
        species_t = [
            dict(
                z=g("species_z")[:, sp],
                mass=g("species_mass")[:, sp],
                dens=g("species_dens")[:, sp],
                temp=g("species_temp")[:, sp],
            )
            for sp in range(n_sp)
        ]

        # G arrives with k_x in sorted order (the loader fftshifts it: distdataset
        # roll(kx=Nkx // 2)), but meta["kx_fft"] is in FFT order; roll it the same way
        # (as physics_scores.geometry does), or every k_x column of G gets another
        # column's k_perp and the field solve divides by near-zero factors.
        kx_sorted = torch.roll(kx_fft, kx_fft.shape[-1] // 2, dims=-1)
        kperp2 = _torch_kperp2(kx_sorted, ky, gds2, gds21, gds22, bmag, shat)  # (B,Nz,Nkx,Nky)
        flux_fac = jacobian / (jacobian * grho_big).sum(dim=1, keepdim=True)  # (B,Nz)

        # De-normalize pred/y_loss (training-space units) to physical units — the flux
        # formulas' Bessel-weighted (m,l) sums and beta scaling are only meaningful in
        # physical G, not the per-sample-rescaled training representation.
        ms = meta["mode_scale"].to(device=device, dtype=dt)
        pred_c = torch.view_as_complex(self._to_complex_view_input(pred)).to(torch.complex128)
        tgt_c = torch.view_as_complex(self._to_complex_view_input(y_loss)).to(torch.complex128)
        if ms.ndim == 1:
            ms_exp = ms.view(ms.shape[0], *([1] * (pred_c.ndim - 1)))
        else:
            ms_exp = ms.view(ms.shape[0], ms.shape[1], *([1] * (pred_c.ndim - 2)))
        pred_phys = pred_c * ms_exp
        tgt_phys = tgt_c * ms_exp

        Nl = self.hparams.Nl
        Phi_p, Apar_p, Bpar_p = _torch_field_solve(
            pred_phys, kperp2, bmag, species_t, beta, Nl, fphi, fapar, fbpar
        )
        Phi_t, Apar_t, Bpar_t = _torch_field_solve(
            tgt_phys, kperp2, bmag, species_t, beta, Nl, fphi, fapar, fbpar
        )
        HQ_p, HP_p, HQk_p = _torch_heat_and_particle_flux(
            pred_phys, Phi_p, Apar_p, Bpar_p, kperp2, flux_fac, ky, species_t, Nl, per_ky=True
        )
        HQ_t, HP_t, HQk_t = _torch_heat_and_particle_flux(
            tgt_phys, Phi_t, Apar_t, Bpar_t, kperp2, flux_fac, ky, species_t, Nl, per_ky=True
        )
        # per-k_y sign diagnostic (2026-11-06): share of the true |Q(k_y)| carried by k_y bins of the wrong sign, per sample and species,
        # averaged; logged by _bottleneck_step as <stage>_flux_ky_wrong (0 = every bin right-signed, ~1 = the mirrored field)
        with torch.no_grad():
            wrong = ((HQk_p * HQk_t) < 0).to(HQk_t.dtype) * HQk_t.abs()
            self._flux_ky_wrong_sp = (wrong.sum(-1) / HQk_t.abs().sum(-1).clamp_min(1e-30)).mean(0).float()  # (Nsp,)
            self._flux_ky_wrong = self._flux_ky_wrong_sp.mean()

        # log-magnitude MSE, matching loss_transport's convention. The particle flux is
        # ambipolar and small (run ONE: Gamma ~ -0.4 vs Q_i ~ 9), so its log error can
        # dominate the heat-flux one (bn256 fluxfix1: ~3.8 vs ~0.17 per species);
        # loss_flux_particle_weight scales it (1: the original equal weighting, 0: Q only).
        eps_q = float(self.hparams.charbonnier_eps)
        w_part = float(getattr(self.hparams, "loss_flux_particle_weight", 1.0))
        loss_flux = pred.new_zeros(())
        for sp in range(n_sp):
            loss_flux = loss_flux + self.species_weight[sp] * (
                F.mse_loss(
                    torch.log(HQ_p[:, sp].abs() + eps_q), torch.log(HQ_t[:, sp].abs() + eps_q)
                )
                + w_part * F.mse_loss(
                    torch.log(HP_p[:, sp].abs() + eps_q), torch.log(HP_t[:, sp].abs() + eps_q)
                )
            )
        loss_flux = (loss_flux / ((1.0 + w_part) * n_sp)).to(pred.dtype)
        # sign-aware term (loss_flux_sign_weight, relative to loss_flux_weight like w_phi below): the log-magnitude loss above cannot
        # tell -Q from Q, and a real-space backbone found the mirrored ion-phase solution (aesw-XS, 2026-10-22); zero when signs agree
        w_sign = float(getattr(self.hparams, "loss_flux_sign_weight", 0.0) or 0.0)
        if w_sign > 0:
            sign_pen = (F.relu(-HQ_p * HQ_t) / (HQ_t.abs() + eps_q)).mean()
            loss_flux = loss_flux + (w_sign / float(self.hparams.loss_flux_weight)) * sign_pen.to(pred.dtype)
        # signed relative L1 on the heat flux (loss_flux_signed_weight, 2026-10-23): |Q_p - Q_t| / |Q_t| per species. The relu term above is
        # zero at Q_p = 0 as well as at the right sign, so with the log|Q| loss the models settled at a half-magnitude flux of the WRONG sign
        # (aesw-XS2, aeswdf-XS, aesdf-XS2: Q_i -0.5); this term is minimized only at Q_p = Q_t (a flipped flux costs 2, a zero flux 1).
        w_signed = float(getattr(self.hparams, "loss_flux_signed_weight", 0.0) or 0.0)
        if w_signed > 0:
            signed_pen = ((HQ_p - HQ_t).abs() / (HQ_t.abs() + eps_q)).mean()
            loss_flux = loss_flux + (w_signed / float(self.hparams.loss_flux_weight)) * signed_pen.to(pred.dtype)

        # signed relative L1 of the heat-flux k_y spectrum (loss_flux_signed_ky_weight): sum_ky |Q_p(k_y) - Q_t(k_y)| /
        # sum_ky |Q_t(k_y)| per species. The total-Q terms above hold only the k_y-summed flux, so a field with some k_y bins mirrored can
        # pass them; this one is minimized only when every bin matches (a fully mirrored field costs 2, a zero field 1)
        w_signed_ky = float(getattr(self.hparams, "loss_flux_signed_ky_weight", 0.0) or 0.0)
        if w_signed_ky > 0:
            ky_pen = ((HQk_p - HQk_t).abs().sum(-1) / (HQk_t.abs().sum(-1) + eps_q)).mean()
            loss_flux = loss_flux + (w_signed_ky / float(self.hparams.loss_flux_weight)) * ky_pen.to(pred.dtype)

        # phi is ill-conditioned in G (the field solve divides by a factor that vanishes as
        # kperp -> 0), so a frame-space loss leaves |phi|^2 orders of magnitude off; penalize the
        # field directly. Folded into the returned term so every caller (weighted by
        # loss_flux_weight) gets loss_flux_weight * flux + loss_phi_weight * phi.
        w_phi = float(getattr(self.hparams, "loss_phi_weight", 0.0))
        if w_phi > 0:
            dims = tuple(range(1, Phi_t.dim()))
            err = (Phi_p - Phi_t).abs().square().sum(dims)
            ref = Phi_t.abs().square().sum(dims).clamp(min=1e-30)
            loss_phi = (err / ref).mean().to(pred.dtype)
            loss_flux = loss_flux + (w_phi / float(self.hparams.loss_flux_weight)) * loss_phi

        # |phi|^2 k_y spectrum (summed over z and k_x, the k = 0 mode zeroed by the solve) as a
        # log-MSE over k_y: physics_scores' spectrum metric (dex ~ sqrt(loss) / ln 10), scale-free,
        # so it stays informative where the relative phi error (bn256 fluxfix1: ~7e3, the field
        # solve amplifies low-k errors of G) is not. Folded in like the phi term.
        w_spec = float(getattr(self.hparams, "loss_spec_weight", 0.0))
        if w_spec > 0:
            S_p = Phi_p.abs().square().sum(dim=(1, 2))  # (B, Nky)
            S_t = Phi_t.abs().square().sum(dim=(1, 2))
            loss_spec = F.mse_loss(torch.log(S_p + 1e-30), torch.log(S_t + 1e-30)).to(pred.dtype)
            loss_flux = loss_flux + (w_spec / float(self.hparams.loss_flux_weight)) * loss_spec

        if not torch.isfinite(loss_flux):
            raise RuntimeError(
                f"Non-finite flux loss detected at epoch={self.current_epoch}."
            )
        return loss_flux

    def _encode_for_rollout(self, x_in, sigma=None, geo=None):
        """encode() for a latent rollout, plus the past latents node/hnode start
        from. hnode_init_frames = k <= 2: z from the whole window and z_prev from
        it shifted one frame (_encode_prev). k > 2: x_in must hold Tin + k - 1
        frames (set data.Tin so); z encodes the last T - k + 1 frames and z_prev
        is the list of the k - 1 windows of that length ending 1, 2, ... frames
        earlier, all in one batched encode() call."""
        k = self.hparams.hnode_init_frames
        if k <= 2 or not self.model.needs_prev_latent:
            z, grid_shape, original_shape = self.model.encode(x_in, sigma=sigma, geo=geo)
            return z, grid_shape, original_shape, self._encode_prev(x_in, geo)
        B, T = x_in.shape[:2]
        Te = T - (k - 1)
        if Te < 1:
            raise ValueError(f"hnode_init_frames={k} needs more than {k - 1} input frames, got {T}")
        xs = torch.cat([x_in[:, T - Te - j : T - j] for j in range(k)], dim=0)
        geo_k = None if geo is None else geo.repeat(k, *([1] * (geo.dim() - 1)))
        sig_k = None if sigma is None else sigma.repeat(k, *([1] * (sigma.dim() - 1)))
        zs, grid_shape, original_shape = self.model.encode(xs, sigma=sig_k, geo=geo_k)
        zs = zs.split(B, dim=0)
        return zs[0], grid_shape, original_shape, list(zs[1:])

    def _encode_prev(self, x_in, geo):
        """Latent of the window ending one frame before x_in's last frame
        (oldest frame repeated to keep Tin frames), for propagators that start
        from two frames (node/hnode). None for the others."""
        if not self.model.needs_prev_latent:
            return None
        prev = torch.cat([x_in[:, :1], x_in[:, :-1]], dim=1)
        z_prev, _, _ = self.model.encode(prev, geo=geo)
        return z_prev

    def on_train_batch_end(self, outputs, batch, batch_idx):
        # flip stop (XL d512 5859688, 2026-11-07: the electron flux mirrored at epoch 8.3 and stayed so for 16 epochs; the median of the last
        # 100 train_flux_ky_wrong stayed <= 0.18 before it, 0.49 after, and at most 0.034 in the XS joint and decoder runs)
        thr = float(self.hparams.get("flux_flip_stop", 0.0) or 0.0)
        if thr <= 0 or getattr(self, "_flux_ky_wrong", None) is None:
            return
        if not hasattr(self, "_flip_hist"):
            self._flip_hist = collections.deque(maxlen=100)
            self._flip_n = 0
        self._flip_hist.append(float(self._flux_ky_wrong))
        self._flip_n += 1
        if len(self._flip_hist) < 100 or self._flip_n % 10:
            return
        med = float(np.median(self._flip_hist))
        stop = self.trainer.strategy.broadcast(med > thr, src=0)  # rank 0 decides, so all ranks stop at the same step
        if stop:
            if self.trainer.is_global_zero:
                log.warning(f"flux_flip_stop: median train_flux_ky_wrong {med:.3f} > {thr} at step {self.global_step}, epoch {self.current_epoch}; stopping")
            self.trainer.should_stop = True

    def on_train_epoch_end(self):
        if self.hparams.get("save_every_epoch", False) and not self.trainer.should_stop:
            ck = self.trainer.checkpoint_callback
            if ck is not None and ck.dirpath:
                self.trainer.save_checkpoint(os.path.join(ck.dirpath, f"epoch-{self.current_epoch:02d}.ckpt"))

    def on_fit_start(self):
        if self.hparams.propagator_type in ("node", "hnode"):
            log.info(f"HNODE source: {HNODE_SRC} @ {_hnode_src_version()}")

    def on_train_start(self):
        if not self.logger:
            return
        opt = self.optimizers()
        lr = opt.param_groups[0]["lr"]
        dm = self.trainer.datamodule.hparams
        hp = {
            "embed_dim": self.hparams.embed_dim,
            "spatial_depth": self.hparams.spatial_depth,
            "temporal_depth": self.hparams.temporal_depth,
            "num_heads": self.hparams.num_heads,
            "mlp_ratio": self.hparams.mlp_ratio,
            "dropout": self.hparams.dropout,
            "patch_size": str(self.hparams.patch_size),
            "lr": lr,
            "weight_decay": opt.param_groups[0].get("weight_decay", 0.0),
            "warmup_epochs": self.hparams.warmup_epochs,
            "loss_type": self.hparams.loss_type,
            "charbonnier_eps": self.hparams.charbonnier_eps,
            "loss_amp_weight": self.hparams.loss_amp_weight,
            "loss_phase_weight": self.hparams.loss_phase_weight,
            "loss_moment_weight": self.hparams.loss_moment_weight,
            "loss_amp_weighted": self.hparams.loss_amp_weighted,
            "loss_gain_weight": self.hparams.loss_gain_weight,
            "loss_transport_weight": self.hparams.loss_transport_weight,
            "loss_flux_weight": self.hparams.loss_flux_weight,
            "use_gain_head": self.hparams.use_gain_head,
            "loss_ml_decay": self.hparams.loss_ml_decay,
            "predict_residual": self.hparams.predict_residual,
            "batch_size": dm.batch_size,
            "Tin": dm.Tin,
            "norm_global": dm.norm_global,
            "norm_per_species": dm.norm_per_species,
            "norm_min_scale": dm.norm_min_scale,
            "norm_ref_quantile": dm.norm_ref_quantile,
            "norm_ref_weight": dm.norm_ref_weight,
            "loss_species_weights": str(
                self.hparams.loss_species_weights or [1.0] * self.hparams.n_species
            ),
            "loss_amp_weight_per_species": self.hparams.loss_amp_weight_per_species,
            "accum_grad_batches": self.trainer.accumulate_grad_batches,
            "gradient_clip_val": self.trainer.gradient_clip_val,
            "world_size": self.trainer.world_size,
        }
        self.logger.log_hyperparams(hp, {"hp_metric": float("inf")})

    def configure_gradient_clipping(
        self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None
    ):
        if gradient_clip_val is None:
            return
        if gradient_clip_algorithm == "norm" and isinstance(self.trainer.strategy, FSDPStrategy):
            # FSDPPrecision does not support Lightning's norm clipping path; call FSDP's
            # own clip_grad_norm_ which correctly aggregates norms across shards.
            self.trainer.model.clip_grad_norm_(gradient_clip_val)
        else:
            self.clip_gradients(
                optimizer,
                gradient_clip_val=gradient_clip_val,
                gradient_clip_algorithm=gradient_clip_algorithm,
            )

    def training_step(self, batch, batch_idx):
        x_in, y_tgt, meta = batch

        x_in = x_in.to(self.device, non_blocking=False)
        y_tgt = y_tgt.to(self.device, non_blocking=False)

        loss = self._shared_step((x_in, y_tgt, meta), "train")
        opt = self.optimizers()
        self.log("lr", opt.param_groups[0]["lr"], on_step=True, on_epoch=False)
        return loss

    def on_validation_epoch_start(self):
        if self.val_save_outputs:
            self._val_preds = []
            self._val_trues = []
            self._val_meta = []

    def validation_step(self, batch, batch_idx):
        x_in, y_tgt, _meta = batch
        if self.model.bottleneck is not None:
            return self._bottleneck_step(batch, "val")
        pred, log_gain = self._forward_with_residual(
            x_in, geo=self._geo_from_meta(_meta, x_in)
        )
        y_loss = self._align_target_for_loss(pred, y_tgt)
        bs = x_in.size(0)
        loss_main, loss_amp, loss_phase, loss_moment, loss_gain, loss_transport = (
            self._compute_losses(pred, y_loss, bs, log_gain)
        )
        loss_flux = torch.tensor(0.0, device=pred.device)
        if self.hparams.loss_flux_weight > 0:
            loss_flux = self._compute_flux_loss(pred, y_loss, _meta, bs)
        total = (
            loss_main
            + self.hparams.loss_amp_weight * loss_amp
            + self.hparams.loss_phase_weight * loss_phase
            + self.hparams.loss_moment_weight * loss_moment
            + self.hparams.loss_gain_weight * loss_gain
            + self.hparams.loss_transport_weight * loss_transport
            + self.hparams.loss_flux_weight * loss_flux
        )

        pred_c = torch.view_as_complex(self._to_complex_view_input(pred))
        tgt_c = torch.view_as_complex(self._to_complex_view_input(y_loss))
        mae_norm = torch.mean(torch.abs(pred_c - tgt_c))

        ms = _meta.get("mode_scale")
        if ms is not None:
            ms_t = ms.to(pred.dtype).to(pred.device)
            if ms_t.ndim == 2:  # (B, Nsp) — per-species
                ms_t = ms_t.view(ms_t.shape[0], ms_t.shape[1], *([1] * (pred.ndim - 2)))
            else:  # (B,) scalar or (B, Nm,...) per-mode
                ms_t = ms_t.unsqueeze(1)
                while ms_t.ndim < pred.ndim:
                    ms_t = ms_t.unsqueeze(-1)
            pred_phys_c = torch.view_as_complex(
                self._to_complex_view_input(pred * ms_t)
            )
            tgt_phys_c = torch.view_as_complex(
                self._to_complex_view_input(y_loss * ms_t)
            )
            hp_metric_val = torch.mean(torch.abs(pred_phys_c - tgt_phys_c))
        else:
            hp_metric_val = mae_norm

        log_kw = dict(on_epoch=True, batch_size=bs, sync_dist=True)
        self.log("val_loss", total, prog_bar=True, **log_kw)
        self.log("val_loss_main", loss_main, **log_kw)
        self.log("val_loss_amp", loss_amp, **log_kw)
        self.log("val_loss_phase", loss_phase, **log_kw)
        self.log("val_loss_moment", loss_moment, **log_kw)
        self.log("val_loss_gain", loss_gain, **log_kw)
        self.log("val_loss_transport", loss_transport, **log_kw)
        self.log("val_loss_flux", loss_flux, **log_kw)
        self.log("val_mae_norm", mae_norm, **log_kw)
        self.log("hp_metric", hp_metric_val, **log_kw)

        if self.val_save_outputs:
            n = self.val_save_n_batches
            if n < 0 or batch_idx < n:
                pred_save = self._match_rollout_dim(
                    pred.detach().cpu(), y_tgt.detach().cpu()
                )
                self._val_preds.append(pred_save)
                self._val_trues.append(y_tgt.detach().cpu())
                self._val_meta.append({k: v for k, v in _meta.items()})

    def on_validation_epoch_end(self):
        if not self.val_save_outputs:
            return
        pred_all = torch.cat(self._val_preds, dim=0).numpy()
        true_all = torch.cat(self._val_trues, dim=0).numpy()
        meta_out = self._merge_meta_batches(self._val_meta)
        pred_phys, true_phys = self._phys_scale_pred_true(pred_all, true_all, meta_out)
        save_dir = self.val_output_dir
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(
            save_dir,
            f"val_epoch_{self.current_epoch:04d}_rank_{self.global_rank:04d}.npz",
        )
        np.savez(
            path,
            pred=pred_all,
            true=true_all,
            pred_phys=pred_phys,
            true_phys=true_phys,
            **meta_out,
        )
        log.info(f"Saved validation outputs to {path}")

    def on_test_epoch_start(self):
        if self.test_save_outputs:
            self._test_preds = []
            self._test_trues = []
            self._test_meta = []

    def test_step(self, batch, batch_idx):
        x_in, y_tgt, _meta = batch
        pred, log_gain = self(x_in, geo=self._geo_from_meta(_meta, x_in))
        y_loss = self._align_target_for_loss(pred, y_tgt)
        bs = x_in.size(0)
        loss, loss_amp, loss_phase, loss_moment, _, loss_transport = (
            self._compute_losses(pred, y_loss, bs, log_gain)
        )
        loss_flux = torch.tensor(0.0, device=pred.device)
        if self.hparams.loss_flux_weight > 0:
            loss_flux = self._compute_flux_loss(pred, y_loss, _meta, bs)
        log_kw = dict(on_epoch=True, batch_size=bs, sync_dist=True)
        self.log("test_loss", loss, prog_bar=True, **log_kw)
        self.log("test_loss_amp", loss_amp, **log_kw)
        self.log("test_loss_phase", loss_phase, **log_kw)
        self.log("test_loss_moment", loss_moment, **log_kw)
        self.log("test_loss_transport", loss_transport, **log_kw)
        self.log("test_loss_flux", loss_flux, **log_kw)

        if self.test_save_outputs:
            n = self.test_save_n_batches
            if n < 0 or batch_idx < n:
                pred_save = self._match_rollout_dim(
                    pred.detach().cpu(), y_tgt.detach().cpu()
                )
                self._test_preds.append(pred_save)
                self._test_trues.append(y_tgt.detach().cpu())
                self._test_meta.append({k: v for k, v in _meta.items()})

    def on_test_epoch_end(self):
        if (
            not self.test_save_outputs
            or not hasattr(self, "_test_preds")
            or not self._test_preds
        ):
            return
        pred_all = torch.cat(self._test_preds, dim=0).numpy()
        true_all = torch.cat(self._test_trues, dim=0).numpy()
        meta_out = self._merge_meta_batches(self._test_meta)
        pred_phys, true_phys = self._phys_scale_pred_true(pred_all, true_all, meta_out)
        save_dir = self.test_output_dir
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(
            save_dir,
            f"test_epoch_{self.current_epoch:04d}_rank_{self.global_rank:04d}.npz",
        )
        np.savez(
            path,
            pred=pred_all,
            true=true_all,
            pred_phys=pred_phys,
            true_phys=true_phys,
            **meta_out,
        )
        log.info(f"Saved test outputs to {path}")

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        x_in, y_tgt, meta = batch
        geo = self._geo_from_meta(meta, x_in)

        use_latent_rollout = self.hparams.propagator_type != "none"
        if use_latent_rollout:
            z, grid_shape, original_shape, z_prev = self._encode_for_rollout(x_in, geo=geo)
            prop_state = None
            last_frame = x_in[:, -1]
        else:
            window = x_in

        rollout_steps = y_tgt.size(1)  ## second dimension
        save_this_batch = self.predict_save_outputs and (
            self.predict_save_n_batches < 0 or batch_idx < self.predict_save_n_batches
        )
        for k in range(rollout_steps):
            if use_latent_rollout:
                if k > 0:
                    z, prop_state = self.model.propagate(z, prop_state, z_prev=z_prev, geo=geo)
                dec_out, _log_gain = self.model.decode(z, grid_shape, original_shape)
                pred = last_frame + dec_out if self.hparams.predict_residual else dec_out
            else:
                pred, _log_gain = self._forward_with_residual(window, geo=geo)
            pred = pred.detach()
            if save_this_batch:
                resid = getattr(self.model.propagator, "last_window_resid", None) if k > 0 else None
                self._save_predict_step(pred, y_tgt[:, k], meta, batch_idx, k, newton_resid=resid)
            if use_latent_rollout:
                last_frame = pred
            else:
                window = torch.cat([window[:, 1:], pred.unsqueeze(1)], dim=1)

        # Don't return anything — Lightning's PredictionLoop would otherwise
        # accumulate every batch in memory for the whole predict run, on top of
        # the per-step save above. Nothing downstream consumes trainer.predict()'s
        # return value. Saving (and discarding) each step as it's produced, rather
        # than stacking all rollout_steps predictions before saving once per batch,
        # keeps at most one step's tensors resident in memory at a time.
        return None

    def _save_predict_step(self, pred, true_frame, meta, batch_idx, rollout_step, newton_resid=None):
        pred_all = pred.cpu().numpy()
        true_all = true_frame.detach().cpu().numpy()
        meta_out = self._merge_meta_batches([meta])
        meta_out["meta_rollout_step"] = np.full(
            pred_all.shape[0], rollout_step, dtype=np.int64
        )
        pred_phys, true_phys = self._phys_scale_pred_true(
            pred_all, true_all, meta_out, species_dim=1
        )
        save_dir = self.predict_output_dir
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(
            save_dir,
            f"predict_epoch_{self.current_epoch:04d}_rank_{self.global_rank:04d}"
            f"_batch_{batch_idx:05d}_step_{rollout_step:02d}.npz",
        )
        extra = {} if newton_resid is None else {"newton_resid": np.float64(newton_resid)}
        np.savez(
            path,
            pred=pred_all,
            true=true_all,
            pred_phys=pred_phys,
            true_phys=true_phys,
            **extra,
            **meta_out,
        )
        log.info(f"Saved predict outputs to {path}")

    def configure_optimizers(self):
        # filter(): a no-op when nothing is frozen (every param has requires_grad=True),
        # but required when freeze_encoder_decoder=True so the optimizer doesn't carry
        # dead state (momentum/weight-decay buffers) for params that never receive a
        # gradient.
        trainable = filter(lambda p: p.requires_grad, self.parameters())
        optimizer = self._optimizer_callable(trainable)

        warmup_epochs = int(self.hparams.warmup_epochs)

        def warmup_lambda(epoch: int) -> float:
            if epoch < warmup_epochs:
                return float(epoch + 1) / float(warmup_epochs)
            return 1.0

        if self._lr_scheduler_callable is None:
            if warmup_epochs <= 0:
                return optimizer
            scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer, lr_lambda=warmup_lambda
            )
            return {
                "optimizer": optimizer,
                "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
            }

        main_scheduler = self._lr_scheduler_callable(optimizer)
        is_rlop = isinstance(main_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau)

        scheduler = (
            WarmupScheduler(optimizer, warmup_epochs, main_scheduler)
            if warmup_epochs > 0
            else main_scheduler
        )
        sched_cfg = {"scheduler": scheduler, "interval": "epoch", "frequency": 1}
        if is_rlop:
            sched_cfg["monitor"] = "val_loss"
        return {"optimizer": optimizer, "lr_scheduler": sched_cfg}

    def lr_scheduler_step(self, scheduler, metric):
        # Lightning's default only forwards metric for bare ReduceLROnPlateau.
        # WarmupScheduler wraps RLOP, so we must forward metric ourselves.
        scheduler.step(metric)


# ============================================================
# GPTL Timer Callback
# ============================================================


class GPTLTimerCallback(L.Callback):
    """Bracket training phases with gptl4py named timers.

    Timers recorded per rank:
      dataloading   — DataLoader queue drain between batch_end and next batch_start
      forward       — training_step (FSDP all-gather + model_compute + loss)
      model_compute — StellarFormer.forward only (inside FSDP boundary)
      backward      — loss.backward()
      epoch         — full training epoch wall time

    Output: one file per rank in output_dir (gptl_rank{rank:04d}.txt).
    """

    def __init__(self, enabled: bool = True, output_dir: str = "gptl_output"):
        super().__init__()
        self.enabled = enabled
        self.output_dir = output_dir
        self._data_timer_active = False
        if self.enabled:
            self.tracer = GPTLTracer(enabled=True)
        # AES_STEP_TIMES=1 (round-2 XL step profile, 2026-11-05; gptl4py is not installed in the gx env): per-step phase times on every
        # rank with time.perf_counter and a device sync at each mark; at train end one log line of min / median / max over ranks
        self.step_times = os.environ.get("AES_STEP_TIMES") == "1"
        self._st = {"fetch": [], "barrier": [], "forward": [], "backward": [], "tail": []}
        # parts of the fetch phase (2026-11-17): before the loader is asked, waiting for the batch, collate, after (copy to the device)
        self._sub = {"f_pre": [], "f_wait": [], "f_coll": [], "f_post": []}
        # AES_COMM_TIMES=1 (paper Sec. 4.8): seconds per step inside FSDP's collectives (COMM_T, filled by the wrappers of
        # cli_main): parameter all-gather in forward / in backward (the checkpointed blocks' recompute), gradient reduce-scatter
        # inside the node, gradient all-reduce across the nodes
        if os.environ.get("AES_COMM_TIMES") == "1":
            self._sub.update({"c_ag_fwd": [], "c_ag_bwd": [], "c_rs": [], "c_ar": []})
        self._mark = None

    def on_train_start(self, trainer, pl_module):
        if not self.enabled:
            return
        self._data_timer_active = False
        ## Make the tracer accessible from the model
        pl_module.model._tracer = self.tracer

    def on_train_epoch_start(self, trainer, pl_module):
        if not self.enabled:
            return
        self.tracer.start("epoch")

    def _lap(self, phase):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        now = time.perf_counter()
        if phase is not None and self._mark is not None:
            self._st[phase].append(now - self._mark)
        self._mark = now

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        if not self.enabled:
            return
        if getattr(self, "_prof", None) is not None:
            self._prof.disable()
        if self.step_times:
            prev = self._mark
            self._lap("fetch")  # since the previous batch end: this rank's own data wait (DDStore get + host-to-device)
            from stellargx.distdataset import NEXT_STAMPS as ns
            if prev is not None and len(ns) == 3 and ns[0] >= prev:
                parts = (ns[0] - prev, ns[1] - ns[0], ns[2] - ns[1], self._mark - ns[2])
            else:  # no loader call inside this phase (the batch was taken earlier)
                parts = (float("nan"),) * 4
            for k, v in zip(self._sub, parts):
                self._sub[k].append(v)
        if dist.is_available() and dist.is_initialized():  # single-process runs (CPU smoke) have no process group
            dist.barrier()
        if self.step_times:
            self._lap("barrier")  # waiting for the slowest rank's fetch
            COMM_T.clear()
            COMM_T["phase"] = "fwd"
        pl_module.model._train_batch_active = True
        self.tracer.start("batch")
        self.tracer.start("dataloading")

    def on_before_backward(self, trainer, pl_module, loss):
        if not self.enabled:
            return
        if self.step_times:
            self._lap("forward")
            COMM_T["phase"] = "bwd"
        self.tracer.start("backward")

    def on_after_backward(self, trainer, pl_module):
        if not self.enabled:
            return
        if self.step_times:
            self._lap("backward")  # DDP waits for its gradient all-reduce at the end of backward
            if "c_ar" in self._sub:
                for k in ("c_ag_fwd", "c_ag_bwd", "c_rs", "c_ar"):
                    self._sub[k].append(COMM_T.get(k, 0.0))
            COMM_T["phase"] = "off"
        self.tracer.stop("backward")

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if not self.enabled:
            return
        if self.step_times:
            self._lap("tail")  # optimizer step and logging
            # AES_RANK0_PROF=1 (2026-12-09, diagnosis): rank 0 profiles everything between here and the next on_train_batch_start
            # (its fetch phase: the other callbacks' batch end, logging, the loader call); top functions logged at train end
            if trainer.global_rank == 0 and os.environ.get("AES_RANK0_PROF") == "1":
                if getattr(self, "_prof", None) is None:
                    import cProfile
                    self._prof = cProfile.Profile()
                self._prof.enable()
        self.tracer.stop("batch")
        pl_module.model._train_batch_active = False

    def on_train_epoch_end(self, trainer, pl_module):
        if os.getenv("SLURM_LOCALID", "0") == "0":  # one line per node and epoch: real (anon) use vs page cache (distdataset.node_mem_line)
            from stellargx.distdataset import node_mem_line
            log.info("[%d] epoch %d end, %s" % (trainer.global_rank, trainer.current_epoch, node_mem_line()))
        if not self.enabled:
            return
        self.tracer.stop("epoch")
        # ## Skip epoch 0
        # if trainer.current_epoch == 0:
        #     self.tracer.reset()
        #     self.tracer.enable()

    def on_validation_epoch_start(self, trainer, pl_module):
        if not self.enabled:
            return
        self.tracer.disable()

    def on_validation_epoch_end(self, trainer, pl_module):
        if not self.enabled:
            return
        epoch = trainer.current_epoch
        rank = trainer.global_rank
        if epoch < 4:
            self.tracer.save(self.output_dir, rank=rank)
        self.tracer.enable()

    def on_train_end(self, trainer, pl_module):
        if not self.enabled:
            return
        if getattr(self, "_prof", None) is not None:
            import io
            import pstats
            self._prof.disable()
            buf = io.StringIO()
            pstats.Stats(self._prof, stream=buf).sort_stats("cumulative").print_stats(45)
            log.info("rank 0 fetch-phase profile (all steps):\n" + buf.getvalue())
        if self.step_times and dist.is_available() and dist.is_initialized():
            # per rank: median of each phase over the steps after the first 10 (MIOpen tuning, warm-up)
            names = list(self._st)
            med = torch.tensor([float(np.median(self._st[k][10:])) if len(self._st[k]) > 10 else float("nan") for k in names],
                               device=pl_module.device)
            allm = [torch.zeros_like(med) for _ in range(dist.get_world_size())]
            dist.all_gather(allm, med)
            # AES_STEP_SPLIT=N: the same medians for steps 10..N and N+10.. separately (with AES_REUSE_AFTER=N the second part runs
            # without fetches)
            nsp = int(os.environ.get("AES_STEP_SPLIT", "0") or 0)
            if nsp > 10:
                for part, sl in (("first", slice(10, nsp)), ("second", slice(nsp + 10, None))):
                    m2 = torch.tensor([float(np.median(self._st[k][sl])) if len(self._st[k][sl]) > 0 else float("nan") for k in names],
                                      device=pl_module.device)
                    all2 = [torch.zeros_like(m2) for _ in range(dist.get_world_size())]
                    dist.all_gather(all2, m2)
                    if trainer.global_rank == 0:
                        a2 = torch.stack(all2).cpu().numpy()
                        for i, k in enumerate(names):
                            log.info("step times %s part (split %d) %-8s over %d ranks (s): min %.3f median %.3f max %.3f"
                                     % (part, nsp, k, a2.shape[0], np.nanmin(a2[:, i]), np.nanmedian(a2[:, i]), np.nanmax(a2[:, i])))
            sub = torch.tensor([float(np.nanmedian(self._sub[k][10:])) if np.isfinite(self._sub[k][10:]).any() else float("nan") for k in self._sub],
                               device=pl_module.device)
            alls = [torch.zeros_like(sub) for _ in range(dist.get_world_size())]
            dist.all_gather(alls, sub)
            if trainer.global_rank == 0:
                s2 = torch.stack(alls).cpu().numpy()
                for i, k in enumerate(self._sub):
                    if np.isfinite(s2[:, i]).any():
                        log.info("step times %-8s over %d ranks (s): min %.3f median %.3f max %.3f (rank %d)"
                                 % (k, s2.shape[0], np.nanmin(s2[:, i]), np.nanmedian(s2[:, i]), np.nanmax(s2[:, i]), int(np.nanargmax(s2[:, i]))))
                np.save(os.path.join(trainer.log_dir, "step_times_by_rank.npy"), np.concatenate([torch.stack(allm).cpu().numpy(), s2], axis=1))
            if trainer.global_rank == 0:
                a = torch.stack(allm).cpu().numpy()
                for i, k in enumerate(names):
                    log.info("step times %-8s over %d ranks (s): min %.3f median %.3f max %.3f (rank %d)"
                             % (k, a.shape[0], np.nanmin(a[:, i]), np.nanmedian(a[:, i]), np.nanmax(a[:, i]), int(np.nanargmax(a[:, i]))))
                store = getattr(getattr(trainer.train_dataloader, "dataset", None), "ddstore", None)
                if store is not None and os.environ.get("DDSTORE_PROFILE") == "1":  # rank 0's reads: lock wait, registration, fi_read
                    log.info("ddstore profile (rank 0, train + val): %s" % store.get_profile("frames"))
        rank = trainer.global_rank
        self.tracer.save(self.output_dir, rank=rank)
        self.tracer.finalize()


# ============================================================
# Output Saving Callback
# ============================================================


class OutputSavingCallback(L.Callback):
    """Callback to manage output saving for validation, test, and prediction phases."""

    def __init__(
        self,
        val_save_outputs: bool = False,
        val_output_dir: str = "val_outputs",
        val_save_n_batches: int = -1,
        test_save_outputs: bool = False,
        test_output_dir: str = "test_outputs",
        test_save_n_batches: int = -1,
        predict_save_outputs: bool = False,
        predict_output_dir: str = "predict_outputs",
        predict_save_n_batches: int = -1,
    ):
        super().__init__()
        self.val_save_outputs = val_save_outputs
        self.val_output_dir = val_output_dir
        self.val_save_n_batches = val_save_n_batches
        self.test_save_outputs = test_save_outputs
        self.test_output_dir = test_output_dir
        self.test_save_n_batches = test_save_n_batches
        self.predict_save_outputs = predict_save_outputs
        self.predict_output_dir = predict_output_dir
        self.predict_save_n_batches = predict_save_n_batches

    def setup(self, trainer, pl_module, stage):
        pl_module.val_save_outputs = self.val_save_outputs
        pl_module.val_output_dir = self.val_output_dir
        pl_module.val_save_n_batches = self.val_save_n_batches
        pl_module.test_save_outputs = self.test_save_outputs
        pl_module.test_output_dir = self.test_output_dir
        pl_module.test_save_n_batches = self.test_save_n_batches
        pl_module.predict_save_outputs = self.predict_save_outputs
        pl_module.predict_output_dir = self.predict_output_dir
        pl_module.predict_save_n_batches = self.predict_save_n_batches


# ============================================================
# Learning Rate Modifier Callback
# ============================================================


class LearnRateModifier(L.Callback):
    """Callback to override learning rate at the start of training.

    Useful for resuming training from a checkpoint with a different learning rate.
    """

    def __init__(self, new_lr: float):
        super().__init__()
        self.new_lr = new_lr

    def on_train_start(self, trainer, pl_module):
        for opt in trainer.optimizers:
            for param_group in opt.param_groups:
                param_group["lr"] = self.new_lr
        log.info(f"LearnRateModifier: Set learning rate to {self.new_lr}")


# ============================================================
# CLI
# ============================================================


# COMM_T lives in distdataset: this file runs as __main__ and is imported again as gx_vit (the callbacks), one dict must serve both
from stellargx.distdataset import COMM_T


def _time_collectives():
    """Wrap the three collectives FSDP calls through torch.distributed with a device sync before and after, adding the time between
    to COMM_T. The sync before a call makes the pending computation finish first, so the time is the collective's alone; it also
    removes any overlap of computation and communication, so the step can be slower than without the timers."""
    def wrap(name, key):
        fn = getattr(dist, name)

        def timed(*a, **k):
            ph = COMM_T.get("phase", "off")
            if ph == "off" or (key == "c_ar" and ph != "bwd"):  # only the gradient all-reduce, not a metric's
                return fn(*a, **k)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = fn(*a, **k)
            torch.cuda.synchronize()
            kk = key + "_" + ph if key == "c_ag" else key
            COMM_T[kk] = COMM_T.get(kk, 0.0) + time.perf_counter() - t0
            return out
        setattr(dist, name, timed)
    wrap("all_gather_into_tensor", "c_ag")
    wrap("reduce_scatter_tensor", "c_rs")
    wrap("all_reduce", "c_ar")


def cli_main():
    if os.environ.get("AES_COMM_TIMES") == "1":
        _time_collectives()
    # AES_NO_PBAR=1 (2026-12-09, diagnosis only): the progress bar does nothing at the end of a training step (the config lists the
    # TQDMProgressBar callback, so enable_progress_bar=false is refused)
    if os.environ.get("AES_NO_PBAR") == "1":
        from lightning.pytorch.callbacks import TQDMProgressBar
        TQDMProgressBar.on_train_batch_end = lambda *a, **k: None
    # AES_STEP_TIMES with torch's own loader (the Lustre arms; 2026-12-09): the stamps the DDStore loader sets itself (f_pre = before
    # the loader is asked, f_wait = inside its __next__; f_coll is 0, the workers collate)
    if os.environ.get("AES_STEP_TIMES") == "1":
        from torch.utils.data.dataloader import _BaseDataLoaderIter
        import stellargx.distdataset as _dd
        _next = _BaseDataLoaderIter.__next__

        def _stamped(self):
            t0 = time.perf_counter()
            out = _next(self)
            t1 = time.perf_counter()
            _dd.NEXT_STAMPS[:] = [t0, t1, t1]
            return out
        _BaseDataLoaderIter.__next__ = _stamped
    # AES_NO_SIGTERM_BCAST=1 (2026-11-17): Lightning 2.6 broadcasts a one-element SIGTERM flag from rank 0 before every training step
    # (TrainingEpochLoop._broadcast_sigterm_tensor); the step profile at 160-560 nodes shows a wait before the loader call that grows
    # 0.16 ms per rank index. The switch drops the broadcast (SLURM signals every rank of a step itself).
    if os.environ.get("AES_NO_SIGTERM_BCAST") == "1":
        from lightning.pytorch.loops.training_epoch_loop import _TrainingEpochLoop
        _TrainingEpochLoop._broadcast_sigterm_tensor = lambda self: None
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s:%(name)s: %(message)s"
    )
    # Hang debugging: GX_STACKDUMP_SEC=N prints every thread's stack every N s.
    if os.environ.get("GX_STACKDUMP_SEC"):
        import faulthandler

        faulthandler.dump_traceback_later(
            int(os.environ["GX_STACKDUMP_SEC"]), repeat=True, file=sys.stderr
        )
    logging.getLogger("gx_vit").setLevel(logging.DEBUG)

    # PyTorch 2.6+ defaults weights_only=True in torch.load; allowlist scheduler
    # classes so any configured scheduler can be deserialized from checkpoints.
    # PyTorch 2.6+ defaults weights_only=True; force False since our checkpoints
    # are self-generated and safe.
    _orig_load = torch.load

    def _load_unsafe(*args, **kwargs):
        kwargs["weights_only"] = False
        return _orig_load(*args, **kwargs)

    torch.load = _load_unsafe

    # Lightning's FSDPStrategy.load_checkpoint uses a locally-imported _lazy_load
    # that returns _NotYetLoadedTensor objects breaking nn.Parameter reconstruction.
    # Patch the reference in the fsdp module's own namespace (not the source module).
    import lightning.pytorch.strategies.fsdp as _fsdp_mod

    _fsdp_mod._lazy_load = lambda path: torch.load(path, map_location="cpu")

    num_nodes = int(os.environ.get("SLURM_NNODES", 1))

    LightningCLI(
        model_class=LitGXViT,
        datamodule_class=GXDataModule,
        save_config_kwargs={"overwrite": True},
        parser_kwargs={
            "parser_mode": "omegaconf",
            "fit": {"default_config_files": ["config.yaml"]},
            "validate": {"default_config_files": ["config.yaml"]},
            "test": {"default_config_files": ["config.yaml"]},
            "predict": {"default_config_files": ["config.yaml"]},
        },
        trainer_defaults={"num_nodes": num_nodes},
    )

    if dist.is_available() and dist.is_initialized():
        print("rank", dist.get_rank(), "ready to exit")
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    cli_main()
