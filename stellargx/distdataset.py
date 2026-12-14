import numpy as np

import torch
from torch.utils.data import Dataset, DataLoader
import torch.distributed as dist
from datetime import datetime, timedelta

import re
import os
import json
import hashlib
import configparser
from typing import Optional

import glob
import xarray as xr
from natsort import natsorted

from io import BytesIO
from torch.utils.data.dataloader import _DatasetKind
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import multiprocessing as mp
import queue
import collections
import socket
import logging
from tqdm import tqdm
import gc
import time
NEXT_STAMPS = []  # perf_counter stamps of the last loader __next__: entry, batch ready, collate done
COMM_T = {}  # AES_COMM_TIMES (gx_vit._time_collectives): seconds inside FSDP's collectives since the step's start, by kind

logger = logging.getLogger(__name__)


## uniform split
def nsplit(a, n):
    k, m = divmod(len(a), n)
    return (a[i * k + min(i, m) : (i + 1) * k + min(i + 1, m)] for i in range(n))


class DDStoreDataLoader(DataLoader):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.parent = super()

    def __iter__(self):
        self.dataset.ddstore.epoch_begin()
        is_active = True
        for batch in super().__iter__():
            is_active = False
            self.dataset.ddstore.epoch_end()
            # logger.info("batch:", len(batch), batch[0].shape, batch[1].shape, type(batch[2]), type(batch[3]))
            yield batch
            self.dataset.ddstore.epoch_begin()
            is_active = True
        if is_active:
            self.dataset.ddstore.epoch_end()

    def collate_fn(self, batch):
        return super().collate_fn(batch)


## Credit: HydraGNN
class HydraDataLoader(DataLoader):
    """Multi-threaded DataLoader with explicit CPU-affinity pinning for HPC nodes."""

    def __init__(self, dataset, **kwargs):
        super(HydraDataLoader, self).__init__(dataset, **kwargs)
        self._dataset_fetcher = _DatasetKind.create_fetcher(
            self._dataset_kind,
            self.dataset,
            self._auto_collation,
            self.collate_fn,
            self.drop_last,
        )

        self._pending = collections.deque()
        self._executor = None

        logging.debug("num_workers:", self.num_workers)
        logging.debug("len:", len(self._index_sampler))

    @staticmethod
    def worker_init(counter):
        core_width = 2
        if os.getenv("HYDRAGNN_AFFINITY_WIDTH") is not None:
            core_width = int(os.environ["HYDRAGNN_AFFINITY_WIDTH"])

        core_offset = 0
        if os.getenv("HYDRAGNN_AFFINITY_OFFSET") is not None:
            core_offset = int(os.environ["HYDRAGNN_AFFINITY_OFFSET"])

        with counter.get_lock():
            wid = counter.value
            counter.value += 1

        affinity = None
        if hasattr(os, "sched_getaffinity"):
            affinity_check = os.getenv("HYDRAGNN_AFFINITY")
            if affinity_check == "OMP":
                affinity = parse_omp_places(os.getenv("OMP_PLACES"))
            else:
                affinity = list(os.sched_getaffinity(0))

            affinity_mask = set(
                affinity[
                    core_width * wid
                    + core_offset : core_width * (wid + 1)
                    + core_offset
                ]
            )
            os.sched_setaffinity(0, affinity_mask)
            affinity = os.sched_getaffinity(0)

        hostname = socket.gethostname()
        logging.debug(
            f"Worker: pid={os.getpid()} hostname={hostname} ID={wid} affinity={affinity}"
        )
        return 0

    @staticmethod
    def fetch(dataset, ibatch, index, pin_memory=False):
        batch = [dataset[i] for i in index]
        # hostname = socket.gethostname()
        # log (f"Worker done: pid={os.getpid()} hostname={hostname} ibatch={ibatch}")
        # data = Batch.from_data_list(batch) ## for pytorch geometric
        if pin_memory:
            batch = torch.utils.data._utils.pin_memory.pin_memory(batch)
        return (ibatch, batch)

    # Bounded prefetch (AES round 2, 2026-11-05): the original __iter__ submitted every batch of the epoch at once, so finished batches
    # piled up until consumed (XL: up to 625 frames x 80 MB = 50 GB per rank, with 49 GB free per node); now at most PREFETCH x
    # num_workers batches are in flight and the next one is submitted as each is taken. Threads, not processes: they share the
    # DDStore handle, whose get() releases the GIL and is serialized per variable by DDStore's own lock.
    PREFETCH = 2

    def _submit(self):
        if self._n_submitted < self._n_batches:
            index = next(self._sampler_iter)
            self._pending.append(
                self._executor.submit(self.fetch, self.dataset, self._n_submitted, index, pin_memory=self.pin_memory)
            )
            self._n_submitted += 1

    def __iter__(self):
        logging.debug("Iterator reset")
        self.clean()
        self._num_yielded = 0
        self._sampler_iter = iter(self._index_sampler)
        self._n_batches = len(self._index_sampler)
        self._n_submitted = 0
        self._pending = collections.deque()
        counter = mp.Value("i", 0)
        self._executor = ThreadPoolExecutor(
            max_workers=self.num_workers,
            initializer=self.worker_init,
            initargs=(counter,),
        )
        for _ in range(self.PREFETCH * self.num_workers):
            self._submit()
        return self

    def __next__(self):
        if not self._pending:
            self.clean()
            raise StopIteration
        t0 = time.perf_counter()
        future = self._pending.popleft()
        self._submit()
        ibatch, data = future.result()
        t1 = time.perf_counter()
        self._num_yielded += 1
        if self.collate_fn is not None:
            data = self.collate_fn(data)
        NEXT_STAMPS[:] = [t0, t1, time.perf_counter()]  # read by gx_vit's step-time profile (AES_STEP_TIMES): where the fetch phase goes
        return data

    def clean(self):
        # an epoch cut short (limit_train_batches, a new __iter__): drop the batches still in flight and the threads
        for future in getattr(self, "_pending", ()):
            future.cancel()
        self._pending = collections.deque()
        if getattr(self, "_executor", None) is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None


class GXFrameDataset(Dataset):
    """Frame-level reader over gx-output.nc files; no normalization or windowing."""

    def __init__(
        self,
        glob_patterns=None,
        data_root=".",
        paths=None,
        window_size=8,
        t_min=0,
        Nm=None,
    ):
        super().__init__()

        self.window_size = window_size
        self.t_min = t_min
        self.Nm = Nm  # keep only the first Nm Hermite modes (None = keep all)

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

        self.n_times = []
        self.meta_list = []
        for path in self.files:
            meta = dict()
            ds = xr.open_dataset(path)
            self.n_times.append(ds["G"].shape[0])

            meta["path"] = path
            meta["ref_id"] = int(np.asarray(ds["ref_id"]).item())
            for k in ("q", "shat", "beta", "fphi", "fapar", "fbpar", "nfp", "zeta_center"):
                if k in ds:
                    meta[k] = float(np.asarray(ds[k]).item())
            if "desired_normalized_toroidal_flux" in ds:
                meta["desired_normalized_toroidal_flux"] = float(
                    np.asarray(ds["desired_normalized_toroidal_flux"]).item()
                )
            if "Rmaj" in ds:  # capitalized in the merged file; canonical key is lowercase
                meta["rmaj"] = float(np.asarray(ds["Rmaj"]).item())
            meta["tprims"] = ds["tprim"].values.tolist()
            meta["fprims"] = ds["fprim"].values.tolist()
            # Geometry + species params needed for field_solve / heat-flux / particle-flux
            # (see stellargx/compute_moments_and_field.py) and geo conditioning (see
            # compute_geo_features). Cheap to add here: the file is already open for the
            # scalar reads above, these are all small (Nz,)/(Nsp,) arrays, not the large G
            # array, and this only runs once per file at dataset init, not per __getitem__.
            # Stored as numpy arrays (not .tolist()) so torch's default_collate stacks
            # them into a proper (B, N) tensor per key instead of transpose-collating a
            # Python list into N separate (B,) tensors.
            for k in (
                "gds2", "gds21", "gds22", "bmag", "gbdrift", "cvdrift",
                "jacobian", "grho_big", "ky",
            ):
                if k in ds:
                    meta[k] = ds[k].values.astype(np.float64)
            if "gradpar" in ds:
                # scalar in the native format, theta-dependent in the merged file (see
                # _read_geometry_meta) — always store as an array so
                # compute_geo_features's np.atleast_1d(...).mean() handles both.
                meta["gradpar"] = np.atleast_1d(ds["gradpar"].values).astype(np.float64)
            if "kx" in ds:
                # GX stores kx sorted low->high; the FFT-order convention used by
                # kperp2/field_solve (stellargx/compute_moments_and_field.py) is
                # [0, 1, ..., Nkx_pos-1, -Nkx_neg, ..., -1] / X0, X0 = 1/kx_sorted[first positive].
                kx_sorted = ds["kx"].values
                Nkx = kx_sorted.shape[0]
                Nkx_pos = (Nkx + 1) // 2
                Nkx_neg = Nkx - Nkx_pos
                X0 = 1.0 / kx_sorted[kx_sorted > 0][0]
                meta["kx_fft"] = (
                    np.concatenate([np.arange(Nkx_pos), np.arange(-Nkx_neg, 0)]) / X0
                ).astype(np.float64)
            for k in ("z", "mass", "dens", "temp"):
                if k in ds:
                    meta[f"species_{k}"] = ds[k].values.astype(np.float64)
            self.meta_list.append(meta)
            ds.close()
        self.cum_frames = list(np.cumsum(self.n_times))
        _GEO_REQUIRED_KEYS = (
            "desired_normalized_toroidal_flux", "zeta_center", "q", "shat", "nfp",
            "rmaj", "bmag", "gds2", "gds21", "gds22", "gbdrift", "cvdrift",
            "gradpar", "jacobian", "grho_big",
        )
        if all(k in m for m in self.meta_list for k in _GEO_REQUIRED_KEYS):
            attach_geo_conditioning(self.meta_list)
        else:
            logger.warning(
                "GXFrameDataset: some files are missing geometry fields required for "
                "geo conditioning (older gx-output.nc?) — meta['geo'] will not be set."
            )
        logger.info(
            f"GXFrameDataset init: found {len(self.files)} files, total frames={self.cum_frames[-1]}"
        )

    def __len__(self):
        return self.cum_frames[-1]

    def _locate(self, idx):
        file_idx = int(np.searchsorted(self.cum_frames, idx, side="right"))
        offset = self.cum_frames[file_idx - 1] if file_idx > 0 else 0
        return file_idx, idx - offset

    def __getitem__(self, idx):
        x, meta = self.read(idx, self.window_size)
        return x, meta

    def read(self, offset, length):
        """Read `length` consecutive frames from global `offset`; one file open per spanned file."""
        end = offset + length
        chunks = []
        pos = offset
        while pos < end:
            file_idx, local_t = self._locate(pos)
            file_end = self.cum_frames[file_idx]
            n = min(end, file_end) - pos
            ds = xr.open_dataset(self.files[file_idx])
            g = ds["G"].isel(time=slice(local_t, local_t + n))
            if self.Nm is not None:
                g = g.isel(Nm=slice(0, self.Nm))
            arr = g.values
            ds.close()
            chunks.append(torch.from_numpy(arr).float())
            pos += n

        x = torch.cat(chunks, dim=0)
        file_idx, local_t = self._locate(offset)
        meta = {**self.meta_list[file_idx], "time_start": local_t}

        return x, meta

    def window_indices(self) -> list:
        """Return global frame indices that are valid window starts.

        A valid start index guarantees the full window [start, start+window_size)
        lies within a single file (no cross-file windows), and starts at or after
        t_min (skips each file's initial-transient frames).
        """
        indices = []
        for f, nt in enumerate(self.n_times):
            base = self.cum_frames[f - 1] if f > 0 else 0
            for t in range(max(0, self.t_min), max(0, nt - self.window_size + 1)):
                indices.append(base + t)
        return indices


# ─────────────────────────────────────────────────────────────────────────
# Segmented-restart ingest — read gx.restart.nc.Time_*.nc directly, no
# merged gx-output.nc written to disk.
#
# Some campaigns (e.g. GX runs restarted repeatedly for walltime limits)
# never produce a single continuous native output file. Instead each
# experiment directory holds ~hundreds of single-frame checkpoints:
#   gx.restart.nc.Time_<t>.nc   — full G(Nspecies,Nm,Nl,Nz,Nkx,Nky,ri), one
#                                  frame each (no time dimension)
#   gx.out.nc.Time_<t>.nc       — small (~10MB), has the Grids/Geometry
#                                  groups (kx, ky, theta, gds2, ...) needed
#                                  as side metadata
# The campaign summary script (not included in this repository) merges these into a
# ~126GB gx-output.nc per experiment; the classes below reproduce that
# same merge (rename/fftshift/dedup logic) lazily in memory instead, so no
# extra file is ever written.
#
# Cost tradeoff vs. merging to disk: metadata discovery (globbing
# directories, parsing gx.in, reading one small gx.out.nc per experiment)
# is done ONCE via build_segment_manifest() and cached to a small JSON
# manifest (see load_or_build_manifest) — call it from
# LightningDataModule.prepare_data(), never from setup(), since setup()
# runs on every DDP rank and re-globbing hundreds of files per experiment
# on every one of possibly hundreds of ranks is what actually risks
# hammering the shared Lustre MDS. The expensive part (opening the ~300
# per-experiment G segments) still happens at DDStore-preload time, but
# only once per (rank, experiment-touched) pair via the handle cache in
# GXSegmentedFrameDataset._open_experiment.
# ─────────────────────────────────────────────────────────────────────────


def _parse_gx_in(gx_in_path):
    """Parse gx.in the same way script/exp-summarize.py does."""
    with open(gx_in_path) as f:
        content = "[DEFAULT]\n" + f.read()
    cfg = configparser.ConfigParser(inline_comment_prefixes=("#", ";"))
    cfg.read_string(content)

    def _to_list(val):
        v = eval(val)
        return list(v) if hasattr(v, "__iter__") else [v]

    return {
        "tprims": _to_list(cfg["species"]["tprim"]),
        "fprims": _to_list(cfg["species"]["fprim"]),
        "species_z": _to_list(cfg["species"]["z"]),
        "species_mass": _to_list(cfg["species"]["mass"]),
        "species_dens": _to_list(cfg["species"]["dens"]),
        "species_temp": _to_list(cfg["species"]["temp"]),
        "beta": float(eval(cfg["Physics"]["beta"])),
        "fapar": float(eval(cfg["Physics"]["fapar"])),
        "fbpar": float(eval(cfg["Physics"]["fbpar"])),
        "fphi": float(eval(cfg.get("Physics", "fphi", fallback="1.0"))),
        "desired_normalized_toroidal_flux": float(
            eval(cfg["Geometry"]["desired_normalized_toroidal_flux"])
        ),
        "zeta_center": float(eval(cfg["Geometry"]["zeta_center"])),
    }


def _read_geometry_meta(geom_nc_path):
    """Pull grid coords + geometry scalars from one gx.out.nc.Time_*.nc file's
    Grids/Geometry groups. These are identical across every restart segment of
    one experiment, so a single (~10MB) file is enough — never touches the
    342MB gx.restart.nc or 4.3GB gx.big.nc segments."""
    with xr.open_dataset(geom_nc_path, group="Grids") as g:
        meta = {
            "kx": g["kx"].values.astype(np.float64).tolist(),
            "ky": g["ky"].values.astype(np.float64).tolist(),
            "theta": g["theta"].values.astype(np.float64).tolist(),
        }
    with xr.open_dataset(geom_nc_path, group="Geometry") as g:
        meta.update(
            {
                "gds2": g["gds2"].values.astype(np.float64).tolist(),
                "gds21": g["gds21"].values.astype(np.float64).tolist(),
                "gds22": g["gds22"].values.astype(np.float64).tolist(),
                "bmag": g["bmag"].values.astype(np.float64).tolist(),
                "gbdrift": g["gbdrift"].values.astype(np.float64).tolist(),
                "cvdrift": g["cvdrift"].values.astype(np.float64).tolist(),
                "jacobian": g["jacobian"].values.astype(np.float64).tolist(),
                "grho_big": g["grho"].values.astype(np.float64).tolist(),
                "q": float(g["q"].values),
                "shat": float(g["shat"].values),
                "nfp": float(g["nfp"].values),
                "rmaj": float(g["rmaj"].values),
                # gradpar is a scalar here (native format) but becomes theta-dependent
                # in the merged gx-output.nc (exp-summarize.py broadcasts it) — stored
                # as a 1-element list so compute_geo_features's np.atleast_1d(...).mean()
                # handles both representations identically.
                "gradpar": [float(g["gradpar"].values)],
            }
        )
    return meta


# The 12-value conditioning vector (see design discussion): a compact,
# per-experiment descriptor of "which flux tube, and which drive, is this" that
# the model would otherwise have no way to know — G alone doesn't reveal which
# equilibrium/radial-surface/field-line-position/gradient-drive produced it.
# tprim/fprim are gradient-drive physics, not geometry, but included since —
# like s/zeta_center — they vary per campaign2 experiment and are otherwise
# invisible to the model. beta is still excluded (only varies with species
# density/temp choices already captured via tprim/fprim; add if a campaign
# ever sweeps it directly).
#
# Started from 19 values and trimmed to 12 based on an empirical variance/
# correlation/reconstruction check across 240 real campaign2 experiments
# (5 refs x 6 s-values x all z/fp/tp combos):
#   - nfp: zero variance (W7-X always has 5 field periods)
#   - cvdrift0: r=0.98 with gbdrift0 — kept gbdrift0 (the more standard
#     ballooning-drive term)
#   - gds22_0: r=-0.98 with gds21_0
#   - tprim_elec, fprim_elec: dropped for a campaign2-specific reason, NOT a
#     physical one — this campaign's grid always fixes tprim_elec=3.0 and
#     fprim_elec==fprim_ion (tp<ion>-3.0 / fp<x>-<x> naming), so they carry
#     zero/redundant signal *here*. A future campaign that varies ion/electron
#     gradients independently would need them added back.
#   - shat, gds21_0: of all pairs tried, this pair was best-reconstructed
#     (avg R^2=0.983) from a linear fit on the remaining 12 — i.e. the least
#     unique information lost of any 2-feature cut considered.
GEO_FEATURE_NAMES = [
    "s",  # desired_normalized_toroidal_flux — which flux surface
    "zeta_center",  # field-line label / toroidal position (z in experiment naming)
    "tprim_ion",  # ion temperature gradient drive
    "fprim_ion",  # ion density gradient drive
    "q",  # safety factor
    "rmaj",  # major-radius normalization
    "bmag0",  # field strength, outboard midplane (theta index 0)
    "gds2_0",  # perpendicular-wavenumber metric, outboard midplane
    "gbdrift0",  # grad-B drift, outboard midplane — ballooning drive
    "mirror_ratio",  # max(bmag)/min(bmag) — trapped-particle fraction
    "gradpar_mean",  # parallel-transit/bounce-frequency scale
    "grho_flux_avg",  # flux-surface-averaged radial metric (same reduction as flux_fac)
]


def compute_geo_features(meta: dict) -> np.ndarray:
    """Assemble the GEO_FEATURE_NAMES vector from a meta dict. Works identically
    for GXFrameDataset (merged gx-output.nc) and GXSegmentedFrameDataset
    (native gx.out.nc segments) meta, since both populate the same key names."""
    bmag = np.asarray(meta["bmag"], dtype=np.float64)
    gds2 = np.asarray(meta["gds2"], dtype=np.float64)
    gbdrift = np.asarray(meta["gbdrift"], dtype=np.float64)
    gradpar = np.atleast_1d(np.asarray(meta["gradpar"], dtype=np.float64))
    jacobian = np.asarray(meta["jacobian"], dtype=np.float64)
    grho_big = np.asarray(meta["grho_big"], dtype=np.float64)
    tprims = meta["tprims"]  # [ion, electron]
    fprims = meta["fprims"]  # [ion, electron]

    return np.array(
        [
            meta["desired_normalized_toroidal_flux"],
            meta["zeta_center"],
            tprims[0],
            fprims[0],
            meta["q"],
            meta["rmaj"],
            bmag[0],
            gds2[0],
            gbdrift[0],
            float(bmag.max() / bmag.min()),
            float(gradpar.mean()),
            float((jacobian * grho_big).sum() / jacobian.sum()),
        ],
        dtype=np.float64,
    )


def attach_geo_conditioning(meta_list: list, geo_norm=None) -> None:
    """Mutates meta_list in place: adds "geo_raw" (raw GEO_FEATURE_NAMES vector)
    and "geo" (z-scored across meta_list — a dataset-wide, not per-sample,
    normalization, since these are fixed per-experiment properties, not a
    signal with variable per-sample amplitude like G) to every entry.
    geo_norm: {"mean": (12,), "std": (12,)} fixes the statistics instead (the ones a
    trained model saw: load_geo_norm), so a module over OTHER runs, or over one run
    (whose own statistics would give zeros), produces the vectors that model expects."""
    raw = np.stack([compute_geo_features(m) for m in meta_list], axis=0)  # (n_exp, len(GEO_FEATURE_NAMES))
    if geo_norm is not None:
        mean = np.asarray(geo_norm["mean"], np.float64)
        std = np.asarray(geo_norm["std"], np.float64)
        if mean.shape != (raw.shape[1],) or std.shape != (raw.shape[1],):
            raise ValueError(f"geo_norm has {mean.shape} / {std.shape}, the geometry vector has {raw.shape[1]} components")
    else:
        mean = raw.mean(axis=0)
        std = raw.std(axis=0)
        std = np.where(std < 1e-8, 1.0, std)  # constant features (e.g. nfp) -> no-op scale
    for m, r in zip(meta_list, raw):
        m["geo_raw"] = r
        m["geo"] = (r - mean) / std


def geo_norm_of(meta_list: list) -> dict:
    """The statistics attach_geo_conditioning used for meta_list (recomputed from its geo_raw rows,
    exactly its lines): what to store for a trained model so other modules can reproduce its vectors."""
    raw = np.stack([np.asarray(m["geo_raw"], np.float64) for m in meta_list], axis=0)
    std = raw.std(axis=0)
    return {"mean": raw.mean(axis=0), "std": np.where(std < 1e-8, 1.0, std), "names": list(GEO_FEATURE_NAMES),
            "runs": [os.path.basename(str(m["path"])) for m in meta_list]}


def load_geo_norm(path):
    """geo_norm from a .yaml ({mean: [...], std: [...]}) or .npz written by reproduce/pipeline/geo_norm.py (None -> None)."""
    if not path:
        return None
    if str(path).endswith((".yaml", ".yml")):
        import yaml
        d = yaml.safe_load(open(path))
    else:
        z = np.load(path, allow_pickle=True)
        d = {k: z[k] for k in z.files}
    return {"mean": np.asarray(d["mean"], np.float64), "std": np.asarray(d["std"], np.float64)}


# Bump whenever build_segment_manifest's per-experiment entry schema changes
# (new/renamed/removed keys) — load_or_build_manifest rejects a cached manifest
# stamped with a different version instead of handing a caller a manifest
# missing keys their (newer, or older) code expects. This bit us once already:
# GXSegmentedFrameDataset started requiring "nfp" after geometry conditioning
# was added, and a manifest cached before that (same data_root+patterns, so
# same cache filename) had no way to signal it was now stale.
MANIFEST_SCHEMA_VERSION = 3  # 3: per-experiment "times" and "segment_nframes"


def _segment_times(expdir, segments):
    """Frame times of an experiment's segments, in order, and frames per segment.

    gx.restart.nc.Time_<t>.nc holds one frame, so its time is read from the file
    name (no file is opened). A multi-frame snapshot file (gx.gdist.nc.Time_*.nc,
    Campaign #3: 200 frames every 0.25) has a time axis, which is read from the file.
    Which kind a run has is decided from its first segment.
    """
    with xr.open_dataset(os.path.join(expdir, segments[0]), decode_times=False) as d:
        multi = "time" in d.dims
    if not multi:
        times = [float(re.search(r"Time_([0-9.]+)\.nc$", s).group(1)) for s in segments]
        return times, [1] * len(segments)
    times, counts = [], []
    for s in segments:
        with xr.open_dataset(os.path.join(expdir, s), decode_times=False) as d:
            t = d["time"].values.astype(np.float64).tolist()
        times.extend(t)
        counts.append(len(t))
    return times, counts


def build_segment_manifest(
    data_root,
    expdir_glob_patterns,
    restart_glob="gx.restart.nc.Time_*.nc",
    geom_glob="gx.out.nc.Time_*.nc",
):
    """Scan experiment directories once and build a JSON-serializable manifest:
    each experiment's naturally-sorted segment file list, frame times, and the
    small scalar/geometry params GXSegmentedFrameDataset needs. Never reads G:
    single-frame restart segments are not opened at all (times come from the file
    names), multi-frame gx.gdist segments only for their time axis.
    """
    expdirs = []
    for pat in expdir_glob_patterns:
        expdirs.extend(glob.glob(os.path.join(data_root, pat), recursive=True))
    expdirs = sorted(set(d for d in expdirs if os.path.isdir(d)))

    if not expdirs:
        raise RuntimeError(
            f"No experiment directories found for patterns={expdir_glob_patterns} "
            f"under {data_root}"
        )

    experiments = []
    for expdir in expdirs:
        segments = natsorted(glob.glob(os.path.join(expdir, restart_glob)))
        if not segments:
            logger.warning(f"Skipping {expdir}: no files matching {restart_glob}")
            continue
        geom_files = natsorted(glob.glob(os.path.join(expdir, geom_glob)))
        if not geom_files:
            logger.warning(f"Skipping {expdir}: no files matching {geom_glob}")
            continue
        if not os.path.exists(os.path.join(expdir, "gx.in")):
            logger.warning(f"Skipping {expdir}: no gx.in")
            continue

        m = re.search(r"ref_(\w+)", expdir)
        ref_id = int(m.group(1)) if m else -1

        rel = [os.path.relpath(p, expdir) for p in segments]
        times, counts = _segment_times(expdir, rel)
        entry = {
            "expdir": expdir,
            "segments": rel,
            "times": times,
            "segment_nframes": counts,
            "ref_id": ref_id,
        }
        entry.update(_parse_gx_in(os.path.join(expdir, "gx.in")))
        entry.update(_read_geometry_meta(geom_files[0]))
        experiments.append(entry)

    if not experiments:
        raise RuntimeError(
            "No usable experiment directories found (missing gx.in / segments)."
        )

    return {"schema_version": MANIFEST_SCHEMA_VERSION, "experiments": experiments}


def load_or_build_manifest(manifest_path, builder_fn):
    """Load a cached manifest if present and current, else (re)build it and
    cache atomically.

    Safe under concurrent callers (Lightning calls prepare_data() once per node,
    on that node's local rank 0 — this Lightning version has no way to force a
    single global call): each writer builds to a PID-suffixed tmp file and
    atomically os.replace()s it into place, so a reader can never observe a
    torn/partial manifest. Concurrent per-node builders just redo the (cheap,
    metadata-only) scan redundantly rather than corrupt anything.
    """
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            manifest = json.load(f)
        if manifest.get("schema_version") == MANIFEST_SCHEMA_VERSION:
            return manifest
        logger.warning(
            f"Manifest at {manifest_path} has schema_version="
            f"{manifest.get('schema_version')!r}, expected {MANIFEST_SCHEMA_VERSION} "
            "— rebuilding."
        )

    manifest = builder_fn()

    os.makedirs(os.path.dirname(manifest_path) or ".", exist_ok=True)
    tmp_path = f"{manifest_path}.tmp.{os.getpid()}"
    with open(tmp_path, "w") as f:
        json.dump(manifest, f)
    os.replace(tmp_path, manifest_path)  # atomic on POSIX
    return manifest


class GXSegmentedFrameDataset(Dataset):
    """Frame-level reader over an experiment's G segments — single-frame
    gx.restart.nc.Time_*.nc files, or multi-frame gx.gdist.nc.Time_*.nc snapshot
    files (Campaign #3) — no merged gx-output.nc is ever written. Drop-in replacement for
    GXFrameDataset: exposes the same public surface (.window_size, .t_min,
    .meta_list, ._locate, .read, .window_indices) so GXDistDataset works with
    it unchanged.

    Each experiment's ~hundreds of single-frame segment files are lazily
    concatenated into one virtual (time, s, Nm, Nl, theta, kx, ky, ri) xarray
    handle on first access (mirrors script/exp-summarize.py's merge2() +
    --include_dist post-processing) and cached for the life of this object,
    so repeated reads into the same experiment (e.g. DDStore's chunked
    preload) don't reopen its segment files more than once.

    frame_stride keeps every frame_stride-th saved frame. t_start (one time per
    experiment, or None) drops each experiment's frames before that time, e.g.
    the start of its quasi-steady stage, so the frame index space (and the
    DDStore preload) holds only the frames that are used; experiments then have
    different numbers of frames. t_min still skips frames counted after that.
    t_end (one time per experiment, or None) likewise drops frames after that time.
    max_window_starts (int or None) keeps only the first that many window starts
    of each experiment, for training on rollouts from a fixed point in time.
    """

    def __init__(self, manifest, window_size=8, t_min=0, Nm=None, frame_stride=1, t_start=None, t_end=None,
                 max_window_starts=None, geo_norm=None, t_boundary=None, stride_post=None):
        super().__init__()
        self.window_size = window_size
        self.geo_norm = geo_norm  # fixed geometry statistics (attach_geo_conditioning), None: this manifest's own
        self.t_min = t_min
        self.Nm = Nm  # keep only the first Nm Hermite modes (None = keep all)
        self.frame_stride = int(frame_stride)
        # stage-aware sampling (AES, 2026-10-21): with t_boundary (one time per experiment, or None) the kept frames are every
        # frame_stride-th saved frame before the experiment's boundary and every stride_post-th after it (e.g. 4 and 16 saved
        # frames at 0.25-unit spacing = every unit before the stage-4 start, every 4 units after). Without it (the default), the
        # old uniform stride, read as a contiguous slice: every checkpoint trained before this change loads unchanged.
        self.stride_post = int(stride_post) if stride_post is not None else None
        if t_boundary is not None and self.stride_post is None:
            raise ValueError("t_boundary needs stride_post")

        self.experiments = manifest["experiments"]
        if not self.experiments:
            raise RuntimeError("Manifest contains no experiments.")
        for name, v in (("t_start", t_start), ("t_end", t_end), ("t_boundary", t_boundary)):
            if v is not None and len(v) != len(self.experiments):
                raise ValueError(f"{name} has {len(v)} entries for {len(self.experiments)} experiments")
        self.max_window_starts = max_window_starts

        # kept frame k of experiment e is saved frame kept_idx[e][k] (= raw_start[e] + k * frame_stride when uniform)
        self.raw_start, self.n_times, self.frame_times, self.kept_idx = [], [], [], []
        self.uniform = t_boundary is None
        for i, e in enumerate(self.experiments):
            times = np.asarray(e.get("times") or np.arange(len(e["segments"])), dtype=np.float64)
            first, last = 0, len(times)
            if (t_start is not None or t_end is not None or t_boundary is not None) and "times" not in e:
                raise RuntimeError("t_start / t_end / t_boundary need frame times; rebuild the manifest")
            if t_start is not None and t_start[i] is not None:
                first = int(np.searchsorted(times, t_start[i] - 1e-6))
            if t_end is not None and t_end[i] is not None:
                last = int(np.searchsorted(times, t_end[i] + 1e-6))
            if self.uniform:
                idx = np.arange(first, last, self.frame_stride)
            else:
                # dense part [first, b) at frame_stride, coarse part [b, last) at stride_post, b = the first saved frame at or after
                # the boundary; a boundary at or before t_start[i] makes the whole run coarse, one after t_end[i] the whole run dense
                b = int(np.searchsorted(times, float(t_boundary[i]) - 1e-6)) if t_boundary[i] is not None else last
                b = min(max(b, first), last)
                idx = np.concatenate([np.arange(first, b, self.frame_stride), np.arange(b, last, self.stride_post)])
            self.raw_start.append(first)
            self.kept_idx.append(idx.astype(np.int64))
            self.n_times.append(len(idx))
            self.frame_times.append(times[idx])
        self.cum_frames = list(np.cumsum(self.n_times))

        self.meta_list = []
        for e in self.experiments:
            meta = {"path": e["expdir"], "ref_id": e["ref_id"]}
            for k in (
                "q", "shat", "beta", "fphi", "fapar", "fbpar", "nfp",
                "rmaj", "zeta_center", "desired_normalized_toroidal_flux",
            ):
                meta[k] = float(e[k])
            meta["tprims"] = e["tprims"]
            meta["fprims"] = e["fprims"]
            for k in (
                "gds2", "gds21", "gds22", "bmag", "gbdrift", "cvdrift",
                "jacobian", "grho_big", "ky", "gradpar",
            ):
                meta[k] = np.asarray(e[k], dtype=np.float64)
            kx_sorted = np.asarray(e["kx"], dtype=np.float64)
            Nkx = kx_sorted.shape[0]
            Nkx_pos = (Nkx + 1) // 2
            Nkx_neg = Nkx - Nkx_pos
            X0 = 1.0 / kx_sorted[kx_sorted > 0][0]
            meta["kx_fft"] = (
                np.concatenate([np.arange(Nkx_pos), np.arange(-Nkx_neg, 0)]) / X0
            ).astype(np.float64)
            for k in ("z", "mass", "dens", "temp"):
                meta[f"species_{k}"] = np.asarray(e[f"species_{k}"], dtype=np.float64)
            self.meta_list.append(meta)

        attach_geo_conditioning(self.meta_list, self.geo_norm)

        logger.info(
            f"GXSegmentedFrameDataset init: {len(self.experiments)} experiments, "
            f"frame_stride={self.frame_stride}"
            + ("" if self.uniform else f" before the boundary, {self.stride_post} after (stage-aware)")
            + f", frames per experiment {min(self.n_times)}-{max(self.n_times)}, total frames={self.cum_frames[-1]}"
        )

        self._ds_cache = {}  # exp_idx -> lazily-opened, concatenated xr.Dataset (bounded LRU, see _open_experiment)
        # Why bounded (2026-10-11): a 4-node decoder fit over 45 runs (32 loader workers per node, each eventually touching
        # every run) was OOM-killed on host memory after 28 min; every cached open_mfdataset keeps its files' netCDF /
        # HDF5 chunk caches alive, so per-worker memory grew with the number of runs touched. 16 runs survived, 45 did not.
        self.max_open_experiments = int(os.environ.get("GX_MAX_OPEN_EXPERIMENTS", 8))

    def __len__(self):
        return self.cum_frames[-1]

    def _locate(self, idx):
        exp_idx = int(np.searchsorted(self.cum_frames, idx, side="right"))
        offset = self.cum_frames[exp_idx - 1] if exp_idx > 0 else 0
        return exp_idx, idx - offset

    def __getitem__(self, idx):
        return self.read(idx, self.window_size)

    def _open_experiment(self, exp_idx):
        """Lazily build (once) and cache the concatenated G dataset for one
        experiment. Mirrors script/exp-summarize.py's merge2() + the
        --include_dist post-processing in its __main__: expand each segment's
        scalar time into a length-1 time dim, combine by coordinate, drop
        near-duplicate restarts, fftshift kx, rename dims to match gx-output.nc
        convention.
        """
        if exp_idx in self._ds_cache:
            self._ds_cache[exp_idx] = self._ds_cache.pop(exp_idx)  # most recently used last
            return self._ds_cache[exp_idx]
        while self.max_open_experiments > 0 and len(self._ds_cache) >= self.max_open_experiments:
            old = self._ds_cache.pop(next(iter(self._ds_cache)))  # least recently used first (insertion order)
            try:
                old.close()
            except Exception:  # noqa: BLE001
                pass

        e = self.experiments[exp_idx]
        files = [os.path.join(e["expdir"], s) for s in e["segments"]]

        if max(e.get("segment_nframes", [1])) > 1:
            # multi-frame snapshot files: concatenate along their own time axis.
            # No time rounding/de-duplication — that would merge 0.25-spaced frames.
            dx = xr.open_mfdataset(
                files, combine="nested", concat_dim="time", combine_attrs="override",
                decode_times=False,
            )
            if dx.sizes["time"] != len(e["times"]):
                raise RuntimeError(
                    f"{e['expdir']}: {dx.sizes['time']} frames on disk, manifest has "
                    f"{len(e['times'])}; rebuild the manifest"
                )
        else:
            def _preprocess(ds):
                return ds.expand_dims(time=[ds.time.item()])

            dx = xr.open_mfdataset(
                files, combine_attrs="override", preprocess=_preprocess
            )
            time_floor = np.floor(dx["time"] * 2) / 2
            dx = dx.assign_coords(time=time_floor)
            dx = dx.drop_duplicates(dim="time", keep="first")

        dx = dx.rename({"Nspecies": "s", "Nkx": "kx", "Nky": "ky", "Nz": "theta"})
        Nkx = dx.sizes["kx"]
        dx = dx.roll(kx=Nkx // 2, roll_coords=False)  # fftshift, matches exp-summarize.py
        dx = dx.assign_coords(
            kx=np.asarray(e["kx"], dtype=np.float64),
            ky=np.asarray(e["ky"], dtype=np.float64),
            theta=np.asarray(e["theta"], dtype=np.float64),
        )

        self._ds_cache[exp_idx] = dx
        return dx

    def read(self, offset, length):
        """Read `length` consecutive frames from global `offset`."""
        end = offset + length
        chunks = []
        pos = offset
        while pos < end:
            exp_idx, local_t = self._locate(pos)
            exp_end = self.cum_frames[exp_idx]
            n = min(end, exp_end) - pos
            dx = self._open_experiment(exp_idx)
            if self.uniform:  # contiguous strided slice, as before
                a = self.raw_start[exp_idx] + local_t * self.frame_stride
                g = dx["G"].isel(time=slice(a, a + n * self.frame_stride, self.frame_stride))
            else:  # stage-aware: the kept frames' saved indices (sorted, so a window across the boundary mixes the two spacings)
                g = dx["G"].isel(time=self.kept_idx[exp_idx][local_t : local_t + n])
            if self.Nm is not None:
                g = g.isel(Nm=slice(0, self.Nm))
            arr = g.values
            chunks.append(torch.from_numpy(arr).float())
            pos += n

        x = torch.cat(chunks, dim=0)
        exp_idx, local_t = self._locate(offset)
        meta = {
            **self.meta_list[exp_idx],
            "time_start": local_t,
            "t_start": float(self.frame_times[exp_idx][local_t]),
        }
        return x, meta

    def window_indices(self) -> list:
        indices = []
        for f, nt in enumerate(self.n_times):
            base = self.cum_frames[f - 1] if f > 0 else 0
            stop = max(0, nt - self.window_size + 1)
            if self.max_window_starts is not None:
                stop = min(stop, max(0, self.t_min) + self.max_window_starts)
            for t in range(max(0, self.t_min), stop):
                indices.append(base + t)
        return indices


def node_mem_line():
    """One line of this node's memory (from /proc/meminfo) and this process's RSS: 'node mem: anon A GB, cached C GB, available V of
    T GB; this rank VmRSS R GB'. AnonPages is what the ranks really hold; Cached is the page cache of the files they read (reclaimable;
    SLURM's cgroup accounting adds it to MaxRSS, which is why the timing links reported ~2x the DDStore share, 2026-10-22)."""
    try:
        mi = {}
        for l in open("/proc/meminfo"):
            k, v = l.split(":")
            mi[k] = int(v.split()[0]) / 1e6
        rss = 0.0
        for l in open("/proc/self/status"):
            if l.startswith("VmRSS"):
                rss = int(l.split()[1]) / 1e6
        return (f"node mem: anon {mi.get('AnonPages', 0):.1f} GB, cached {mi.get('Cached', 0):.1f} GB, available "
                f"{mi.get('MemAvailable', 0):.0f} of {mi.get('MemTotal', 0):.0f} GB; this rank VmRSS {rss:.1f} GB")
    except Exception as e:  # noqa: BLE001
        return f"node mem: unavailable ({e})"


def _malloc_trim():
    """glibc keeps the heap's freed blocks (the preload's per-chunk temporaries: the 1.7 GB frame tensor, its record-array copy, the
    file slabs) and never returns them, so a rank's RSS after the preload sat at ~2x its DDStore share (2026-10-21 timing link; the
    2026-10-22 login-node probe: 11.8 GB for a 5.1 GB share, malloc_trim(0) returned 4 GB at once). Trimming after every chunk keeps
    the high-water mark at one chunk. reproduce/slurm/job-frontier.sh also sets MALLOC_MMAP_THRESHOLD_ / MALLOC_TRIM_THRESHOLD_ / MALLOC_ARENA_MAX,
    which removed the whole overshoot in the probe. No-op where libc has no malloc_trim."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:  # noqa: BLE001
        pass


class GXDistDataset(Dataset):
    """DDStore-backed frame store; each stored item is one frame, __getitem__ returns window_size frames."""

    def __init__(
        self,
        dataset,
        ddp_group=None,
        comm=None,
        ddstore_width=None,
        method=1,  # 0: MPI, 1: libfabric, 2: core / reader split (role, handshake_dir)
        chunk_size=20,
        window_size: int = 1,
        role: str = "store",  # method 2 (AES2-PLAN 4d): "core" publishes its share and serves until <handshake_dir>/stop; "reader" joins
        handshake_dir: Optional[str] = None,
    ):
        super().__init__()
        self.dataset = dataset
        self.window_size = window_size
        self.method = method
        # get_batch into registered, reused receive buffers (AES round 2, 2026-11-05; methods 1 / 2): one call per window with all its
        # reads in flight, and no memory registration per read (a fresh np.zeros buffer per __getitem__ re-registered 80 MB each
        # time); DDSTORE_GET_BATCH=0 restores the per-chunk get() into a new buffer (A/B)
        self._get_batch = method != 0 and os.environ.get("DDSTORE_GET_BATCH", "1") != "0"
        self._reuse_after = int(os.environ.get("AES_REUSE_AFTER", "0") or 0)
        self._nget, self._last = 0, None
        self._recv_pool = queue.Queue()  # registered buffers not in use; grows to the number of concurrent readers
        assert (
            dataset.window_size == self.window_size
        ), "GXDistDataset window_size must match the wrapped GXFrameDataset"
        if method == 2:
            # Method 2 without MPI (one MPMD step: MPI_COMM_WORLD spans the core and the trial programs, so neither uses MPI here).
            assert role in ("core", "reader") and handshake_dir, "method 2 needs role core / reader and handshake_dir"
            import pyddstore as dds

            self.rank = int(os.getenv("SLURM_PROCID", "0"))
            if not os.getenv("DDSTORE_NIC_MAP"):
                os.environ.setdefault("FABRIC_IFACE", f"{'cxi' if os.environ.get('DDSTORE_FABRIC', 'hsn') == 'cxi' else 'hsn'}{int(os.getenv('SLURM_LOCALID', '0')) // 2}")
            if role == "core":
                self._init_core(dds, handshake_dir, chunk_size)
            else:
                self._init_reader(dds, handshake_dir)
            return
        import mpi4py

        mpi4py.rc.thread_level = "serialized"
        mpi4py.rc.threads = False
        from mpi4py import MPI
        import pyddstore as dds

        self.ddp_group = ddp_group

        self.comm = comm if comm is not None else MPI.COMM_WORLD
        self.rank = self.comm.Get_rank()
        self.comm_size = self.comm.Get_size()

        self.ddstore_width = (
            ddstore_width if ddstore_width is not None else self.comm_size
        )
        self.ddstore_comm = self.comm.Split(self.rank // self.ddstore_width, self.rank)
        self.ddstore_comm_rank = self.ddstore_comm.Get_rank()
        self.ddstore_comm_size = self.ddstore_comm.Get_size()

        gpu_id = int(os.getenv("SLURM_LOCALID", "0"))
        rank2nic = {0: 4, 1: 5, 2: 2, 3: 3, 4: 6, 5: 7, 6: 0, 7: 1}
        # DDSTORE_FABRIC=cxi (native Slingshot) names the NIC cxi<n>; the default hsn path (tcp;ofi_rxm) names it hsn<n>. Since Frontier's
        # 2026-11-10 maintenance (libfabric 2.3.1) MPI filters libfabric to cxi in a multi-node step, so only the cxi path finds a fabric.
        nic = "cxi" if os.environ.get("DDSTORE_FABRIC", "hsn") == "cxi" else "hsn"
        os.environ["FABRIC_IFACE"] = f"{nic}{gpu_id // 2}"

        self.ddstore = dds.PyDDStore(self.ddstore_comm, method=method)

        rx = list(nsplit(range(len(dataset)), self.ddstore_comm_size))[
            self.ddstore_comm_rank
        ]
        self.chunk_offset = rx.start
        self.chunk_length = rx.stop - rx.start

        pbar = tqdm(
            total=self.chunk_length,
            disable=(self.rank != 0),
            desc=f"DDStore preload",
            miniters=1,
        )

        # Every rank must run the same number of iterations: each ends in a Barrier of ddstore_comm, so the chunk count is taken from
        # the LONGEST local share (ranks hold floor or ceil of the mean; 41 vs 40 frames at chunk_size 20 gave 3 vs 2 iterations and
        # a preload deadlock, aes-XS2b link 1 5730847, 2026-10-22). A rank past its own frames only joins the barrier.
        max_length = self.ddstore_comm.allreduce(self.chunk_length, op=MPI.MAX)
        n_chunks = (max_length - 1) // chunk_size + 1
        for k in range(n_chunks):
            local_off = k * chunk_size
            n = min(chunk_size, self.chunk_length - local_off)
            if n <= 0:
                self.ddstore_comm.Barrier()
                continue
            # read() opens each spanned file once and slices contiguously
            frames, _ = dataset.read(
                self.chunk_offset + local_off, n
            )  # (n, *frame_shape)

            if k == 0:
                self.frame_dtype = np.dtype([("data", np.float32, frames.shape[1:])])
                logger.info(
                    f"[{self.rank}] GXDistDataset init: "
                    f"frame={tuple(frames.shape[1:])} "
                    f"({self.frame_dtype.itemsize / 1024**3:.3f} GB/frame), "
                    f"local_frames={self.chunk_length} "
                    f"({self.chunk_length * self.frame_dtype.itemsize / 1024**3:.2f} GB)"
                )
                # init takes LOCAL count — DDStore allocates only this rank's share
                self.ddstore.init(
                    "frames", self.chunk_length, self.frame_dtype.itemsize
                )

            frame_arr = np.array([(f,) for f in frames.numpy()], dtype=self.frame_dtype)
            assert frame_arr.flags.c_contiguous
            self.ddstore.update(
                f"frames",
                frame_arr.view(dtype=np.uint8).reshape(n, -1),
                offset=local_off,
            )
            del frame_arr, frames
            gc.collect()
            _malloc_trim()  # return the chunk's freed temporaries to the OS (see _malloc_trim)
            pbar.update(n)
            self.ddstore_comm.Barrier()

        pbar.close()
        self.chunk_list = self.ddstore_comm.allgather(self.chunk_length)
        self.cum_chunk_list = list(np.cumsum(self.chunk_list))
        self.total_ns = self.cum_chunk_list[-1]
        logger.info(
            "[%d] GXDistDataset: local_frames=%d global_frames=%d"
            % (self.rank, self.chunk_length, self.total_ns)
        )
        if os.getenv("SLURM_LOCALID", "0") == "0":
            logger.info("[%d] after preload, %s" % (self.rank, node_mem_line()))
        self.ddstore_comm.Barrier()

    def _layout_key(self):
        """Identifies the frame index the core published: a reader built from another preset (other runs, stride or t_range) would
        read the wrong frames at the right indices, so the reader compares this with the core's meta.json."""
        ds = self.dataset
        h = hashlib.sha1()
        for m, t in zip(ds.meta_list, getattr(ds, "frame_times", [None] * len(ds.meta_list))):
            h.update(str(m.get("path")).encode())
            if t is not None:
                h.update(np.asarray(t, dtype=np.float64).tobytes())
        return f"{len(ds)}:{h.hexdigest()[:16]}"

    def _init_core(self, dds, hs, chunk_size):
        """Method 2 core rank (SLURM_PROCID / SLURM_NTASKS of the core program, set per core group by the MPMD task wrapper): hold the
        rank's nsplit share of the frames, publish it through files in hs, and (rank 0) write meta.json and ready once every rank has
        filled its share. serve() then blocks until hs/stop."""
        size = int(os.environ["SLURM_NTASKS"])
        self.hs = hs
        rx = list(nsplit(range(len(self.dataset)), size))[self.rank]
        self.chunk_offset, self.chunk_length = rx.start, rx.stop - rx.start
        self.chunk_list = [len(r) for r in nsplit(range(len(self.dataset)), size)]
        self.cum_chunk_list = list(np.cumsum(self.chunk_list))
        self.total_ns = self.cum_chunk_list[-1]
        frames, _ = self.dataset.read(self.chunk_offset, 1)
        self.frame_dtype = np.dtype([("data", np.float32, frames.shape[1:])])
        del frames
        self.ddstore = dds.PyDDStore(None, method=2, handshake_dir=hs, rank=self.rank, size=size)
        self.ddstore.init("frames", self.chunk_length, self.frame_dtype.itemsize)  # collective, through files in hs
        t0 = time.time()
        logger.info(
            f"[core {self.rank}/{size}] frame={self.frame_dtype['data'].shape} ({self.frame_dtype.itemsize / 1024**3:.3f} GB/frame), "
            f"local_frames={self.chunk_length} ({self.chunk_length * self.frame_dtype.itemsize / 1024**3:.2f} GB)"
        )
        for local_off in range(0, self.chunk_length, chunk_size):
            n = min(chunk_size, self.chunk_length - local_off)
            frames, _ = self.dataset.read(self.chunk_offset + local_off, n)
            frame_arr = np.array([(f,) for f in frames.numpy()], dtype=self.frame_dtype)
            self.ddstore.update("frames", frame_arr.view(dtype=np.uint8).reshape(n, -1), offset=local_off)
            del frame_arr, frames
            gc.collect()
            _malloc_trim()
        logger.info(f"[core {self.rank}/{size}] filled {self.chunk_length} frames in {time.time() - t0:.0f} s; {node_mem_line()}")
        dds.FileComm(hs, self.rank, size, "gxcore").barrier()
        if self.rank == 0:
            meta = {"n_core": size, "chunk_list": [int(c) for c in self.chunk_list], "frame_shape": list(self.frame_dtype["data"].shape),
                    "layout": self._layout_key(), "fill_s": time.time() - t0}
            with open(os.path.join(hs, "meta.json"), "w") as f:
                json.dump(meta, f)
            open(os.path.join(hs, "ready"), "w").write("ready\n")
            logger.info(f"[core 0] {hs} ready: {self.total_ns} frames on {size} ranks")

    def serve(self, poll_s=10):
        """Core: keep the published memory alive until <hs>/stop, then release it."""
        while not os.path.exists(os.path.join(self.hs, "stop")):
            time.sleep(poll_s)
        self.ddstore.free()

    def _init_reader(self, dds, hs, timeout_s=3600):
        """Method 2 reader (a trial rank): wait for the core's ready file, check that this rank's frame index matches the published
        one, and join the store; reads then go over RDMA to the core ranks' memory."""
        t0 = time.time()
        while not os.path.exists(os.path.join(hs, "ready")):
            if time.time() - t0 > timeout_s:
                raise TimeoutError(f"DDStore core in {hs} not ready after {timeout_s} s")
            time.sleep(5)
        meta = json.load(open(os.path.join(hs, "meta.json")))
        if meta["layout"] != self._layout_key():
            raise RuntimeError(f"reader frame index {self._layout_key()} != core's {meta['layout']} ({hs}): different data preset")
        self.frame_dtype = np.dtype([("data", np.float32, tuple(meta["frame_shape"]))])
        self.chunk_list = meta["chunk_list"]
        self.cum_chunk_list = list(np.cumsum(self.chunk_list))
        self.total_ns = self.cum_chunk_list[-1]
        self.ddstore = dds.PyDDStore(None, method=2, handshake_dir=hs, n_core=meta["n_core"])
        self.ddstore.join("frames")
        logger.info(f"[reader {self.rank}] joined {hs}: {self.total_ns} frames on {meta['n_core']} core ranks")

    def __len__(self):
        return self.total_ns

    def _read_window(self, idx, length):
        try:
            buf = self._recv_pool.get_nowait()
        except queue.Empty:
            buf = np.empty((length, self.frame_dtype.itemsize), dtype=np.uint8)
            self.ddstore.register_recv("frames", buf)  # once; the store keeps it alive
        try:
            self.ddstore.get_batch("frames", buf, np.arange(idx, idx + length, dtype=np.int64))
            return buf.copy()  # the buffer goes back to the pool for the next read; prefetched batches must not alias it
        finally:
            self._recv_pool.put(buf)

    def __getitem__(self, idx):
        # AES_REUSE_AFTER=N (scaling control, 2026-11-16): after N reads this rank returns its last sample again without touching
        # the store, so the steps after N run with no fetch and no loader work (is the slower forward pass due to the store?)
        if self._reuse_after:
            self._nget += 1
            if self._nget > self._reuse_after and self._last is not None:
                return self._last
        out = self._getitem(idx)
        if self._reuse_after:
            self._last = out
        return out

    def _getitem(self, idx):
        length = self.window_size
        if self._get_batch:
            val = self._read_window(idx, length)
            end = pos = idx + length  # skips the per-chunk loop below
        else:
            val = np.zeros((length, self.frame_dtype.itemsize), dtype=np.uint8)
            end = idx + length
            pos = idx
        while pos < end:
            ddstore_idx, local_t = self._locate(pos)
            chunk_end = self.cum_chunk_list[ddstore_idx]
            n = min(end, chunk_end) - pos
            logger.debug(
                f"get_chunk: pos={pos} ddstore_idx={ddstore_idx} local_t={local_t} n={n}"
            )
            self.ddstore.get(f"frames", val[pos - idx : pos - idx + n], pos)
            pos += n

        file_idx, local_t = self.dataset._locate(idx)
        meta = {**self.dataset.meta_list[file_idx], "time_start": local_t}
        if hasattr(self.dataset, "frame_times"):
            meta["t_start"] = float(self.dataset.frame_times[file_idx][local_t])

        x = torch.from_numpy(val.view(self.frame_dtype)[:, 0]["data"])
        return x, meta

    def _locate(self, idx):
        ddstore_idx = int(np.searchsorted(self.cum_chunk_list, idx, side="right"))
        offset = self.cum_chunk_list[ddstore_idx - 1] if ddstore_idx > 0 else 0
        return ddstore_idx, idx - offset

    def window_indices(self) -> list:
        return self.dataset.window_indices()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Test GXFrameDataset")
    parser.add_argument(
        "--data_root",
        required=True,
        help="directory that contains the GX run directories",
    )
    parser.add_argument(
        "--pattern",
        required=True,
        help="glob of GX output files below data_root",
    )
    parser.add_argument("--n_chunks", type=int, default=8)
    parser.add_argument("--window_size", type=int, default=8)
    parser.add_argument(
        "--log", default="DEBUG", choices=["DEBUG", "INFO", "WARNING", "ERROR"]
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log), format="[%(levelname)s] %(message)s"
    )
    logger = logging.getLogger(__name__)

    import mpi4py

    mpi4py.rc.thread_level = "serialized"
    mpi4py.rc.threads = False
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    world_size = comm.Get_size()

    # --- GXFrameDataset ---
    if rank == 0:
        print(f"\n=== GXFrameDataset ===")
    ds = GXFrameDataset(
        glob_patterns=[args.pattern],
        data_root=args.data_root,
        window_size=args.window_size,
    )
    if rank == 0:
        print(f"files       : {len(ds.files)}")
        print(f"n_times     : {ds.n_times}")
        print(f"total frames: {len(ds)}")
        print(f"window_size : {ds.window_size}")

        x, meta = ds[0]
        print(f"ds[0] x     : shape={tuple(x.shape)} dtype={x.dtype}")
        print(f"ds[0] meta  : {list(meta.keys())}")

        win = ds.window_indices()
        print(f"window_indices: {len(win)}  first={win[:3]}  last={win[-3:]}")

        x2, _ = ds.read(0, args.window_size)
        print(f"read(0, {args.window_size}): shape={tuple(x2.shape)}")

    # --- GXDistDataset ---
    if rank == 0:
        print(f"\n=== GXDistDataset (rank {rank}/{world_size}) ===")

    dist_ds = GXDistDataset(ds, comm=comm, method=0, window_size=args.window_size)

    comm.Barrier()
    print(
        f"[rank {rank}] total_ns={len(dist_ds)}  chunk_offset={dist_ds.chunk_offset}  chunk_length={dist_ds.chunk_length}"
    )
    comm.Barrier()

    x, meta = dist_ds[0]
    print(
        f"[rank {rank}] dist_ds[0]: shape={tuple(x.shape)}  meta keys={list(meta.keys())}"
    )
    comm.Barrier()

    win = dist_ds.window_indices()
    print(f"[rank {rank}] window_indices: {len(win)}")
    comm.Barrier()

    if rank == 0:
        print("\n[DDStore test] passed")
