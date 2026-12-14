#!/usr/bin/env python3
"""Restart pilot (paper Sec. 4.2), step 2: write G into the copied start checkpoints of the pilot runs
hc-gx/branch/restart-pilot/<name> (set up by make_branch.py with eps 0, so the copy is the campaign's own checkpoint).

    python -m reproduce.pipeline.restart_pilot_write [--states hc-gx/restart-pilot-states.npz]     (paths relative to $STELLARGX_WORK)

GX's checkpoint holds G with Nm = 16 Hermite orders; the stored / decoded G has m 0-3 (the gdist snapshot equals gx.restart G[:, 0:4]
bit for bit, checked on heldout-h1 at t_c; the loader's G has kx centred, so it is ifftshifted over axis 4 before writing). Per run (G of restart_pilot_states.py):
  rp-trunc  m 0-3 = G_true (the checkpoint's own), m >= 4 = 0      control: the truncation alone
  rp-dec    m 0-3 = G_dec  (decoder on the true latent at t_c), m >= 4 = the checkpoint's
  rp-dec0   m 0-3 = G_dec, m >= 4 = 0                              the surrogate state as it is (no GX information beyond m 3)
  rp-step0  m 0-3 = G_step (stepper after 100 units, t_c + 100), m >= 4 = 0; container = the campaign checkpoint at t_c + 100
The file is changed in place with netCDF4 (r+: same size, so the driver's restart-file check holds), only in hc-gx/branch/restart-pilot/.
A run whose RESTART_G.txt exists is not touched again (never overwrites twice)."""
import argparse
import hashlib
import os
import sys

import netCDF4 as nc
import numpy as np

from reproduce.paths import chdir_work

RUNS = {"rp-trunc": ("G_true", 0, "t0"), "rp-dec": ("G_dec", None, "t0"), "rp-dec0": ("G_dec", 0, "t0"), "rp-step0": ("G_step", 0, "t_step")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", default="hc-gx/restart-pilot-states.npz")
    a = ap.parse_args()
    chdir_work()
    z = np.load(a.states, allow_pickle=True)
    for name, (src, high, tk) in RUNS.items():
        W = f"hc-gx/branch/restart-pilot/{name}"
        mark = f"{W}/RESTART_G.txt"
        if os.path.exists(mark):
            print(f"{W}: already written ({mark}); not touched")
            continue
        ck = f"{W}/{open(f'{W}/BRANCH_START').read().strip()}"
        # the states file holds G in the data loader's layout: kx CENTRED (fftshift over axis 4, 83 modes); GX's checkpoint keeps
        # kx in FFT order (kx = 0 first). ifftshift(axis 4) gives the checkpoint's m 0-3 bit for bit (G_true at t_c and t_c + 100;
        # the G_true check below stops the job otherwise, before any checkpoint is written).
        G = np.fft.ifftshift(np.asarray(z[src], np.float32), axes=4)
        with nc.Dataset(ck, "r+") as d:
            t = float(d["time"][:])
            if abs(t - float(z[tk])) > 0.01:
                sys.exit(f"{ck}: time {t} != {tk} {float(z[tk])}")
            R = np.asarray(d["G"][:])
            if src == "G_true" and not np.array_equal(R[:, :4], G):
                sys.exit(f"{ck}: G_true differs from the checkpoint's m 0-3")
            nm = G.shape[1]
            R[:, :nm] = G
            if high == 0:
                R[:, nm:] = 0.0
            d["G"][:] = R
        with nc.Dataset(ck) as d:
            back = np.asarray(d["G"][:])
        assert np.array_equal(back, R)
        e = lambda x: float((x.astype(np.float64) ** 2).sum())
        open(mark, "w").write(
            f"restart_pilot_write.py: {ck} G replaced in place: m 0-{nm - 1} = {src} of {a.states} "
            f"(t {float(z[tk]):.6f}), m >= {nm} = {'0' if high == 0 else 'the checkpoint values'}; file time {t:.6f}\n"
            f"energy share m >= {nm}: {e(R[:, nm:]) / e(R):.4f}; sha1 of G {hashlib.sha1(R.tobytes()).hexdigest()}\n")
        print(open(mark).read().strip())


if __name__ == "__main__":
    main()
