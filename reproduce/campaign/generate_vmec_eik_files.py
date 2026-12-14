#!/usr/bin/env -S python3 -u
"""
W7-X GX inputs of the StellarGX campaign: flux-tube geometry (eik.nc, traced with DESC from a VMEC equilibrium) and gx.in.

One call handles one VMEC equilibrium (a base-w7x_ref_<ref>/ directory holding wout.nc and the gx.in template) and writes one run
directory per combination of
  - radial position s (10 values: 0.042 to 0.800; gx.in desired_normalized_toroidal_flux)
  - poloidal angle theta0 (1 value: 0.00; flux-tube centre, not written to gx.in)
  - toroidal angle zeta0 (2 values: 0.00, 0.63; gx.in zeta_center)
  - density gradient fprim (2 values, both species: [0.5, 0.5], [1.0, 1.0])
  - temperature gradient tprim (2 values, [ion, electron]: [1.0, 3.0], [3.0, 3.0])
  => 80 run directories per equilibrium; the 17 equilibria (refs 3, 9, 15, 17, 18, 20, 21, 23, 27, 29, 40, 42, 43, 45, 46, 48, 172,
     gen-exp4.sh) give the 1,360 runs. The geometry depends on (s, theta0, zeta0) only and is recomputed for each fprim / tprim.

Requires DESC (desc-opt) and gx_geometry (https://github.com/landreman/gx_geometry: create_eik_from_desc_given_length), numpy,
tqdm; see reproduce/campaign/README.md.
"""

import argparse
import numpy as np
import re
import itertools
import os
import configparser
import io
from tqdm import tqdm

typical_Rmajor = 1.0 * 6.0  # Since the aspect ratio used to be 6
target_length_in_meters = 2 * np.pi * typical_Rmajor * 2

# these input variables vary as below
nz = 97
sigma_Bxy = -1

ref_values = [
    3,
    9,
    15,
    17,
    18,
    20,
    21,
    23,
    27,
    29,
    40,
    42,
    43,
    45,
    46,
    48,
    172,
]

# gx.in variable desired_normalized_toroidal_flux
s_values = [
    0.042,
    0.126,
    0.211,
    0.295,
    0.379,
    0.463,
    0.547,
    0.632,
    0.716,
    0.800,
]

# flux-tube poloidal angle theta0 (not written to gx.in)
theta0_values = [
    0.00,
]

# gx.in variable zeta_center
zeta0_values = [
    0.00,
    0.63,
]

# gx.in variable fprim
fprim_values = [
    [0.5, 0.5],
    [1.0, 1.0],
]

# gx.in variable tprim
tprim_values = [
    [1.0, 3.0],
    [3.0, 3.0],
]


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Generate DESC-based eik.nc geometry and gx.in inputs for one VMEC ref,\n"
            "one run directory per (s, zeta0, fprim, tprim) combination:\n"
            "  <expname>-w7x_ref_<ref>/exp-n125-s<s>-z<zeta0>-fp<fp0>-<fp1>-tp<tp0>-<tp1>/\n"
            "The swept values are set in the lists at the top of this script."
        ),
        epilog=(
            "examples:\n"
            "  # without G snapshots, restart files every 2.0\n"
            "  %(prog)s base-w7x_ref_3 --expname exp3 --newbdry\n"
            "  # the StellarGX campaign (m<4 snapshots every 0.25, full restart every 50)\n"
            "  %(prog)s base-w7x_ref_3 --expname exp4 --newbdry --restart_interval 50 \\\n"
            "      --snapshot_interval 0.25 --snapshot_nm 4"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "base_dir",
        help="base directory holding wout.nc and the gx.in template (e.g. base-w7x_ref_3)",
    )
    parser.add_argument(
        "--newbdry",
        action="store_true",
        help=(
            "set boundary = 'fix aspect', geo_option = 'pyvmec', geo_file = 'gx.eik.nc' "
            "in gx.in (used for the StellarGX campaign); otherwise keep the template's settings"
        ),
    )
    parser.add_argument(
        "--expname",
        default="exp2",
        help="prefix of the output directories, <expname>-w7x_ref_<ref> (default: exp2)",
    )
    parser.add_argument(
        "--restart_interval",
        type=float,
        default=2.0,
        help="set [Restart] restart_interval in gx.in (default: 2.0)",
    )
    parser.add_argument(
        "--snapshot_interval",
        type=float,
        default=0.0,
        help=(
            "set [Restart] snapshot_interval in gx.in: append G (m < snapshot_nm) "
            "every this many time units (default: 0, off; needs GX with snapshot support)"
        ),
    )
    parser.add_argument(
        "--snapshot_nm",
        type=int,
        default=4,
        help="set [Restart] snapshot_nm in gx.in: Hermite moments m < this are saved (default: 4)",
    )
    args = parser.parse_args()

    # Heavy imports after parsing so --help works without the full environment
    import desc
    from gx_geometry import create_eik_from_desc_given_length

    base_dir = args.base_dir.rstrip("/")
    m = re.search(r"base-w7x_ref_(\w+)", base_dir)
    if m is None:
        raise ValueError(f"Cannot parse ref from base_dir: {base_dir}")
    ref = int(m.group(1))

    filename = f"{base_dir}/wout.nc"
    eq = desc.vmec.VMECIO.load(filename)
    # eq = rescale(eq, ("a", 1.0), verbose=True)
    L_ref = eq.compute("a")["a"]
    aspect = eq.compute("R0/a")["R0/a"]
    target_length_over_L_ref = target_length_in_meters / L_ref

    combos = list(
        itertools.product(
            s_values, theta0_values, zeta0_values, fprim_values, tprim_values
        )
    )
    for flux_tube_s, theta0, zeta0, fprim, tprim in tqdm(combos, desc=f"ref {ref}"):
        # print(ref, flux_tube_s, theta0, zeta0, tprim, fprim)

        exp_dir = (
            f"{args.expname}-w7x_ref_{ref}/"
            f"exp-n125"
            f"-s{flux_tube_s}"
            f"-z{zeta0}"
            f"-fp{fprim[0]}-{fprim[1]}"
            f"-tp{tprim[0]}-{tprim[1]}"
        )
        os.makedirs(exp_dir, exist_ok=True)
        eik_filename = f"{exp_dir}/eik.nc"
        flux_tube = create_eik_from_desc_given_length(
            eq,
            s=flux_tube_s,
            theta0=theta0,
            zeta0=zeta0,
            nz=nz,
            length=target_length_over_L_ref,
            sigma_Bxy=sigma_Bxy,
            eik_filename=eik_filename,
        )

        ## Create gx.in
        with open(os.path.join(base_dir, "gx.in")) as f:
            content = f.read()
        cfg = configparser.ConfigParser(inline_comment_prefixes=("#", ";"))
        cfg.optionxform = str   # identity — keeps case exactly
        cfg.read_string("[DEFAULT]\n" + content)
        cfg["Geometry"]["desired_normalized_toroidal_flux"] = str(flux_tube_s)
        cfg["Geometry"]["zeta_center"] = str(zeta0)
        cfg["species"]["fprim"] = str(fprim)
        cfg["species"]["tprim"] = str(tprim)
        cfg["Restart"]["restart_interval"] = str(args.restart_interval)
        cfg["Restart"]["save_for_restart"] = "true"
        if args.snapshot_interval > 0:
            cfg["Restart"]["snapshot_interval"] = str(args.snapshot_interval)
            cfg["Restart"]["snapshot_nm"] = str(args.snapshot_nm)

        if args.newbdry:
            cfg["Domain"]["boundary"] = "'fix aspect'"
            cfg["Geometry"]["geo_option"] = "'pyvmec'"
            cfg["Geometry"]["geo_file"] = "'gx.eik.nc'"

        buf = io.StringIO()
        cfg.write(buf)
        indented = "".join(
            " " + line if line and not line.startswith("[") else line
            for line in buf.getvalue().splitlines(keepends=True)
            if line.strip().upper() != "[DEFAULT]"
        )
        with open(os.path.join(exp_dir, "gx.in"), "w") as f:
            f.write(indented)

        ## Create a wout.nc symlink
        wout_link = f"{exp_dir}/wout.nc"
        if not os.path.exists(wout_link):
            os.symlink(os.path.abspath(filename), wout_link)


if __name__ == "__main__":
    main()
