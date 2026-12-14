"""Draw the paper's data figures with the settings of the submitted paper.

usage: python -m reproduce.figures.paper_figures [--out-dir <dir>] [name ...]     (default $STELLARGX_WORK/fig, all)

Each figure script is run with its default inputs in the work directory (see its docstring for the producers) and the
environment settings recorded for the paper:
  stellarator-fieldline    fig_stellarator_only.py   (no data)
  stages-fig1h             fig_stages.py             HEIGHT=1.253
  data-overview-col-short  fig_data_overview_col.py
  state-shares-short       fig_state_shares.py       FIGH=1.0
  rollout-short            fig_rollout2.py           GH=0.46 GL=0.06 GR=0.995 FIGH=2.2 WR=2.6,1.3,0.85
  flux-memory              fig_flux_memory_species.py
  cost                     fig_cost.py               (constants; add --recompute by hand to check the GX shares)
  scaling-row              fig_scaling_row.py
Figs. 3 (HNODE window) and 4 (pipeline) are TikZ drawings in the paper source (no data).
"""
import argparse
import os
import subprocess
import sys

from reproduce import paths

FIGS = {
    "stellarator-fieldline": ("fig_stellarator_only", {}),
    "stages-fig1h": ("fig_stages", {"HEIGHT": "1.253"}),
    "data-overview-col-short": ("fig_data_overview_col", {}),
    "state-shares-short": ("fig_state_shares", {"FIGH": "1.0"}),
    "rollout-short": ("fig_rollout2", {"GH": "0.46", "GL": "0.06", "GR": "0.995", "FIGH": "2.2", "WR": "2.6,1.3,0.85"}),
    "flux-memory": ("fig_flux_memory_species", {}),
    "cost": ("fig_cost", {}),
    "scaling-row": ("fig_scaling_row", {}),
}
# environment variables the figure scripts read; cleared so a stray setting does not change a figure
KNOWN = {"HEIGHT", "SHORT", "BOUNDS", "STARTS", "LOG", "GREY", "GUIDES", "FIGH", "FIGW", "WR", "GH", "GL", "GR"}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", default=list(FIGS), help="figures to draw (default all)")
    ap.add_argument("--out-dir", default=str(paths.work("fig")))
    ap.add_argument("--png", action="store_true", help="also write a PNG (matplotlib default resolution) next to each PDF")
    a = ap.parse_args()
    bad = set(a.names) - set(FIGS)
    if bad:
        ap.error(f"unknown figure(s) {sorted(bad)}; known: {', '.join(FIGS)}")
    for name in a.names:
        mod, env = FIGS[name]
        e = {k: v for k, v in os.environ.items() if k not in KNOWN}
        e.update(env)
        for ext in ("pdf", "png") if a.png else ("pdf",):
            out = os.path.join(a.out_dir, f"{name}.{ext}")
            print(f"== {name}.{ext}: {' '.join(f'{k}={v}' for k, v in env.items())} python -m reproduce.figures.{mod}", flush=True)
            subprocess.run([sys.executable, "-m", f"reproduce.figures.{mod}", "--out", out], env=e, check=True,
                           cwd=paths.REPO)
