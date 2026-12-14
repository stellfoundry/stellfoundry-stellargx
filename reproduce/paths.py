"""Locations used by the paper-reproduction scripts.

Two roots, both from environment variables:

  STELLARGX_WORK     the work directory. Every script runs with this as its working directory and reads / writes the
                     same relative layout the experiments used:
                       config/          experiment configuration (copied from reproduce/configs by init_work.py)
                       logs/gx-vit/     autoencoder training runs          latent_probe/   encoded latent series
                       latent_step/     PCA states and stepper checkpoints long_rollout/   GX truths and rollouts
                       logs/eval/, docs/  score tables written by the analysis scripts
                       level-head/      per-run diagnostics, level fits and the level-head rollouts
                       figdata/         figure inputs written by the analysis scripts
                     Default: the current directory.
  STELLARGX_GX_DATA  the GX campaign directory: exp4-<reference>/<run>/ run directories with gx.in, eik.nc,
                     gx.out.nc.Time_*.nc and gx.gdist.nc.Time_*.nc, and exp4-stages.csv (pipeline/analyze_stages.py).
                     Required by scripts that read GX output.

No result files ship with the repository; the work directory starts from configuration only (init_work.py).
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "reproduce" / "configs"


def _work():
    return Path(os.environ.get("STELLARGX_WORK", ".")).resolve()


def _gx_data():
    v = os.environ.get("STELLARGX_GX_DATA")
    if not v:
        raise SystemExit("STELLARGX_GX_DATA is not set: point it at the GX campaign directory (exp4-*/ run directories, exp4-stages.csv)")
    return Path(v).resolve()


def work(*parts):
    """Path inside the work directory (STELLARGX_WORK, default the current directory)."""
    return _work().joinpath(*parts)


def gx_data(*parts):
    """Path inside the GX campaign directory (STELLARGX_GX_DATA)."""
    return _gx_data().joinpath(*parts)


def stages_csv():
    """exp4-stages.csv: per-run stage boundaries and classes (pipeline/analyze_stages.py)."""
    return gx_data("exp4-stages.csv")


def chdir_work():
    """Run from the work directory, as the experiments did (relative paths such as long_rollout/... resolve there)."""
    os.chdir(_work())
    return _work()
