"""Sans-serif style of the paper figures.

Linux Biolinum, the sans-serif companion of the ACM template's Libertine body font, for text and math (mathtext). The
font files (LinBiolinum_R.otf, _RB, _RI, _RBO) are looked up in this order:
  1. the directory in the environment variable BIOLINUM_DIR,
  2. the TeX installation, through `kpsewhich LinBiolinum_R.otf` (TeX Live ships them in
     texmf-dist/fonts/opentype/public/libertine),
  3. a font matplotlib already knows as "Linux Biolinum O" (for example installed system-wide).
If none is found, apply() warns and falls back to matplotlib's default sans-serif (DejaVu Sans); the figures then differ
from the paper's in the typeface and slightly in text extents.
PDF fonts are embedded as Type 3 (matplotlib cannot embed the OpenType/CFF font as Type 42).
Call apply() after a script's own rcParams.update so it replaces "font.family": "serif".
"""
import os
import shutil
import subprocess
import warnings

import matplotlib as mpl
from matplotlib import font_manager as fm

FILES = ("LinBiolinum_R.otf", "LinBiolinum_RB.otf", "LinBiolinum_RI.otf", "LinBiolinum_RBO.otf")


def font_dir():
    """Directory holding the Biolinum OTF files, or None."""
    d = os.environ.get("BIOLINUM_DIR")
    if d:
        if os.path.isfile(os.path.join(d, FILES[0])):
            return d
        warnings.warn(f"BIOLINUM_DIR={d} has no {FILES[0]}")
        return None
    if shutil.which("kpsewhich"):
        try:
            p = subprocess.run(["kpsewhich", FILES[0]], capture_output=True, text=True, timeout=60).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            p = ""
        if p and os.path.isfile(p):
            return os.path.dirname(p)
    return None


def apply():
    """Set the rcParams; returns the font family name used."""
    d = font_dir()
    name = None
    if d is not None:
        for f in FILES:
            if os.path.isfile(os.path.join(d, f)):
                fm.fontManager.addfont(os.path.join(d, f))
        name = fm.FontProperties(fname=os.path.join(d, FILES[0])).get_name()
    elif any(f.name == "Linux Biolinum O" for f in fm.fontManager.ttflist):
        name = "Linux Biolinum O"
    if name is None:
        warnings.warn("Linux Biolinum not found (set BIOLINUM_DIR to the directory of LinBiolinum_R.otf); "
                      "falling back to matplotlib's default sans-serif")
        mpl.rcParams.update({"font.family": "sans-serif", "mathtext.fontset": "dejavusans", "pdf.fonttype": 3})
        return mpl.rcParams["font.sans-serif"][0]
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [name, "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": name,
        "mathtext.sf": name,
        "mathtext.it": f"{name}:italic",
        "mathtext.bf": f"{name}:bold",
        "pdf.fonttype": 3,
    })
    return name
