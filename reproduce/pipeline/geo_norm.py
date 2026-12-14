"""Write the geometry z-scoring statistics a trained model saw (distdataset.attach_geo_conditioning over ITS data module's
runs; stored nowhere by training) as a small yaml, so any other data module can reproduce the model's geometry vectors for
any run through GXDataModule(geo_norm=<yaml>) (held-out / campaign runs outside the training set). The 12 features of
paper Table tab:conditioning, standardized by the training mean and std.

  python -m reproduce.pipeline.geo_norm <run dir with config.yaml> <out.yaml>
  e.g. a run whose config.yaml holds the data section of config/data-C3-XL.yaml (1167 runs) -> config/geo_norm/aes-C3.yaml,
       the statistics every d512 model uses (shipped in reproduce/configs/geo_norm/aes-C3.yaml)

Runs from the work directory ($STELLARGX_WORK): relative paths (the arguments, data_manifests/..., config/...) resolve there.
"""
import os
import sys

import numpy as np
import yaml

from reproduce.paths import chdir_work
from stellargx.distdataset import geo_norm_of
from stellargx.gx_vit import GXDataModule

chdir_work()
run_dir, out = sys.argv[1], sys.argv[2]
dc = dict(yaml.safe_load(open(os.path.join(run_dir, "config.yaml")))["data"])
dc.update(use_ddstore=False, num_workers=0)
dm = GXDataModule(**dc)
dm.prepare_data()
dm.setup("fit")
g = geo_norm_of(dm.train_ds.dataset.meta_list)
doc = {"source": os.path.normpath(run_dir), "n_runs": len(g["runs"]), "names": g["names"],
       "mean": [float(x) for x in g["mean"]], "std": [float(x) for x in g["std"]], "runs": g["runs"]}
os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
with open(out, "w") as f:
    f.write("# geometry z-scoring statistics of the data module of %s (%d runs): meta['geo'] = (geo_raw - mean) / std\n"
            "# written by reproduce/pipeline/geo_norm.py; use as data.geo_norm in a preset\n" % (doc["source"], doc["n_runs"]))
    yaml.safe_dump(doc, f, sort_keys=False, default_flow_style=None)
print(f"wrote {out}: {doc['n_runs']} runs; mean {np.round(g['mean'], 4).tolist()}; std {np.round(g['std'], 4).tolist()}")
