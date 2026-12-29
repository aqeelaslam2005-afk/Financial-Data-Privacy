"""Hyperparameter search on validation month 5 with a seed that is never reused for reported results."""
import _boot  # noqa: F401
import itertools
from multiprocessing import Pool
import pandas as pd
from fdp import config
from fdp.experiment import World, fit

cfg = config.load()
W = None


def init():
    global W
    W = World(cfg)


def job(a):
    eps, t = a
    c = config.override(cfg, training=t)
    r = fit(W, c, "C2" if eps is None else "C3", cfg["experiment"]["tuning_seed"], eps, evaluate="val")
    return {"config": "C2" if eps is None else "C3", "eps": eps, **t, **{k: r[k] for k in ("pr_auc", "roc_auc", "recall_5fpr", "seconds")}}


if __name__ == "__main__":
    grid = [(None, dict(lr=a, batch_size=b)) for a, b in itertools.product((.1, .3, 1.0), (512, 2048))]
    grid += [(cfg["privacy"]["primary_epsilon"], dict(dp_lr=a, dp_batch_size=b, clip_norm=c))
             for a, b, c in itertools.product((.1, .3, 1.0), (1024, 4096), (.5, 1.0, 2.0))]
    with Pool(cfg["experiment"]["workers"], init) as p:
        rows = []
        for r in p.imap(job, grid):
            print(r, flush=True)
            rows.append(r)
    pd.DataFrame(rows).to_csv(config.ROOT / "results" / "tuning.csv", index=False)
