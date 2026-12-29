import copy
import pathlib
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]


def load(path=None):
    with open(path or ROOT / "config" / "default.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def override(cfg, **sections):
    """Return a copy with nested keys replaced, e.g. override(cfg, partition={'dirichlet_alpha': 0.1})."""
    out = copy.deepcopy(cfg)
    for k, v in sections.items():
        if isinstance(v, dict):
            out[k].update(v)
        else:
            out[k] = v
    return out


BANKS = ["bank_a", "bank_b", "bank_c", "bank_d", "bank_e", "bank_f", "bank_g", "bank_h", "bank_i", "bank_j"]
