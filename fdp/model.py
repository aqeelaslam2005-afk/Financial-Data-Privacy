import numpy as np
import torch
from torch import nn


def build(d, hidden, seed):
    torch.manual_seed(seed)
    layers, prev = [], d
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.ReLU()]
        prev = h
    return nn.Sequential(*layers, nn.Linear(prev, 1))


def get_vec(m):
    return torch.cat([p.detach().reshape(-1) for p in m.parameters()]).double().numpy().copy()


def set_vec(m, v):
    i = 0
    with torch.no_grad():
        for p in m.parameters():
            n = p.numel()
            p.copy_(torch.from_numpy(np.asarray(v[i:i + n], dtype=np.float32)).view_as(p))
            i += n


def scores(m, X):
    with torch.no_grad():
        return m(torch.from_numpy(X)).squeeze(1).double().numpy()


def losses(m, X, y):
    z = scores(m, X)
    return np.logaddexp(0, -(2 * y - 1) * z)
