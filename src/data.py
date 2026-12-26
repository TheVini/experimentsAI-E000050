"""Four closed-form formulas (inputs scaled to [-1, 1], target standardized with the clean training statistics) with Gaussian label noise on the TRAIN and VALIDATION targets only."""
import math

import torch

SIZES = {"train": 5000, "val": 1000, "test": 5000}

PHYS = {   # name: (input ranges, formula(torch tensors x0..))
    "gauss":   ([(-2, 2), (0.5, 2)],            lambda t, s: torch.exp(-t * t / (2 * s * s)) / (s * math.sqrt(2 * math.pi))),
    "relmom":  ([(1, 5), (0.1, 0.9)],           lambda m, v: m * v / torch.sqrt(1 - v * v)),
    "coulomb": ([(1, 5), (1, 5), (1, 5)],       lambda q1, q2, r: q1 * q2 / (r * r)),
    "planck":  ([(0.5, 5), (0.5, 3)],           lambda w, T: w ** 3 / torch.expm1(w / T)),
}


def load(task, dev="cuda", data_seed=777, noise=0.0):
    """Inputs and the clean target are a function of data_seed only. noise = standard deviation of Gaussian noise in units of the (clean, training) target standard deviation,
    added to the train and validation targets (drawn from an independent stream of the same data_seed); the test target stays clean, so test nRMSE measures how well the underlying function is recovered."""
    ranges, f = PHYS[task]
    g = torch.Generator().manual_seed(data_seed)
    n = sum(SIZES.values())
    u = torch.rand(n, len(ranges), generator=g)
    raw = [lo + (hi - lo) * u[:, j] for j, (lo, hi) in enumerate(ranges)]
    x, y = u * 2 - 1, f(*raw)
    p = torch.randperm(n, generator=g)
    i = {"train": p[:SIZES["train"]], "val": p[SIZES["train"]:SIZES["train"] + SIZES["val"]], "test": p[SIZES["train"] + SIZES["val"]:]}
    mu, sd = y[i["train"]].mean(), y[i["train"]].std()
    yc = (y - mu) / sd
    gn = torch.Generator().manual_seed(data_seed + 10_000_019)
    eps = torch.randn(n, generator=gn) * noise
    out = {}
    for k, ix in i.items():
        yt = yc[ix] + (eps[ix] if k != "test" else 0.0)
        out[k] = (x[ix].to(dev), yt.to(dev))
    return out
