"""Further regression tests for scripts/local_indices.py.

test_regression.py checks one setting through a few sampled values. Here several settings are checked in two
ways:

  1. against results saved from the library as it was at commit 3d1e617 (fixtures/indices_checks.json): every
     neighbour, and the mean, the spread and ten values of each index;
  2. against the definitions, written out below one state at a time, without using the library: every
     neighbour and every value of the indices.

In all these cases the neighbours are clear-cut: the last neighbour and the first state left out differ in
distance by more than one part in a million. Rounding, which differs between computers, is far smaller,
so the neighbours must be the same everywhere.

When results are meant to change, save them again with:  python tests/test_indices.py
"""
import hashlib
import json
import os
import sys
import tempfile

import numpy as np
import pytest
import xarray as xr

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.append(os.path.join(HERE, "..", "scripts"))
import local_indices as li

SAVED = os.path.join(HERE, "fixtures", "indices_checks.json")
LORENZ = np.loadtxt(os.path.join(HERE, "..", "data", "datasets", "lorenz_small.txt"))[::10, 1:]   # 1,000 states, 3 variables
WEATHER = np.loadtxt(os.path.join(HERE, "fixtures", "era5_z500.txt"))                             # 1,461 days, 45 points

# name: (states, quantile, Theiler window, power l of the distance, lags)
CASES = {
    "lorenz": (LORENZ, 0.99, 0, 0, [1, 2, 3, 4]),
    "lorenz, weighted": (LORENZ, 0.98, 50, 1, [1, 5, 20]),
    "lorenz, squared weights": (LORENZ, 0.98, 7, 2, [1, 5]),
    "lorenz, threshold on a state": (LORENZ[:901], 0.99, 7, 0, [1, 2]),       # 0.99 x 900 is a whole number
    "weather": (WEATHER, 0.99, 7, 0, [1, 2, 3, 4]),
    "weather, weighted": (WEATHER, 0.98, 7, 1, [1, 2, 3, 4]),
}


def library(X, ql, theiler_len, l, lags, folder):
    """Everything the library computes for one set of states."""
    options = {"ql": ql, "theiler_len": theiler_len}
    dist, exceeds, neighbours, is_neighbour = li.compute_exceeds(X, folder, "case", **options)
    assert np.array_equal(li.create_bool_from_idx(neighbours), is_neighbour)
    li.compute_alphat(dist, is_neighbour, folder, "case", lags, l=l, **options)
    name = f"case_alphat_max{max(lags)}_{ql}_{theiler_len}_{l}.nc"
    with xr.open_dataset(os.path.join(folder, "results_case", name)) as ds:
        alphat = ds["alphat"].values
    return {"neighbours": neighbours, "alphat": alphat,
            "d1": li.compute_d1(exceeds, folder, "case", **options),
            "theta": li.compute_theta(neighbours, folder, "case", **options)}


def definition(X, ql, theiler_len, l, lags):
    """The same quantities straight from their definitions, one state at a time."""
    n = len(X)
    rank = (n - 1) * ql                           # position of the quantile among the n sorted values
    size = n - 1 - int(np.floor(rank))            # number of neighbours
    dist = np.array([np.sqrt(((X - x) ** 2).sum(axis=1)) for x in X])
    neighbours, d1, theta = [], [], []
    for i in range(n):
        d = dist[i].copy()
        d[max(0, i - theiler_len):i + theiler_len + 1] = np.inf               # itself, and states too close in time
        order = np.argsort(d)
        near, first_out = np.sort(order[:size]), order[size]
        closeness = -np.log(d[near])
        threshold = -np.log(d[first_out])
        if rank % 1:                              # the quantile lies halfway between two states
            threshold = (threshold + closeness.min()) / 2
        neighbours.append(near)
        d1.append(1 / np.mean(closeness - threshold))
        gaps = np.diff(near) - 1                  # Sueveges (2007)
        N, Nc, K = len(gaps), np.sum(gaps > 0), np.sum((1 - ql) * gaps)
        theta.append((K + N + Nc - np.sqrt((K + N + Nc) ** 2 - 8 * Nc * K)) / (2 * K))
    alphat = np.full((len(lags), n - min(lags)), np.nan)
    for k, lag in enumerate(lags):
        for i in range(n - lag):
            later = {j + lag for j in neighbours[i] if j + lag < n}           # the neighbours, `lag` steps later
            still = later & set(neighbours[i + lag])                          # those that are neighbours of the later state
            if l == 0:
                alphat[k, i] = len(still) / size
            else:
                alphat[k, i] = sum(dist[i + lag, j] ** l for j in still) / sum(dist[i + lag, j] ** l for j in later)
    return {"neighbours": np.array(neighbours), "alphat": alphat, "d1": np.array(d1), "theta": np.array(theta)}


def summary(result):
    """What is saved: a code that changes if any neighbour changes; otherwise the mean, the spread and ten values."""
    code = hashlib.sha256(result["neighbours"].astype("<i8").tobytes()).hexdigest()
    numbers = {"neighbours": code, "neighbours of each state": result["neighbours"].shape[1]}
    for name, values in (("d1", result["d1"]), ("theta", result["theta"]), *((f"alphat, row {k}", a) for k, a in enumerate(result["alphat"]))):
        values = values[np.isfinite(values)]
        numbers[name] = [values.mean(), values.std(), *values[::len(values) // 9][:10]]
    return numbers


@pytest.mark.parametrize("name", CASES)
def test_same_as_saved(name, tmp_path):
    with open(SAVED, encoding="utf-8") as f:
        saved = json.load(f)[name]
    now = summary(library(*CASES[name], str(tmp_path)))
    assert now.keys() == saved.keys()
    assert now["neighbours"] == saved["neighbours"]
    for key in list(saved)[1:]:
        np.testing.assert_allclose(now[key], saved[key], rtol=1e-6, err_msg=key)


@pytest.mark.parametrize("name", CASES)
def test_same_as_definition(name, tmp_path):
    ours, plain = library(*CASES[name], str(tmp_path)), definition(*CASES[name])
    np.testing.assert_array_equal(ours["neighbours"], plain["neighbours"])
    np.testing.assert_allclose(ours["d1"], plain["d1"], rtol=1e-6)
    np.testing.assert_allclose(ours["theta"], plain["theta"], rtol=1e-6)
    unweighted = CASES[name][3] == 0              # then the index is a count divided by a count: no rounding at all
    np.testing.assert_allclose(ours["alphat"], plain["alphat"], rtol=0 if unweighted else 1e-6)


def test_distances_in_parts(tmp_path):
    """With n_jobs > 1 the distances are computed in separate parts. That must not change the neighbours."""
    whole = li.compute_exceeds(WEATHER, str(tmp_path), "whole", theiler_len=7)
    parts = li.compute_exceeds(WEATHER, str(tmp_path), "parts", theiler_len=7, n_jobs=3)
    np.testing.assert_array_equal(parts[2], whole[2])
    np.testing.assert_allclose(parts[1], whole[1], rtol=1e-6)


@pytest.mark.xfail(raises=IndexError, strict=True, reason="known limit: exact ties at the threshold stop the library")
def test_exact_ties(tmp_path):
    """States on a coarse lattice, so that many are exactly equally far. Measured or simulated data hardly ever do this."""
    X = np.random.RandomState(1).randint(0, 6, (400, 4)).astype(float)
    neighbours = li.compute_exceeds(X, str(tmp_path), "case", ql=0.95)[2]
    assert neighbours.shape == (400, 20)


if __name__ == "__main__":
    checks = {}
    for case, settings in CASES.items():
        with tempfile.TemporaryDirectory() as folder:
            checks[case] = summary(library(*settings, folder))
    with open(SAVED, "w", encoding="utf-8") as f:
        json.dump(checks, f, indent=1)
        f.write("\n")
