"""Further regression tests for scripts/local_indices.py, local_indices_blocks.py and local_indices_gpu.py.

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
import local_indices_blocks as lb

SAVED = os.path.join(HERE, "fixtures", "indices_checks.json")
LORENZ = np.loadtxt(os.path.join(HERE, "..", "data", "datasets", "lorenz_small.txt"))[::10, 1:]   # 1,000 states, 3 variables
WEATHER = np.loadtxt(os.path.join(HERE, "fixtures", "era5_z500.txt"))                             # 1,461 days, 45 points

# How far an exceedance may move by rounding. It is a difference of two logarithms, about 0.1 as a rule but as
# small as 2e-6 here, so the limit is absolute. Changing the way the distances are computed moves it by 2e-11.
ROUNDING = 1e-9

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


def in_blocks(X, ql, theiler_len, l, lags, folder, module=lb):
    """The same from local_indices_blocks.py. It has no distance weights, so the index is left out where l is not 0."""
    options = {"ql": ql, "theiler_len": theiler_len}
    exceeds, neighbours = module.compute_exceeds(X, **options)
    result = {"neighbours": neighbours, "d1": li.compute_d1(exceeds, folder, "case", **options),
              "theta": li.compute_theta(neighbours, folder, "case", **options)}
    if l == 0:
        result["alphat"] = module.compute_alphat(neighbours, lags)[:, :len(X) - min(lags)]
    return result


def gpu():
    """local_indices_gpu.py, which uses the CPU where there is no GPU. The test is skipped without PyTorch."""
    return pytest.importorskip("local_indices_gpu", exc_type=ImportError)


def on_gpu(*case):
    """The same from local_indices_gpu.py."""
    return in_blocks(*case, module=gpu())


def definition(X, ql, theiler_len, l, lags, n_ref=None):
    """The same quantities straight from their definitions, one state at a time."""
    n, n_ref = len(X), n_ref or len(X)            # neighbours are searched among the first n_ref states
    rank = (n_ref - 1) * ql                       # position of the quantile among the n_ref sorted values
    size = n_ref - 1 - int(np.floor(rank))        # number of neighbours
    dist = np.array([np.sqrt(((X[:n_ref] - x) ** 2).sum(axis=1)) for x in X])
    neighbours, d1, theta = [], [], []
    for i in range(n):
        d = dist[i].copy()
        d[max(0, i - theiler_len):i + theiler_len + 1] = np.inf               # itself, and states too close in time
        order = np.argsort(d, kind="stable")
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
    for name, values in (("d1", result["d1"]), ("theta", result["theta"]), *((f"alphat, row {k}", a) for k, a in enumerate(result.get("alphat", [])))):
        values = values[np.isfinite(values)]
        numbers[name] = [values.mean(), values.std(), *values[::len(values) // 9][:10]]
    return numbers


@pytest.mark.parametrize("version", [library, in_blocks, on_gpu])
@pytest.mark.parametrize("name", CASES)
def test_same_as_saved(name, version, tmp_path):
    with open(SAVED, encoding="utf-8") as f:
        saved = json.load(f)[name]
    now = summary(version(*CASES[name], str(tmp_path)))
    assert now.pop("neighbours") == saved["neighbours"]
    for key in now:
        np.testing.assert_allclose(now[key], saved[key], rtol=1e-6, err_msg=key)


@pytest.mark.parametrize("version", [library, in_blocks, on_gpu])
@pytest.mark.parametrize("name", CASES)
def test_same_as_definition(name, version, tmp_path):
    ours, plain = version(*CASES[name], str(tmp_path)), definition(*CASES[name])
    np.testing.assert_array_equal(ours["neighbours"], plain["neighbours"])
    np.testing.assert_allclose(ours["d1"], plain["d1"], rtol=1e-6)
    np.testing.assert_allclose(ours["theta"], plain["theta"], rtol=1e-6)
    if "alphat" in ours:
        unweighted = CASES[name][3] == 0          # then the index is a count divided by a count: no rounding at all
        np.testing.assert_allclose(ours["alphat"], plain["alphat"], rtol=0 if unweighted else 1e-6)


def test_distances_in_parts(tmp_path):
    """With n_jobs > 1 the distances are computed in separate parts. That must not change the neighbours."""
    whole = li.compute_exceeds(WEATHER, str(tmp_path), "whole", theiler_len=7)
    parts = li.compute_exceeds(WEATHER, str(tmp_path), "parts", theiler_len=7, n_jobs=3)
    np.testing.assert_array_equal(parts[2], whole[2])
    np.testing.assert_allclose(parts[1], whole[1], rtol=0, atol=ROUNDING)


@pytest.mark.parametrize("block", [1, 7, 5000])
def test_block_size_does_not_matter(block):
    exceeds, neighbours = lb.compute_exceeds(WEATHER, theiler_len=7)
    other = lb.compute_exceeds(WEATHER, theiler_len=7, block=block)
    np.testing.assert_array_equal(other[1], neighbours)
    np.testing.assert_allclose(other[0], exceeds, rtol=0, atol=ROUNDING)
    np.testing.assert_array_equal(lb.compute_alphat(neighbours, [1, 4], block=block), lb.compute_alphat(neighbours, [1, 4]))


@pytest.mark.parametrize("block", [7, 5000])
def test_blocks_on_gpu(block):
    """Whatever the size of the blocks, and with each exceedance next to its own neighbour."""
    exceeds, neighbours = lb.compute_exceeds(WEATHER, theiler_len=7)
    other = gpu().compute_exceeds(WEATHER, theiler_len=7, block=block)
    np.testing.assert_array_equal(other[1], neighbours)
    np.testing.assert_allclose(other[0], exceeds, rtol=0, atol=ROUNDING)


def test_fixed_reference(tmp_path):
    """Neighbours from the first 1,000 days only. The later days then change nothing for the earlier ones, so the
    first 1,000 days have the results that the library gives for them alone."""
    lags = [1, 2, 3, 4]
    neighbours = gpu().compute_exceeds(WEATHER, theiler_len=7, n_ref=1000, block=300)[1]
    alphat = gpu().compute_alphat(neighbours, lags)
    plain, alone = definition(WEATHER, 0.99, 7, 0, lags, n_ref=1000), library(WEATHER[:1000], 0.99, 7, 0, lags, str(tmp_path))
    np.testing.assert_array_equal(neighbours, plain["neighbours"])
    np.testing.assert_array_equal(alphat[:, :-1], plain["alphat"])
    np.testing.assert_array_equal(neighbours[:1000], alone["neighbours"])
    for k, lag in enumerate(lags):
        np.testing.assert_array_equal(alphat[k, :1000 - lag], alone["alphat"][k, :1000 - lag])


# States on a coarse lattice, so that many are exactly equally far. Measured or simulated data hardly ever do this.
LATTICE = np.random.RandomState(1).randint(0, 6, (400, 4)).astype(float)


@pytest.mark.xfail(raises=IndexError, strict=True, reason="known limit: exact ties at the threshold stop local_indices.py")
def test_exact_ties(tmp_path):
    assert li.compute_exceeds(LATTICE, str(tmp_path), "case", ql=0.95)[2].shape == (400, 20)


@pytest.mark.filterwarnings("ignore:divide by zero")
@pytest.mark.parametrize("module", [lambda: lb, gpu], ids=["blocks", "gpu"])
def test_exact_ties_in_blocks(module):
    """Of states equally far at the threshold, the earlier ones are taken, so every state has the same number of neighbours."""
    neighbours = module().compute_exceeds(LATTICE, ql=0.95)[1]
    np.testing.assert_array_equal(neighbours, definition(LATTICE, 0.95, 0, 0, [1])["neighbours"])


if __name__ == "__main__":
    checks = {}
    for case, settings in CASES.items():
        with tempfile.TemporaryDirectory() as folder:
            checks[case] = summary(library(*settings, folder))
    with open(SAVED, "w", encoding="utf-8") as f:
        json.dump(checks, f, indent=1)
        f.write("\n")
