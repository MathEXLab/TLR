"""The neighbours and the time-lagged recurrence of local_indices.py, for long records.

local_indices.py keeps the distance between every pair of states in one table. The table grows with the
square of the record: one system of 31,687 states (87 years of days) needs 24 GB. Here the states are taken
in blocks. The distances from one block to all states are computed, the neighbours are picked with the same
formulas, and the distances are dropped. The index is then counted from the lists of neighbours.

Each function stands in for the one with the same name in local_indices.py and gives the same numbers
(tests/test_indices.py). Nothing is written to files. compute_d1 and compute_theta of local_indices.py
take the results as they are.
"""
import sys

import numpy as np
import sklearn.metrics.pairwise as skmp


def compute_exceeds(X, ql=0.99, theiler_len=0, block=500):
    """
    The neighbours of every state, and by how much each one exceeds the threshold.
    Returns exceeds and exceeds_idx, both of shape (states, neighbours).
    """
    n_samples = X.shape[0]
    n_neigh = n_samples - 1 - int(np.floor((n_samples - 1) * ql))
    exceeds = np.empty((n_samples, n_neigh))
    exceeds_idx = np.empty((n_samples, n_neigh), dtype=np.int64)

    for start in range(0, n_samples, block):
        rows = np.arange(start, min(start + block, n_samples))
        dist = skmp.pairwise_distances(X[rows], X)

        # Theiler window: the state itself and the states too close in time are not neighbours
        for shift in range(-theiler_len, theiler_len + 1):
            inside = rows[(rows + shift >= 0) & (rows + shift < n_samples)]
            dist[inside - start, inside + shift] = sys.float_info.max

        # neighbours: the states above the quantile of -log(distance)
        dist_log = -np.log(dist)
        q = np.quantile(dist_log, ql, axis=1, method='midpoint')[:, None]
        is_neigh = dist_log > q

        # states exactly equally far at the threshold: the earlier ones are taken
        for i in np.flatnonzero(is_neigh.sum(axis=1) != n_neigh):
            is_neigh[i] = False
            is_neigh[i, np.argsort(dist[i], kind='stable')[:n_neigh]] = True

        exceeds_idx[rows] = np.nonzero(is_neigh)[1].reshape(len(rows), n_neigh)
        exceeds[rows] = np.take_along_axis(dist_log, exceeds_idx[rows], axis=1) - q

    return exceeds, exceeds_idx


def compute_alphat(exceeds_idx, time_lag, block=500):
    """
    The time-lagged recurrence without distance weights (l = 0), of shape (lags, states).
    For each state: the share of its neighbours that, moved forward by the lag, are neighbours of the state
    that much later. The last `lag` states have no value (NaN).
    """
    n_samples, n_neigh = exceeds_idx.shape
    alphat = np.full((len(time_lag), n_samples), np.nan)

    for k, lag in enumerate(time_lag):
        for start in range(0, n_samples - lag, block):
            rows = np.arange(start, min(start + block, n_samples - lag))
            line = np.arange(len(rows))[:, None]
            is_neigh_later = np.zeros((len(rows), n_samples + lag), dtype=bool)
            is_neigh_later[line, exceeds_idx[rows + lag]] = True
            alphat[k, rows] = is_neigh_later[line, exceeds_idx[rows] + lag].sum(axis=1) / n_neigh

    return alphat
