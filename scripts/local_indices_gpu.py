"""The neighbours and the time-lagged recurrence of local_indices.py,
on a GPU.

The steps are those of local_indices_blocks.py: the distances from a block of
states to all states, the closest states, and then the index, counted from the
lists of neighbours. PyTorch does the work, in double precision, on the GPU if
there is one.

Each function stands in for the one with the same name in
local_indices_blocks.py and gives the same numbers (tests/test_indices.py).
"""
import numpy as np
import torch

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def compute_exceeds(X, ql=0.99, theiler_len=0, n_ref=None, block=8000):
    """
    Neighbours of every state, and by how much each one exceeds the threshold.
    Returns exceeds and exceeds_idx, both of shape (states, neighbours).

    With n_ref, only the first n_ref states can be neighbours. States added
    later then leave the neighbours of the earlier ones as they are.
    """
    X = torch.as_tensor(X, dtype=torch.float64, device=DEVICE)
    ref = X[:n_ref]
    rank = (len(ref) - 1) * ql
    n_neigh = len(ref) - 1 - int(np.floor(rank))
    time = torch.arange(len(X), device=DEVICE)
    squares = (X**2).sum(dim=1)
    exceeds, exceeds_idx = [], []

    for rows in time.split(block):
        # squared distances from the states of this block to the others
        dist = squares[rows, None] + squares[:n_ref] - 2 * X[rows] @ ref.T
        dist = dist.clamp(min=0)

        # Theiler window: the state itself and the states too close in time
        # are not neighbours
        dist[(time[:n_ref] - rows[:, None]).abs() <= theiler_len] = torch.inf

        # the closest states, and the first one left out
        near, idx = dist.topk(n_neigh + 1, largest=False)

        # states exactly equally far there: the earlier ones are taken
        tied = near[:, -1] == near[:, -2]
        if tied.any():
            idx[tied] = dist[tied].argsort(stable=True)[:, :n_neigh + 1]

        # threshold: the quantile of -log(distance), as in local_indices.py
        near = -0.5 * torch.log(near)
        q = near[:, -1:]
        if rank % 1:
            q = (q + near[:, -2:-1]) / 2

        idx, order = idx[:, :n_neigh].sort()
        exceeds.append((near[:, :n_neigh] - q).gather(1, order))
        exceeds_idx.append(idx)

    exceeds, exceeds_idx = torch.cat(exceeds), torch.cat(exceeds_idx)
    return exceeds.cpu().numpy(), exceeds_idx.cpu().numpy()


def compute_alphat(exceeds_idx, time_lag):
    """
    The time-lagged recurrence without distance weights (l = 0),
    of shape (lags, states). The last `lag` states have no value (NaN).
    """
    idx = torch.as_tensor(exceeds_idx, device=DEVICE)
    n_samples, n_neigh = idx.shape
    alphat = np.full((len(time_lag), n_samples), np.nan)
    is_neigh = torch.zeros((n_samples, n_samples + max(time_lag)),
                           dtype=torch.bool, device=DEVICE)
    is_neigh.scatter_(1, idx, True)

    for k, lag in enumerate(time_lag):
        # the neighbours moved forward by the lag: how many are neighbours
        # of the state that much later?
        still = is_neigh[lag:].gather(1, idx[:-lag] + lag).sum(dim=1)
        alphat[k, :-lag] = still.cpu().numpy() / n_neigh

    return alphat
