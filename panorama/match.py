"""Feature matching: nearest neighbour in descriptor space with Lowe's ratio test."""
import numpy as np


def match_ratio(da, db, ratio=0.75, chunk=2048):
    """Match each descriptor of `da` to its nearest neighbour in `db`.

    ratio=None : plain nearest neighbour (ratio test off)
    otherwise  : keep the match only if d1 < ratio * d2 (Lowe 2004, Sec. 7.1)
    Returns (K, 2) int index pairs (i into da, j into db) and the (K,) distances d1.
    Squared distances use |a|^2 + |b|^2 - 2 a.b, computed in chunks to bound memory.
    """
    da = np.asarray(da, np.float32)
    db = np.asarray(db, np.float32)
    if len(da) == 0 or len(db) < 2:
        return np.zeros((0, 2), int), np.zeros(0)
    nb = (db * db).sum(1)
    pairs, dists = [], []
    for s in range(0, len(da), chunk):
        a = da[s:s + chunk]
        d2 = (a * a).sum(1)[:, None] + nb[None] - 2.0 * a @ db.T
        np.maximum(d2, 0, out=d2)
        two = np.argpartition(d2, 1, axis=1)[:, :2]
        r = np.arange(len(a))
        v0, v1 = d2[r, two[:, 0]], d2[r, two[:, 1]]
        swap = v1 < v0
        best = np.where(swap, two[:, 1], two[:, 0])
        d1 = np.sqrt(np.minimum(v0, v1))
        dn = np.sqrt(np.maximum(v0, v1))
        keep = np.ones(len(a), bool) if ratio is None else d1 < ratio * dn
        pairs.append(np.stack([r[keep] + s, best[keep]], 1))
        dists.append(d1[keep])
    return np.concatenate(pairs), np.concatenate(dists)
