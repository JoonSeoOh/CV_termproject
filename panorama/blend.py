"""α-map blending of warped frames.

Frames are added one at a time in sweep order. Between the composite so far (I1) and the new
frame (I2), the overlap is split row by row at its middle column, and

    out = α I1 + (1 - α) I2   inside the overlap,

with α falling linearly from 1 to 0 across a band of `band` pixels centred at that middle.
  band = 0       : hard seam, each pixel from one frame only
  band = "whole" : α = 0.5 over the whole overlap (the averaging of lecture 7, slide 36)
  band = "feather": α falls linearly across the whole overlap of each row
"""
import numpy as np


def _row_extent(mask):
    """First and last True column of each row (-1 where the row is empty)."""
    any_ = mask.any(1)
    first = np.where(any_, mask.argmax(1), -1)
    last = np.where(any_, mask.shape[1] - 1 - mask[:, ::-1].argmax(1), -1)
    return first, last


def alpha_map(mask1, mask2, band, left_is_1=True):
    """α for I1 on the overlap of mask1 and mask2 (1 where only I1, 0 where only I2)."""
    Hh, W = mask1.shape
    ov = mask1 & mask2
    alpha = mask1.astype(np.float64)
    first, last = _row_extent(ov)
    cols = np.arange(W)[None, :].astype(np.float64)
    f, l = first[:, None].astype(np.float64), last[:, None].astype(np.float64)
    mid = 0.5 * (f + l)
    if band == "whole":
        a = np.full((Hh, W), 0.5)
    elif band == "feather":
        a = np.clip((l - cols) / np.maximum(l - f, 1.0), 0, 1)
    elif band == 0:
        a = (cols < mid).astype(np.float64)
    else:
        a = np.clip(0.5 - (cols - mid) / float(band), 0, 1)
    if not left_is_1:
        a = 1.0 - a
    alpha[ov] = a[ov]
    return alpha


def blend_pair(I1, m1, I2, m2, band):
    """Blend composite (I1, m1) with a new frame (I2, m2). Returns (image, mask, alpha)."""
    ov = m1 & m2
    if ov.any():
        c1 = np.nonzero(m1 & ~m2)[1].mean() if (m1 & ~m2).any() else 0.0
        c2 = np.nonzero(m2 & ~m1)[1].mean() if (m2 & ~m1).any() else 1.0
        left_is_1 = c1 <= c2
    else:
        left_is_1 = True
    a = alpha_map(m1, m2, band, left_is_1)
    a = np.where(m2, a, 1.0)
    a = np.where(m1, a, 0.0)
    out = a[..., None] * I1 + (1 - a[..., None]) * I2
    return out.astype(np.float32), m1 | m2, a


def blend_all(warped, masks, band=50, order=None):
    """Blend all warped frames in `order` (default: index order, i.e. the sweep)."""
    order = range(len(warped)) if order is None else order
    order = list(order)
    out, m = warped[order[0]].copy(), masks[order[0]].copy()
    alphas = []
    for i in order[1:]:
        out, m, a = blend_pair(out, m, warped[i], masks[i], band)
        alphas.append(a)
    return out, m, alphas
