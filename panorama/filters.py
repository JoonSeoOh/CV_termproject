"""Low-level image operations written in NumPy.

The course rules allow libraries only for I/O, color conversion, drawing and numpy.linalg, so
blurring, differentiation and resampling are implemented here instead of calling OpenCV.

Coordinate convention used everywhere in this project: pixel centres sit at integer coordinates,
x is the column and y is the row.
"""
import numpy as np
import cv2


def load_gray(path):
    """Read an image file and return (color uint8 BGR, gray float64 in [0, 1])."""
    color = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if color is None:
        raise FileNotFoundError(path)
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY).astype(np.float64) / 255.0
    return color, gray


def to_gray(img):
    """uint8 BGR or gray -> float64 gray in [0, 1]."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    img = img.astype(np.float64)
    return img / 255.0 if img.max() > 1.5 else img


def gaussian_kernel(sigma):
    """1-D Gaussian, radius ceil(3 sigma), summing to 1."""
    r = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def convolve1d(img, kernel, axis):
    """Correlate a 2-D image with a 1-D kernel along `axis`, reflecting at the borders."""
    r = len(kernel) // 2
    pad = [(0, 0), (0, 0)]
    pad[axis] = (r, r)
    p = np.pad(img, pad, mode="reflect")
    out = np.zeros_like(img, dtype=np.float64)
    n = img.shape[axis]
    for i, w in enumerate(kernel):
        if w == 0.0:
            continue
        sl = [slice(None), slice(None)]
        sl[axis] = slice(i, i + n)
        out += w * p[tuple(sl)]
    return out


def gaussian_blur(img, sigma):
    """Separable Gaussian blur."""
    if sigma <= 0:
        return img.astype(np.float64, copy=True)
    k = gaussian_kernel(sigma)
    return convolve1d(convolve1d(img, k, 0), k, 1)


def sobel(img):
    """Sobel derivatives (gx, gy), separable [1 2 1] x [-1 0 1] / 8."""
    smooth = np.array([1.0, 2.0, 1.0]) / 4.0
    diff = np.array([-1.0, 0.0, 1.0]) / 2.0
    gx = convolve1d(convolve1d(img, smooth, 0), diff, 1)
    gy = convolve1d(convolve1d(img, smooth, 1), diff, 0)
    return gx, gy


def central_diff(img):
    """Central differences (gx, gy) with replicated borders, as in Lowe's descriptor."""
    p = np.pad(img, 1, mode="edge")
    gx = 0.5 * (p[1:-1, 2:] - p[1:-1, :-2])
    gy = 0.5 * (p[2:, 1:-1] - p[:-2, 1:-1])
    return gx, gy


def max_filter(img, radius):
    """Maximum over a (2r+1) x (2r+1) window, separable."""
    out = img
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (radius, radius)
        p = np.pad(out, pad, mode="constant", constant_values=-np.inf)
        n = out.shape[axis]
        m = np.full_like(out, -np.inf)
        for i in range(2 * radius + 1):
            sl = [slice(None), slice(None)]
            sl[axis] = slice(i, i + n)
            m = np.maximum(m, p[tuple(sl)])
        out = m
    return out


def downsample2(img):
    """Keep every second pixel. Pixel (x, y) of the result is pixel (2x, 2y) of the input."""
    return img[::2, ::2].copy()


def upsample2(img):
    """Double the size with bilinear interpolation. Pixel (x, y) of the input lands on (2x, 2y)."""
    h, w = img.shape
    out = np.zeros((2 * h - 1, 2 * w - 1), dtype=np.float64)
    out[::2, ::2] = img
    out[1::2, ::2] = 0.5 * (img[:-1] + img[1:])
    out[::2, 1::2] = 0.5 * (img[:, :-1] + img[:, 1:])
    out[1::2, 1::2] = 0.25 * (img[:-1, :-1] + img[1:, :-1] + img[:-1, 1:] + img[1:, 1:])
    return out


def sample_bilinear(img, x, y, fill=0.0, half_pixel=True):
    """Bilinear sample of a 2-D (or H x W x C) image at float coordinates; outside -> fill.
    half_pixel=False: the first (buggy) version, valid only on [0, w-1] (AI error #2, extras)."""
    h, w = img.shape[:2]
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    # a pixel covers [-0.5, +0.5] around its centre: within half a pixel of the outer centres the
    # value is the edge pixel's (clamped), so the valid area matches nearest sampling and footprint()
    inside = (x >= -0.5) & (x < w - 0.5) & (y >= -0.5) & (y < h - 0.5)
    if not half_pixel:
        inside = (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    xc = np.clip(x, 0, w - 1)
    yc = np.clip(y, 0, h - 1)
    x0 = np.minimum(np.floor(xc).astype(np.int64), w - 2)
    y0 = np.minimum(np.floor(yc).astype(np.int64), h - 2)
    fx = xc - x0
    fy = yc - y0
    if img.ndim == 3:
        fx = fx[..., None]
        fy = fy[..., None]
    v = ((1 - fx) * (1 - fy) * img[y0, x0] + fx * (1 - fy) * img[y0, x0 + 1]
         + (1 - fx) * fy * img[y0 + 1, x0] + fx * fy * img[y0 + 1, x0 + 1])
    if img.ndim == 3:
        v = np.where(inside[..., None], v, fill)
    else:
        v = np.where(inside, v, fill)
    return v, inside


def sample_nearest(img, x, y, fill=0.0):
    """Nearest-neighbour sample at float coordinates; outside -> fill."""
    h, w = img.shape[:2]
    xi = np.rint(np.asarray(x, dtype=np.float64)).astype(np.int64)
    yi = np.rint(np.asarray(y, dtype=np.float64)).astype(np.int64)
    inside = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    v = img[np.clip(yi, 0, h - 1), np.clip(xi, 0, w - 1)]
    if img.ndim == 3:
        v = np.where(inside[..., None], v, fill)
    else:
        v = np.where(inside, v, fill)
    return v, inside
