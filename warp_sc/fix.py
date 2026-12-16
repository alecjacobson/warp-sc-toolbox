"""Normalize polygon indexing for each canonical domain."""

import numpy as np

from .core import scangle


def scaddvtx(w, beta, pos):
    """Insert a flat vertex after the zero-based edge start, including on rays."""
    n = len(w)
    end = (pos + 1) % n
    if np.isfinite(w[pos]) and np.isfinite(w[end]):
        point = (w[pos] + w[end]) * 0.5
    else:
        finite = np.isfinite(w)
        edges = np.flatnonzero(finite & np.roll(finite, -1))
        if edges.size == 0 or not (finite[pos] or finite[end]):
            raise ValueError("Need adjacent finite vertices and a finite end of the split edge")
        lengths = w[(edges + 1) % n] - w[edges]
        start = edges[0]
        turns = beta[(np.arange((pos - start) % n) + start + 1) % n]
        angle = np.angle(lengths[0]) - np.pi * turns.sum()
        direction = np.exp(1j * angle) * np.abs(lengths).mean()
        point = w[pos] + direction if finite[pos] else w[end] - direction
    return np.insert(w, pos + 1, point), np.insert(beta, pos + 1, 0.0)


def scfix(kind, w, beta, aux=(), device=None):
    """Return reordered vertices, exponents and one-based ends or corners."""
    w = np.asarray(w, dtype=complex).reshape(-1)
    b = np.asarray(beta, dtype=float).reshape(-1)
    n = len(w)
    if kind not in ("d", "hp", "de", "st", "r") or n < (2 if kind == "de" else 3) or b.size != n:
        raise ValueError("Invalid map type or polygon size")
    if np.isnan(w).any() or not np.isfinite(b).all():
        raise ValueError("Invalid vertices or turning exponents")
    aux = np.asarray(aux).reshape(-1)
    count = {"st": 2, "r": 4}.get(kind, 0)
    if len(np.unique(aux)) != count or aux.size != count or np.any((aux < 1) | (aux > n) | (aux != np.floor(aux))):
        raise ValueError(f"Expected {count} distinct one-based positions")
    a = aux.astype(int) - 1
    if abs(b.sum() + (2 if kind == "de" else -2)) < 1.0e-9:
        w = w[(-np.arange(n)) % n]
        b = scangle(w, device)
        a = (-a) % n

    def flat(x):
        return np.minimum(abs(x), abs(x - 1)) < np.finfo(float).eps

    if kind in ("hp", "d", "de"):
        finite = np.isfinite(w)
        possible = ~np.roll(flat(b), 1)
        if kind == "de":
            if n > 2 and not possible.any():
                keep = np.abs(b) >= np.finfo(float).eps
                return w[keep], b[keep], a
            if n == 2:
                return w, b, a
            valid = possible
        else:
            valid = possible & finite & np.roll(finite, -1) & np.roll(finite, 2)
            if not possible.any():
                raise ValueError("Polygon has empty interior")
        k = np.argmax(valid if valid.any() else possible)
        w, b = np.roll(w, -k), np.roll(b, -k)
        if kind != "de" and not valid.any():
            if not np.isfinite(w[:2]).all():
                w, b = scaddvtx(w, b, 0)
            if not np.isfinite(w[-2]):
                w, b = scaddvtx(w, b, len(w) - 2)
    else:
        w, b = np.roll(w, -a[0]), np.roll(b, -a[0])
        a = (a - a[0]) % n
        if kind == "st":
            k = a[1]
            if k < 3 and k < n - 2:
                w, b = np.roll(w, -k), np.roll(b, -k)
                k = n - k
            elif k < 3:
                for i in range(3 - k):
                    w, b = scaddvtx(w, b, i)
                    k += 1
            if k == len(w) - 1:
                w, b = scaddvtx(w, b, k)
            if not np.isfinite(w[1]):
                for i in range(2):
                    w, b = scaddvtx(w, b, i)
                    k += 1
            elif not np.isfinite(w[2]):
                w, b = scaddvtx(w, b, 1)
                k += 1
            elif not np.isfinite(w[-1]):
                w, b = scaddvtx(w, b, len(w) - 1)
            a[1] = k
        else:
            if flat(b[-1]):
                k = a[2]
                if flat(b[k - 1]) or not np.isfinite(w[k]):
                    raise ValueError("Collinear sides prevent rectangle normalization")
                w, b = np.roll(w, -k), np.roll(b, -k)
                a = np.sort((a - k) % n)
            if not np.isfinite(w[1]):
                w, b = scaddvtx(w, b, 0)
                a[1:] += 1
    return w, b, a + 1
