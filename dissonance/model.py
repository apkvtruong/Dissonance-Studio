"""Plomp–Levelt / Sethares sensory-dissonance model: curves, surfaces and their minima."""

from __future__ import annotations

import numpy as np

try:
    import numba as nb
    HAS_NUMBA = True
except Exception:  # pragma: no cover - plain numpy fallback
    nb = None
    HAS_NUMBA = False


# The curve runs CURVE_MARGIN past MAX RATIO so minima near it aren't clipped; the view stops
# at MAX RATIO.
CURVE_MARGIN = 0.05
STEP_2D = 0.002
# Points per axis of the triad grid; finer grids would need gigabytes and minutes.
MAX_GRID = 1600

# Plomp-Levelt curve as fitted by Sethares.
PL_X, PL_S1, PL_S2, PL_B1, PL_B2 = 0.24, 0.0207, 18.96, 3.51, 5.75


class Cancelled(Exception):
    """Raised inside a computation that a newer request has superseded."""


def amp_to_loudness(amp):
    dB = 20 * np.log10(np.maximum(amp, 1e-10))
    return 2 ** (dB / 10) / 16


def dissonance_pair_vectorized(f1, f2, l1, l2):
    fmin = np.minimum(f1, f2)
    fmax = np.maximum(f1, f2)
    s = PL_X / (PL_S1 * fmin + PL_S2)
    p = s * (fmax - fmin)
    l12 = np.minimum(l1, l2)
    return l12 * (np.exp(-PL_B1 * p) - np.exp(-PL_B2 * p))


def _voice_arrays(spec, ref_freq):
    """Absolute partial frequencies and loudnesses of one voice at ratio 1."""
    return (ref_freq * np.asarray(spec["freq"], dtype=float),
            amp_to_loudness(np.asarray(spec["amp"], dtype=float)))


# In (ln r, ln s) the valleys from A-B, A-C and B-C partial coincidences run along
# these three directions, so the search can slide along any of them.
_TRIAD_DIRS = ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, -1))
_DIRS = np.array(_TRIAD_DIRS, dtype=np.float64)


if HAS_NUMBA:
    # nogil lets the GUI and the audio callback run while a kernel is busy.
    _JIT = dict(nogil=True, cache=True, error_model="numpy")

    @nb.njit(**_JIT)
    def _nb_pair(f1, f2, l1, l2):
        if f1 < f2:
            fmin, fmax = f1, f2
        else:
            fmin, fmax = f2, f1
        p = PL_X / (PL_S1 * fmin + PL_S2) * (fmax - fmin)
        l12 = l1 if l1 < l2 else l2
        return l12 * (np.exp(-PL_B1 * p) - np.exp(-PL_B2 * p))

    @nb.njit(**_JIT)
    def _nb_self(base, loud, r):
        """Self-dissonance of one voice at ratio r, every ordered pair (so twice)."""
        tot = 0.0
        for i in range(base.size):
            fi = r * base[i]
            for j in range(base.size):
                tot += _nb_pair(fi, r * base[j], loud[i], loud[j])
        return tot

    @nb.njit(**_JIT)
    def _nb_cross(base1, loud1, r1, base2, loud2, r2):
        tot = 0.0
        for i in range(base1.size):
            fi = r1 * base1[i]
            for j in range(base2.size):
                tot += _nb_pair(fi, r2 * base2[j], loud1[i], loud2[j])
        return tot

    @nb.njit(**_JIT)
    def _nb_curve(base_a, loud_a, base_b, loud_b, ratios):
        d_self_a = _nb_self(base_a, loud_a, 1.0) * 0.5
        out = np.empty(ratios.size)
        for k in range(ratios.size):
            c = ratios[k]
            out[k] = (d_self_a + _nb_self(base_b, loud_b, c) * 0.5
                      + _nb_cross(base_a, loud_a, 1.0, base_b, loud_b, c))
        return out

    @nb.njit(**_JIT)
    def _nb_terms(base_a, loud_a, base_v, loud_v, ratios):
        """Per-ratio self-dissonance of a voice and its cross-dissonance with A."""
        self_t = np.empty(ratios.size)
        cross_t = np.empty(ratios.size)
        for k in range(ratios.size):
            r = ratios[k]
            self_t[k] = _nb_self(base_v, loud_v, r)
            cross_t[k] = _nb_cross(base_a, loud_a, 1.0, base_v, loud_v, r)
        return self_t, cross_t

    @nb.njit(parallel=True, **_JIT)
    def _nb_surface_rows(base_b, loud_b, base_c, loud_c, ratios,
                         d_aa, d_bb, d_ab, d_cc, d_ac, r0, r1, out):
        n = ratios.size
        for ri in nb.prange(r0, r1):
            r = ratios[ri]
            for si in range(n):
                d_bc = _nb_cross(base_b, loud_b, r, base_c, loud_c, ratios[si])
                # Self terms count each pair twice; cross terms already count each pair once.
                out[ri, si] = ((d_aa + d_bb[ri] + d_cc[si]) / 2.0
                               + d_ab[ri] + d_ac[si] + d_bc)

    @nb.njit(**_JIT)
    def _nb_triad_cost(base, loud, owner, u, v):
        """Exact, unnormalised dissonance of A : e^u B : e^v C."""
        fac = np.array([1.0, np.exp(u), np.exp(v)])
        n = base.size
        f = np.empty(n)
        for i in range(n):
            f[i] = base[i] * fac[owner[i]]
        tot = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                tot += _nb_pair(f[i], f[j], loud[i], loud[j])
        return tot

    @nb.njit(**_JIT)
    def _nb_descend(base, loud, owner, u, v, h, lo0, lo1, hi0, hi1, tol, dirs):
        """Pattern search down to a local minimum; ok=False if it leaves the box."""
        best = _nb_triad_cost(base, loud, owner, u, v)
        while h > tol:
            moved = False
            for k in range(dirs.shape[0]):
                c = _nb_triad_cost(base, loud, owner, u + dirs[k, 0] * h, v + dirs[k, 1] * h)
                if c < best:
                    u = u + dirs[k, 0] * h
                    v = v + dirs[k, 1] * h
                    best = c
                    moved = True
                    break
            if not moved:
                h *= 0.5
            elif not (lo0 <= u <= hi0 and lo1 <= v <= hi1):
                return u, v, best, False
        return u, v, best, True

    @nb.njit(parallel=True, **_JIT)
    def _nb_descend_many(base, loud, owner, us, vs, h, lo0, lo1, hi0, hi1, tol, dirs):
        n = us.size
        ou = np.empty(n)
        ov = np.empty(n)
        ob = np.empty(n)
        ok = np.empty(n, dtype=np.bool_)
        for k in nb.prange(n):
            a, b, c, d = _nb_descend(base, loud, owner, us[k], vs[k], h,
                                     lo0, lo1, hi0, hi1, tol, dirs)
            ou[k] = a
            ov[k] = b
            ob[k] = c
            ok[k] = d
        return ou, ov, ob, ok


def warm_up_kernels():
    """Compile (or load from cache) every kernel with the argument types used later."""
    if not HAS_NUMBA:
        return
    b = np.array([261.63, 523.26])
    lo = np.array([0.0625, 0.03])
    r = np.array([1.0, 1.5])
    _nb_curve(b, lo, b, lo, r)
    t1, t2 = _nb_terms(b, lo, b, lo, r)
    _nb_surface_rows(b, lo, b, lo, r, 0.0, t1, t2, t1, t2, 0, 2, np.empty((2, 2)))
    base = np.concatenate([b, b, b])
    loud = np.concatenate([lo, lo, lo])
    owner = np.repeat(np.arange(3), 2).astype(np.int64)
    _nb_triad_cost(base, loud, owner, 0.1, 0.2)
    _nb_descend_many(base, loud, owner, np.array([0.1]), np.array([0.2]), 0.01,
                     0.0, 0.0, 1.0, 1.0, 1e-3, _DIRS)


def _np_self(base, loud, r):
    f1, f2 = np.meshgrid(r * base, r * base, indexing='ij')
    l1, l2 = np.meshgrid(loud, loud, indexing='ij')
    return dissonance_pair_vectorized(f1.ravel(), f2.ravel(), l1.ravel(), l2.ravel()).sum()


def _np_cross(base1, loud1, base2, loud2, r2):
    f1, f2 = np.meshgrid(base1, r2 * base2, indexing='ij')
    l1, l2 = np.meshgrid(loud1, loud2, indexing='ij')
    return dissonance_pair_vectorized(f1.ravel(), f2.ravel(), l1.ravel(), l2.ravel()).sum()


def _curve_raw(spec_a, spec_b, ref_freq, ratios):
    """Unnormalised dissonance of fixed voice A with voice B at each ratio."""
    base_a, loud_a = _voice_arrays(spec_a, ref_freq)
    base_b, loud_b = _voice_arrays(spec_b, ref_freq)
    if HAS_NUMBA:
        return _nb_curve(base_a, loud_a, base_b, loud_b, ratios)
    d_self_a = _np_self(base_a, loud_a, 1.0) * 0.5
    return np.array([d_self_a + _np_self(base_b, loud_b, c) * 0.5
                     + _np_cross(base_a, loud_a, base_b, loud_b, c) for c in ratios])


def compute_curve(spec_a, spec_b, ref_freq, stop, norm=None):
    """Dissonance curve from ratio 0.9 to *stop* with its minima, divided by *norm*, or by
    its own peak when *norm* is None; 'peak' is that unnormalised peak and 'curve_scale'
    the divisor actually used (1 when it isn't positive), so raw = normalised * scale."""
    ratios = np.arange(0.9, stop, STEP_2D)
    raw = _curve_raw(spec_a, spec_b, ref_freq, ratios)
    peak = float(raw.max()) if len(raw) else 0.0
    scale = peak if norm is None else norm
    scale = float(scale) if scale > 0 else 1.0
    diss = raw / scale
    minima_x, minima_y = find_minima(ratios, diss)
    return dict(ratios_2d=ratios, diss_2d=diss, minima_x=minima_x, minima_y=minima_y,
                peak=peak, curve_scale=scale)


def compute_dissonance_3d(spec_a, spec_b, spec_c, ref_freq, max_interval, step_size,
                          progress=None, check=None, norm=None, return_scale=False):
    """Dissonance surface indexed [voice B ratio, voice C ratio]; A is fixed.

    Divided by *norm*, or by its own peak when *norm* is None. With *return_scale* a
    fourth value is returned: the divisor actually used (1 when it isn't positive).
    """
    base_a, loud_a = _voice_arrays(spec_a, ref_freq)
    base_b, loud_b = _voice_arrays(spec_b, ref_freq)
    base_c, loud_c = _voice_arrays(spec_c, ref_freq)
    ratios = np.arange(1.0, max_interval, step_size)
    n = len(ratios)

    if HAS_NUMBA:
        d_aa = _nb_self(base_a, loud_a, 1.0)
        d_bb, d_ab = _nb_terms(base_a, loud_a, base_b, loud_b, ratios)
        d_cc, d_ac = _nb_terms(base_a, loud_a, base_c, loud_c, ratios)
    else:
        d_aa = _np_self(base_a, loud_a, 1.0)
        d_bb = np.array([_np_self(base_b, loud_b, r) for r in ratios])
        d_ab = np.array([_np_cross(base_a, loud_a, base_b, loud_b, r) for r in ratios])
        d_cc = np.array([_np_self(base_c, loud_c, s) for s in ratios])
        d_ac = np.array([_np_cross(base_a, loud_a, base_c, loud_c, s) for s in ratios])
        bc_f1, bc_f2 = (g.ravel() for g in np.meshgrid(base_b, base_c, indexing='ij'))
        bc_l1, bc_l2 = (g.ravel() for g in np.meshgrid(loud_b, loud_c, indexing='ij'))

    z = np.empty((n, n))
    chunk = max(4, -(-n // 6))
    for r0 in range(0, n, chunk):
        if check is not None:
            check()
        r1 = min(n, r0 + chunk)
        if HAS_NUMBA:
            _nb_surface_rows(base_b, loud_b, base_c, loud_c, ratios,
                             d_aa, d_bb, d_ab, d_cc, d_ac, r0, r1, z)
        else:
            for ri in range(r0, r1):
                d_bc = dissonance_pair_vectorized(
                    ratios[ri] * bc_f1[np.newaxis, :], ratios[:, np.newaxis] * bc_f2[np.newaxis, :],
                    bc_l1[np.newaxis, :], bc_l2[np.newaxis, :]).sum(axis=1)
                z[ri, :] = (d_aa + d_bb[ri] + d_cc) / 2.0 + d_ab[ri] + d_ac + d_bc
        if progress is not None:
            progress(r1 / n)

    scale = z.max() if norm is None else norm
    scale = float(scale) if scale > 0 else 1.0
    z /= scale
    return (ratios, ratios, z, scale) if return_scale else (ratios, ratios, z)


def display_scale(value):
    """A recorded normalisation divisor as a positive float; 1 when absent or unusable."""
    try:
        scale = float(value)
    except (TypeError, ValueError):
        return 1.0
    return scale if np.isfinite(scale) and scale > 0 else 1.0


def raw_curve_data(data):
    """A curve payload (from compute_curve, as the worker publishes it) shown on the raw
    scale: 'diss_2d' and 'minima_y' times 'curve_scale', and a sweep's held curves swapped
    for 'raw_sweep_curves'. A new dict; *data* is left untouched."""
    scale = display_scale(data.get("curve_scale"))
    out = dict(data)
    for key in ("diss_2d", "minima_y"):
        if data.get(key) is not None:
            out[key] = np.asarray(data[key], dtype=float) * scale
    if "sweep_curves" in data or "raw_sweep_curves" in data:
        out["sweep_curves"] = data.get("raw_sweep_curves")
    return out


def raw_surface_data(data):
    """A surface payload shown on the raw scale: 'z_3d' and the third array of 'tri_vis'
    times 'surface_scale', colour 'levels' taken from 'raw_levels' and 'raw_dissonance'
    set. A new dict; *data* is left untouched."""
    scale = display_scale(data.get("surface_scale"))
    out = dict(data)
    if data.get("z_3d") is not None:
        out["z_3d"] = np.asarray(data["z_3d"], dtype=float) * scale
    tri = data.get("tri_vis")
    if tri is not None and len(tri) >= 3:
        out["tri_vis"] = (*tri[:2], np.asarray(tri[2], dtype=float) * scale, *tri[3:])
    out["levels"] = data.get("raw_levels")
    out["raw_dissonance"] = True
    return out


def find_minima(ratios, dissonance_values, window=5, min_prominence=0.002):
    """Find local minima with significant prominence (depth relative to surroundings).

    A minimum is kept only if it sits at least min_prominence (on the 0-1
    normalised scale) below the lower of the two peaks that separate it from
    lower ground (or from the end of the curve).
    """
    candidates = []
    n = len(dissonance_values)
    if n > 2 * window:
        # Same test as comparing each point with min() of its window, without a Python loop.
        win = np.lib.stride_tricks.sliding_window_view(dissonance_values, 2 * window + 1)
        inner = np.asarray(dissonance_values)[window:n - window]
        candidates = (np.nonzero(inner == win.min(axis=1))[0] + window).tolist()

    minima_x = []
    minima_y = []
    vals = np.asarray(dissonance_values).tolist()  # plain floats walk ~10x faster
    for idx in candidates:
        val = vals[idx]
        left_max = val
        for j in range(idx - 1, -1, -1):
            if vals[j] < val:
                break
            left_max = max(left_max, vals[j])
        right_max = val
        for j in range(idx + 1, n):
            if vals[j] < val:
                break
            right_max = max(right_max, vals[j])
        if min(left_max, right_max) - val >= min_prominence:
            minima_x.append(ratios[idx])
            minima_y.append(dissonance_values[idx])
    return np.array(minima_x), np.array(minima_y)


def _triad_arrays(spectra, ref_freq):
    bases, louds = zip(*(_voice_arrays(v, ref_freq) for v in spectra))
    owner = np.repeat(np.arange(3), [len(b) for b in bases]).astype(np.int64)
    return np.concatenate(bases), np.concatenate(louds), owner


def interval_value(spec_a, spec_b, ref_freq, ratio, stop):
    """Dissonance of A with B at *ratio*, on the 0-1 scale of the curve compute_curve
    would draw up to *stop* for these voices (the value the curve and lists show)."""
    peak = float(_curve_raw(spec_a, spec_b, ref_freq, np.arange(0.9, stop, STEP_2D)).max())
    raw = float(_curve_raw(spec_a, spec_b, ref_freq, np.array([float(ratio)]))[0])
    return raw / peak if peak > 0 else 0.0


def _triad_cost(spec_a, spec_b, spec_c, ref_freq):
    """Exact, unnormalised dissonance of A : rB : sC as a function of (ln r, ln s)."""
    base, loud, owner = _triad_arrays((spec_a, spec_b, spec_c), ref_freq)
    i, j = np.triu_indices(len(base), k=1)
    li, lj = loud[i], loud[j]

    def cost(u, v):
        f = base * np.array([1.0, np.exp(u), np.exp(v)])[owner]
        return float(dissonance_pair_vectorized(f[i], f[j], li, lj).sum())
    return cost


def triad_evaluator(spectra, ref_freq, ratios_x, ratios_y, z_data):
    """Exact dissonance of A : rb B : rc C as a function, on the same 0-1 scale as *z_data*.

    Reading *z_data* at the nearest grid cell overstates the dissonance near narrow
    minima, so it wouldn't agree with the refined values from find_minima_3d.
    """
    if HAS_NUMBA:
        base, loud, owner = _triad_arrays(spectra, ref_freq)

        def raw(u, v):
            return _nb_triad_cost(base, loud, owner, u, v)
    else:
        raw = _triad_cost(*spectra, ref_freq)
    peak = np.unravel_index(np.argmax(z_data), z_data.shape)
    top = float(z_data[peak])
    norm = raw(np.log(ratios_x[peak[0]]), np.log(ratios_y[peak[1]])) / top if top > 0 else 0.0
    if not norm > 0:
        norm = 1.0

    def evaluate(rb, rc):
        return float(raw(np.log(rb), np.log(rc)) / norm)
    return evaluate


def _descend(cost, u, v, h, lo, hi, tol=1e-6):
    """Pattern search down to a local minimum; None if it leaves the [lo, hi] box."""
    best = cost(u, v)
    while h > tol:
        moved = False
        for du, dv in _TRIAD_DIRS:
            c = cost(u + du * h, v + dv * h)
            if c < best:
                u, v, best = u + du * h, v + dv * h, c
                moved = True
                break
        if not moved:
            h *= 0.5
        elif not (lo[0] <= u <= hi[0] and lo[1] <= v <= hi[1]):
            return None
    return u, v, best


def find_minima_3d(ratios_x, ratios_y, z_data, spectra, ref_freq, top_n=10,
                   progress=None, check=None):
    """Find the most consonant triads (local minima of the dissonance surface).

    *z_data* is indexed ``[voice B index, voice C index]``.  Every grid local
    minimum seeds a search on the exact model, so results aren't snapped to the
    grid and the aliasing ripples a grid leaves along narrow valleys merge into
    the true minimum they belong to.  Minima that run off the grid are dropped.
    Results are sorted by dissonance (lowest first) and capped at *top_n*.
    """
    empty = (np.array([]), np.array([]), np.array([]))
    nx, ny = z_data.shape
    if nx < 3 or ny < 3:
        return empty
    # The surface is symmetric only when B and C share a spectrum; mirrored pairs
    # are duplicate voicings then, and genuinely different chords otherwise.
    mirrored = nx == ny and np.allclose(z_data, z_data.T)

    padded = np.pad(z_data, 1, constant_values=np.inf)
    neighbours = np.min([padded[1 + di:nx + 1 + di, 1 + dj:ny + 1 + dj]
                         for di in (-1, 0, 1) for dj in (-1, 0, 1)
                         if di or dj], axis=0)
    si, sj = np.nonzero(z_data <= neighbours)
    us, vs = np.log(ratios_x[si]), np.log(ratios_y[sj])

    peak = np.unravel_index(np.argmax(z_data), z_data.shape)
    pu, pv = np.log(ratios_x[peak[0]]), np.log(ratios_y[peak[1]])
    lo = (np.log(ratios_x[0]), np.log(ratios_y[0]))
    hi = (np.log(ratios_x[-1]), np.log(ratios_y[-1]))
    step = float(ratios_x[1] - ratios_x[0])
    n = len(us)

    hits = []
    if HAS_NUMBA:
        base, loud, owner = _triad_arrays(spectra, ref_freq)
        norm = _nb_triad_cost(base, loud, owner, pu, pv) / z_data[peak]
        chunk = max(16, -(-n // 4))
        for k0 in range(0, n, chunk):
            if check is not None:
                check()
            k1 = min(n, k0 + chunk)
            ou, ov, ob, ok = _nb_descend_many(base, loud, owner, us[k0:k1], vs[k0:k1],
                                              step, lo[0], lo[1], hi[0], hi[1], 1e-6, _DIRS)
            hits.extend((u, v, b) if good else None
                        for u, v, b, good in zip(ou.tolist(), ov.tolist(), ob.tolist(),
                                                 ok.tolist()))
            if progress is not None:
                progress(k1 / n)
    else:
        cost = _triad_cost(*spectra, ref_freq)
        norm = cost(pu, pv) / z_data[peak]
        for k in range(n):
            if check is not None and k % 8 == 0:
                check()
            hits.append(_descend(cost, us[k], vs[k], step, lo, hi))
            if progress is not None and k % 8 == 7:
                progress((k + 1) / n)

    same = 2.0 / 1200 * np.log(2)  # minima within 2 cents on both axes are one chord
    tol = 0.02  # tolerance for "same note" check
    found = []
    fu, fv = np.empty(len(hits)), np.empty(len(hits))
    for hit in hits:
        if hit is None:
            continue
        u, v, val = hit
        if mirrored and u < v:
            u, v = v, u
        bx, cy = np.exp(u), np.exp(v)
        # Skip triads where two voices are effectively the same pitch
        if abs(bx - 1.0) < tol or abs(cy - 1.0) < tol or abs(bx - cy) < tol:
            continue
        k = len(found)
        if k and np.any((np.abs(fu[:k] - u) < same) & (np.abs(fv[:k] - v) < same)):
            continue
        fu[k], fv[k] = u, v
        found.append((u, v, val / norm))

    results = [(np.exp(u), np.exp(v), z) for u, v, z in found]
    if not results:
        return empty
    results.sort(key=lambda t: t[2])
    if top_n is not None:
        results = results[:top_n]
    rx, ry, rz = zip(*results)
    return np.array(rx), np.array(ry), np.array(rz)


def best_triads(tri_x, tri_y, tri_z, within_octave=True, limit=10):
    """The *limit* most consonant triads, optionally only those inside one octave."""
    bx, cy, dz = (np.asarray(v, dtype=float) for v in (tri_x, tri_y, tri_z))
    if within_octave:
        # 20-cent guard: anything nearer than this just reads as an octave.
        octave = 2.0 * 2 ** (-20 / 1200)
        keep = (bx < octave) & (cy < octave)
        bx, cy, dz = bx[keep], cy[keep], dz[keep]
    order = np.argsort(dz)[:limit]
    return bx[order], cy[order], dz[order]
