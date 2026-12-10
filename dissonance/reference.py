"""A pinned reference: a curve (and surface) held fixed to compare the live analysis against.

The reference keeps its raw (unnormalised) values and their peaks. While it is pinned the
live analysis is divided by those peaks instead of its own, so the reference's peak reads 1
and everything else is measured against it.
"""

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .model import display_scale


def reference_scale(peak):
    """The divisor for a reference *peak*: the peak itself, or 1 when it isn't positive."""
    return display_scale(peak)


# Axis text for values measured against a pinned reference's peak.
REFERENCE_LABEL = "Sensory Dissonance (relative to reference peak)"
NORMALIZED_LABELS = ("Sensory Dissonance (Normalized)", "Sensory Dissonance")


def fit_surface_height(data):
    """*data* (a surface payload, on the reference scale) drawn on the height scale that
    holds its peak: a surface reaching above the reference's 1 (or, in a sweep, whose fixed
    colour levels do) is tagged 'reference_scaled', so the figure's height axis and colour
    bar grow past 1 and show the reference-relative values, not raw ones. A new dict when
    it changes."""
    if data.get("raw_dissonance") or data.get("z_3d") is None:
        return data
    levels = data.get("levels")
    top = float(np.max(data["z_3d"]))
    if levels is not None:
        top = max(top, float(levels[1]))
    return dict(data, reference_scaled=True) if top > 1.0 + 1e-9 else data


def relabel_for_reference(state, keys, pinned):
    """*state* with the dissonance axis texts among *keys* that still hold a stock label
    switched to the reference wording (*pinned*) or back to the normal one; text the user
    wrote is kept."""
    out = dict(state)
    for key in keys:
        if out.get(key) in NORMALIZED_LABELS + (REFERENCE_LABEL,):
            out[key] = REFERENCE_LABEL if pinned else (
                "Sensory Dissonance" if key == "zlabel" else NORMALIZED_LABELS[0])
    return out


def _frozen(a):
    out = np.array(a, dtype=float, copy=True)
    out.setflags(write=False)
    return out


@dataclass(frozen=True, eq=False)
class Reference:
    token: int
    ref_freq: float
    curve_x: np.ndarray
    curve_raw: np.ndarray
    curve_peak: float
    surface_x: Optional[np.ndarray] = None
    surface_y: Optional[np.ndarray] = None
    surface_raw: Optional[np.ndarray] = None
    surface_peak: Optional[float] = None
    label: str = ""

    @classmethod
    def from_data(cls, data, token, label=""):
        """Pin the analysis in *data* (curve keys, and surface keys when present)."""
        if data is None or data.get("diss_2d") is None:
            raise ValueError("no curve to pin")
        cx = _frozen(data["ratios_2d"])
        cr = _frozen(np.asarray(data["diss_2d"], dtype=float)
                     * display_scale(data.get("curve_scale")))
        peak = float(cr.max()) if len(cr) else 0.0
        sx = sy = sr = None
        speak = None
        if data.get("z_3d") is not None:
            sx, sy = _frozen(data["x_3d"]), _frozen(data["y_3d"])
            sr = _frozen(np.asarray(data["z_3d"], dtype=float)
                         * display_scale(data.get("surface_scale")))
            speak = float(sr.max()) if sr.size else 0.0
        return cls(token=int(token), ref_freq=float(data.get("ref_freq", 0.0)), curve_x=cx,
                   curve_raw=cr, curve_peak=peak, surface_x=sx, surface_y=sy,
                   surface_raw=sr, surface_peak=speak, label=label)

    @property
    def curve_scale(self):
        return reference_scale(self.curve_peak)

    @property
    def surface_scale(self):
        return reference_scale(self.surface_peak)

    @property
    def zero_peak(self):
        """'curve' or 'surface' when that peak isn't positive (so there is nothing to measure
        against), else None."""
        if not self.curve_peak > 0:
            return "curve"
        if self.has_surface and not self.surface_peak > 0:
            return "surface"
        return None

    @property
    def has_surface(self):
        return self.surface_raw is not None

    def curve(self, max_interval=None):
        """(ratios, values) on the reference scale, cut at *max_interval* when given."""
        keep = (np.ones(len(self.curve_x), bool) if max_interval is None
                else self.curve_x <= max_interval + 1e-9)
        return self.curve_x[keep], self.curve_raw[keep] / self.curve_scale

    def surface(self, max_interval=None):
        """(x, y, z) on the reference scale, cut at *max_interval* when given; None when the
        reference has no surface or too little of it falls inside."""
        if not self.has_surface:
            return None
        lim = math.inf if max_interval is None else max_interval + 1e-9
        kx, ky = self.surface_x <= lim, self.surface_y <= lim
        if kx.sum() < 2 or ky.sum() < 2:
            return None
        z = self.surface_raw[np.ix_(kx, ky)] / self.surface_scale
        return self.surface_x[kx], self.surface_y[ky], z

    def params(self):
        """The worker's view of the reference."""
        return dict(id=self.token, curve_peak=self.curve_peak,
                    surface_peak=self.surface_peak)
