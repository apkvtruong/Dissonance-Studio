"""Sweeps: one partial of a voice, or the fundamental, moving between two values over time.

A live sweep drives a voice card, or the fundamental field (SweepController), and the
analysis follows it; figures and animations analyse each frame directly (FrameSource).
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np

from PySide6.QtCore import QElapsedTimer, QObject, QTimer, Qt, Signal

from .music import note_text
from .reference import fit_surface_height, reference_scale
from .model import (best_triads, compute_curve, compute_dissonance_3d, CURVE_MARGIN,
                    find_minima_3d, raw_curve_data, raw_surface_data)


PARAM_NAMES = {"amp": "amplitude", "freq": "frequency", "ref": "fundamental"}
# Sweep positions sampled for the shared scale, a curve axis that holds still and the
# colour levels; the surface samples use a coarser grid, as only their range matters.
CURVE_SAMPLES = 61
SURFACE_SAMPLES = 9
SURFACE_STATS_SIDE = 200


@dataclass(frozen=True)
class Sweep:
    """One partial of one voice, or the fundamental, moving linearly from *start* to *end*
    at *rate* per second. A fundamental sweep moves every voice's pitch, in Hz at *rate*
    Hz per second, and leaves the spectra (and *voice* and *partial*) alone."""

    voice: int = 0          # 0, 1, 2 for voices A, B, C
    partial: int = 1        # index into that voice's partials
    param: str = "amp"      # "amp", "freq" for the partial's frequency ratio, or "ref"
    start: float = 0.0
    end: float = 1.0
    rate: float = 0.2

    @property
    def letter(self):
        return "ABC"[self.voice]

    @property
    def fundamental(self):
        return self.param == "ref"

    @property
    def target(self):
        """What the sweep moves: the fundamental, or one parameter of one partial."""
        return ("ref",) if self.fundamental else (self.voice, self.partial, self.param)

    @property
    def duration(self):
        return abs(self.end - self.start) / self.rate if self.rate > 0 else 0.0

    def fraction_at(self, t):
        """How far through the sweep *t* seconds is, from 0 to 1."""
        T = self.duration
        return 0.0 if T <= 0 else min(max(t / T, 0.0), 1.0)

    def value_at(self, t):
        f = self.fraction_at(t)
        # The end exactly as entered: start + (end - start) can miss it by a rounding.
        return self.end if f >= 1.0 else self.start + (self.end - self.start) * f

    def format_value(self, v):
        if self.fundamental:
            return f"{v:.2f} Hz"
        return f"{v:.3f}" if self.param == "amp" else f"{v:.3f}\u00d7"

    def describe(self):
        """e.g. 'Voice B · partial 3 amplitude', or 'Fundamental'."""
        if self.fundamental:
            return "Fundamental"
        return (f"Voice {self.letter} \u00b7 partial {self.partial + 1} "
                f"{PARAM_NAMES[self.param]}")

    def value_text(self, v):
        """format_value, with the note name of a fundamental."""
        text = self.format_value(v)
        return f"{text} ({note_text(v)})" if self.fundamental else text

    def span_text(self):
        return (f"{self.value_text(self.start)} \u2192 {self.value_text(self.end)} "
                f"over {self.duration:.1f} s")

    def caption(self):
        """Default animation caption; {value} becomes the swept value in each frame."""
        if self.fundamental:
            return "Fundamental = {value}"
        return (f"Voice {self.letter}, partial {self.partial + 1} "
                f"{PARAM_NAMES[self.param]} = {{value}}")

    def frame_count(self, fps, bounce=False):
        """len(times(fps, bounce)), worked out without making the times; ValueError when
        the sweep is too long to count frames for."""
        span = self.duration * fps
        if not math.isfinite(span):
            raise ValueError("the sweep is too long to animate: raise Rate or narrow "
                             "From and To")
        n = max(2, int(round(span)) + 1)
        return 2 * n - 2 if bounce else n

    def iter_times(self, fps, bounce=False):
        """The times of times(fps, bounce), one at a time, without holding them all."""
        n, T = self.frame_count(fps), self.duration
        step = T / (n - 1)
        # As numpy.linspace: k * step, with the last frame exactly at the end.
        for k in range(n):
            yield T if k == n - 1 else k * step
        if bounce:
            for k in range(n - 2, 0, -1):
                yield k * step

    def times(self, fps, bounce=False):
        """Frame times at *fps* from start to end, and back again if *bounce*."""
        n = max(2, int(round(self.duration * fps)) + 1)
        t = np.linspace(0.0, self.duration, n)
        if bounce:
            # Stops one frame short of the start, which the next loop shows.
            t = np.concatenate([t, t[-2:0:-1]])
        return t


def apply_value(spectra, affected, sweep, value):
    """*spectra* with the swept partial set to *value* in every affected voice; a
    fundamental sweep leaves them as they are."""
    if sweep.fundamental:
        return tuple(spectra)
    out = []
    for spec, hit in zip(spectra, affected):
        if hit:
            spec = {"freq": list(spec["freq"]), "amp": list(spec["amp"])}
            spec[sweep.param][sweep.partial] = float(value)
        out.append(spec)
    return tuple(out)


def frame_inputs(spectra, affected, sweep, ref, value):
    """(spectra, fundamental in Hz) with the sweep at *value*: a partial sweep changes the
    spectra, a fundamental sweep the fundamental *ref*."""
    if sweep.fundamental:
        return tuple(spectra), float(value)
    return apply_value(spectra, affected, sweep, value), ref


def sweep_stats(spectra, affected, sweep, ref, max_interval, step_3d, shared, check=None):
    """What holds one sweep steady: the shared normalisers (when *shared*), sampled curves
    on the frames' scale (so the curve's axis can hold still) and the colour levels, each
    also unnormalised ('raw_curves', 'raw_levels'), which never depend on *shared*."""
    stop = max_interval + CURVE_MARGIN
    raws, ratios = [], None
    for v in np.linspace(sweep.start, sweep.end, CURVE_SAMPLES):
        (a, b, _), r = frame_inputs(spectra, affected, sweep, ref, v)
        curve = compute_curve(a, b, r, stop, norm=1.0)
        ratios = curve["ratios_2d"]
        raws.append(curve["diss_2d"])
        if check is not None:
            check()
    raws = np.array(raws)
    peaks = raws.max(axis=1)
    curve_norm = float(peaks.max()) if shared else None
    div = np.full_like(peaks, curve_norm) if shared else peaks
    curves = raws / np.where(div > 0, div, 1.0)[:, None]

    step = max(step_3d, (max_interval - 1.0) / SURFACE_STATS_SIDE)
    lows, highs = [], []
    for v in np.linspace(sweep.start, sweep.end, SURFACE_SAMPLES):
        s, r = frame_inputs(spectra, affected, sweep, ref, v)
        _, _, z = compute_dissonance_3d(*s, r, max_interval, step, check=check, norm=1.0)
        lows.append(float(z.min()))
        highs.append(float(z.max()))
    lows, highs = np.array(lows), np.array(highs)
    surface_norm = float(highs.max()) if shared else None
    div = np.full_like(highs, surface_norm) if shared else highs
    div = np.where(div > 0, div, 1.0)
    levels = (float((lows / div).min()), float((highs / div).max()))
    raw_levels = (float(lows.min()), float(highs.max()))
    return dict(curve_norm=curve_norm, surface_norm=surface_norm, ratios=ratios,
                curves=curves, raw_curves=raws, levels=levels, raw_levels=raw_levels)


def rescale_stats(stats, curve_scale, surface_scale):
    """*stats* with every frame divided by a pinned reference's peaks instead of the
    sweep's own (shared or per-frame) ones. A side whose scale is None is left as it was;
    a peak that isn't positive divides by 1."""
    out = dict(stats)
    if curve_scale is not None:
        scale = reference_scale(curve_scale)
        out["curve_norm"] = scale
        out["curves"] = stats["raw_curves"] / scale
    if surface_scale is not None:
        scale = reference_scale(surface_scale)
        lo, hi = stats["raw_levels"]
        out["surface_norm"] = scale
        out["levels"] = (lo / scale, hi / scale)
    return out


class FrameSource:
    """Every frame of a sweep, analysed on one steady scale, for figures and animations."""

    def __init__(self, sweep, spectra, affected, ref, max_interval, step_3d, shared,
                 within_octave=True, raw_dissonance=False, reference=None):
        self.sweep = sweep
        self.spectra = tuple(spectra)
        self.affected = tuple(affected)
        self.ref, self.max_interval, self.step_3d = ref, max_interval, step_3d
        self.shared = shared
        self.within_octave = within_octave
        self.raw_dissonance = raw_dissonance
        self.reference = reference      # a pinned Reference outranks the shared scale
        self._stats = None

    @property
    def stats(self):
        if self._stats is None:
            self._stats = sweep_stats(self.spectra, self.affected, self.sweep, self.ref,
                                      self.max_interval, self.step_3d, self.shared)
            if self.reference is not None:
                self._stats = rescale_stats(
                    self._stats, self.reference.curve_peak,
                    self.reference.surface_peak if self.reference.has_surface else None)
        return self._stats

    def spectra_at(self, t):
        return apply_value(self.spectra, self.affected, self.sweep, self.sweep.value_at(t))

    def ref_at(self, t):
        """The fundamental (Hz) at *t* seconds: the swept one, or the setup's."""
        return self.sweep.value_at(t) if self.sweep.fundamental else self.ref

    def frame(self, kind, t):
        """Analysis for figure *kind* ('curve', 'heatmap' or 'surface') at *t* seconds, on
        the raw scale (tagged 'raw_dissonance') when this source is raw."""
        a, b, c = self.spectra_at(t)
        ref = self.ref_at(t)
        st = self.stats
        if kind == "curve":
            curve = compute_curve(a, b, ref, self.max_interval + CURVE_MARGIN,
                                  norm=st["curve_norm"])
            curve = dict(curve, max_interval=self.max_interval)
            if self.raw_dissonance:
                curve = dict(raw_curve_data(curve), raw_dissonance=True)
            return curve
        x, y, z, scale = compute_dissonance_3d(
            a, b, c, ref, self.max_interval, self.step_3d, norm=st["surface_norm"],
            return_scale=True)
        tri = find_minima_3d(x, y, z, (a, b, c), ref, top_n=None)
        data = dict(x_3d=x, y_3d=y, z_3d=z, levels=st["levels"], raw_levels=st["raw_levels"],
                    surface_scale=scale, tri_vis=best_triads(*tri, self.within_octave))
        if self.raw_dissonance:
            return raw_surface_data(data)
        return fit_surface_height(data) if self.reference is not None else data

    def curve_top(self, x0, x1):
        """The highest any frame's curve reaches between ratios *x0* and *x1*, on the raw
        scale when this source is raw."""
        st = self.stats
        curves = st["raw_curves"] if self.raw_dissonance else st["curves"]
        keep = (st["ratios"] >= x0) & (st["ratios"] <= x1)
        return float(curves[:, keep].max()) if keep.any() else 1.0


class SweepSetup:
    """Everything a FrameSource needs besides the sweep itself, snapshotted: the voices'
    spectra (copied, so a figure's own sweep never touches the live voices), which voices a
    sweep of each voice moves, and the analysis settings. source() pairs it with a Sweep."""

    def __init__(self, spectra, affected, ref, max_interval, step_3d, within_octave=True,
                 reference=None):
        self.spectra = tuple(copy.deepcopy(s) for s in spectra)
        self.affected = tuple(tuple(a) for a in affected)     # per swept voice
        self.ref, self.max_interval, self.step_3d = ref, max_interval, step_3d
        self.within_octave = within_octave
        self.reference = reference

    def problem(self, sweep):
        """Why *sweep* can't run on these voices, or None."""
        if sweep.fundamental:
            return None
        spec = self.spectra[sweep.voice]
        if spec is None:
            return f"Voice {sweep.letter}'s spectrum is invalid"
        if not 0 <= sweep.partial < len(spec["freq"]):
            return f"Voice {sweep.letter} has no partial #{sweep.partial + 1}"
        return None

    def source(self, sweep, shared):
        problem = self.problem(sweep)
        if problem:
            raise ValueError(problem)
        return FrameSource(sweep, self.spectra, self.affected[sweep.voice], self.ref,
                           self.max_interval, self.step_3d, shared,
                           within_octave=self.within_octave, reference=self.reference)


class SweepController(QObject):
    """Plays a Sweep on the voice cards in real time: the partial moves and the analysis
    follows. The swept card is locked while engaged; stop() puts it back as it was.

    A fundamental sweep drives *fundamental* instead, an object with value() (Hz, or None
    when there's no valid fundamental), snapshot(), restore(state), setLocked(locked) and
    drive(hz)."""

    moved = Signal()            # time or value changed
    driven = Signal()           # the swept card was just rewritten
    stateChanged = Signal()     # engaged or playing changed
    live = Signal(bool)         # continuous updates start or stop, as in a drag

    FRAME_MS = 16               # approximately 60 updates per second
    PREROLL_MS = 300            # the views glide to the starting value before it moves

    def __init__(self, cards, parent=None, fundamental=None):
        super().__init__(parent)
        self.cards = cards
        self.fundamental = fundamental
        self.sweep = Sweep()
        self.t = 0.0
        self.loop = False
        self.playing = False
        self._dir = 1
        self._card = None
        self._snapshot = None
        self._scrubbing = False
        self._resume = False
        self._live = False
        self._t0 = 0.0
        self._clock = QElapsedTimer()
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.PreciseTimer)
        self._timer.setInterval(self.FRAME_MS)
        self._timer.timeout.connect(self._advance)
        self._preroll = QTimer(self)
        self._preroll.setSingleShot(True)
        self._preroll.setInterval(self.PREROLL_MS)
        self._preroll.timeout.connect(self._start_clock)

    @property
    def engaged(self):
        return self._card is not None

    @property
    def value(self):
        return self.sweep.value_at(self.t)

    @property
    def fraction(self):
        return self.sweep.fraction_at(self.t)

    @property
    def scrubbing(self):
        return self._scrubbing

    def setSweep(self, sweep):
        """New settings; a different target (voice, partial and parameter, or the
        fundamental) puts the old one back."""
        if self.engaged and sweep.target != self.sweep.target:
            self.stop()
        f = self.fraction
        self.sweep = sweep
        self.t = f * sweep.duration
        if self._timer.isActive():
            self._restart_clock()
        if self.engaged:
            self._lock()
            self._apply()
        self.moved.emit()

    def setLoop(self, on):
        self.loop = bool(on)
        if not self.loop and self._dir < 0:
            self._dir = 1
            if self._timer.isActive():
                self._restart_clock()

    def play(self):
        """Start or resume; from the end, start again. False if the voice can't be swept."""
        if self.playing:
            return True
        jump = not self.engaged
        if not self.engaged and not self._engage():
            return False
        if self.t >= self.sweep.duration - 1e-9 and self._dir > 0:
            self.t, jump = 0.0, True
        self.playing = True
        self.stateChanged.emit()
        if jump:
            self._apply(morph=True)
            self.moved.emit()
            self._preroll.start()
        else:
            self._start_clock()
        return True

    def pause(self):
        if not self.playing:
            return
        self.playing = False
        self._timer.stop()
        self._preroll.stop()
        self._set_live(self._scrubbing)
        self.stateChanged.emit()

    def stop(self):
        """Stop and put the voice, or the fundamental, back as it was."""
        self.pause()
        self._scrubbing = self._resume = False
        self._set_live(False)
        card, state = self._card, self._snapshot
        self._card = self._snapshot = None
        self.t, self._dir = 0.0, 1
        if card is not None:
            card.setLocked(False)
            card.restore(state)
            self.driven.emit()
        self.stateChanged.emit()
        self.moved.emit()

    def seek(self, t):
        """Jump to *t* seconds, engaging the sweep if needed."""
        if not self.engaged and not self._engage():
            return
        self.t = min(max(float(t), 0.0), self.sweep.duration)
        if self._timer.isActive():
            self._restart_clock()
        self._apply()
        self.moved.emit()

    def beginScrub(self):
        self._scrubbing = True
        # Playback holds still under the cursor, then carries on from where it's let go.
        self._resume = self._timer.isActive()
        self._timer.stop()
        self._set_live(True)

    def endScrub(self):
        self._scrubbing = False
        if self._resume and self.playing:
            self._restart_clock()
            self._timer.start()
        self._resume = False
        self._set_live(self._timer.isActive())

    def release(self):
        """Stop moving the swept target, without restoring it (the window is closing)."""
        self._timer.stop()
        self._preroll.stop()

    # ── internals ──────────────────────────────────────────────────────────

    def _engage(self):
        if self.sweep.fundamental:
            card = self.fundamental
            if card is None or card.value() is None:
                return False
        else:
            card = self.cards[self.sweep.voice]
            spec = card.get_spectrum()
            if spec is None or not 0 <= self.sweep.partial < len(spec["freq"]):
                return False
        self._card = card
        self._snapshot = card.snapshot()
        self._dir = 1
        self._lock()
        self.stateChanged.emit()
        return True

    def _lock(self):
        sw = self.sweep
        if sw.fundamental:
            self._card.setLocked(True)
            return
        top = max(sw.start, sw.end)
        self._card.setLocked(True, sw.partial, (top if sw.param == "freq" else 0.0,
                                                top if sw.param == "amp" else 0.0))

    def _start_clock(self):
        if not self.playing:
            return
        if self._scrubbing:
            self._resume = True
            return
        self._restart_clock()
        self._timer.start()
        self._set_live(True)

    def _restart_clock(self):
        self._t0 = self.t
        self._clock.start()

    def _advance(self):
        T = self.sweep.duration
        t = self._t0 + self._dir * self._clock.elapsed() / 1000.0
        done = False
        if self.loop and T > 0:
            if t > T or t < 0:
                # Bounce back and forth, so a loop never jumps.
                t = min(max(2 * T - t if t > T else -t, 0.0), T)
                self._dir = -self._dir
                self.t = t
                self._restart_clock()
        else:
            done = t >= T or t <= 0 and self._dir < 0
        self.t = min(max(t, 0.0), T)
        self._apply()
        self.moved.emit()
        if done:
            self.pause()

    def _apply(self, morph=False):
        card = self._card
        if card is None:
            return
        if self.sweep.fundamental:
            card.drive(self.value)
        else:
            spec = card.get_spectrum()
            if spec is None:
                return
            freqs, amps = list(spec["freq"]), list(spec["amp"])
            (freqs if self.sweep.param == "freq" else amps)[self.sweep.partial] = self.value
            card.drive(freqs, amps, morph=morph)
        self.driven.emit()

    def _set_live(self, on):
        if on != self._live:
            self._live = on
            self.live.emit(on)
