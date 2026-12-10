"""Background thread that runs the analysis."""

from __future__ import annotations

import threading

from PySide6.QtCore import QThread, Signal

from . import model
from .model import (Cancelled, compute_curve, compute_dissonance_3d, CURVE_MARGIN,
                    find_minima_3d, triad_evaluator, warm_up_kernels)
from .plots import contour_paths
from .sweep import rescale_stats, sweep_stats


class ComputeWorker(QThread):
    """Long-lived worker: always computes the newest request, in three stages.

    A preempting request makes the running job stop at its next chunk boundary,
    so typed edits never queue up behind stale work. Requests made while dragging
    don't preempt: the running job finishes and the newest request follows, so
    results keep arriving at the worker's full rate.
    """

    ready = Signal()
    stage = Signal(int, str, object)
    progress = Signal(int, float)
    failed = Signal(int, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._cv = threading.Condition()
        self._job = None
        self._gen = 0
        self._preempt = True
        self._quit = False
        self._sweep = (None, None)      # (key, sweep_stats) of the running sweep

    def submit(self, params, preempt=True):
        with self._cv:
            self._gen += 1
            self._preempt = preempt
            self._job = (self._gen, params)
            self._cv.notify()
            return self._gen

    def shutdown(self):
        with self._cv:
            self._quit = True
            self._cv.notify()
        self.wait(5000)

    def _check(self, gen):
        if self._quit or (self._gen != gen and self._preempt):
            raise Cancelled()

    def run(self):
        try:
            warm_up_kernels()
        except Exception:  # pragma: no cover - fall back to numpy if compilation fails
            model.HAS_NUMBA = False
        self.ready.emit()
        while True:
            with self._cv:
                while self._job is None and not self._quit:
                    self._cv.wait()
                if self._quit:
                    return
                gen, params = self._job
                self._job = None
            try:
                self._run_job(gen, params)
            except Cancelled:
                continue
            except Exception as exc:  # surfaced in the status bar
                self.failed.emit(gen, str(exc))

    def _run_job(self, gen, p):
        def check():
            self._check(gen)

        if model.HAS_NUMBA:
            # Continuous updates (a drag, a sweep) keep this thread busy without a break,
            # so they leave two cores free for the window and the audio.
            cores = model.nb.config.NUMBA_NUM_THREADS
            model.nb.set_num_threads(max(1, cores - 2) if p.get("live") else cores)
        spec_a, spec_b, spec_c = p["spectra"]
        ref, mx = p["ref"], p["max_interval"]
        # A pinned reference sets the scale, ahead of the sweep's and the data's own.
        pinned = p.get("reference")
        ref_id = pinned["id"] if pinned else None
        # A running sweep keeps its own scale: computed once per sweep, then reused.
        sweep, stats = p.get("sweep"), None
        if sweep is not None:
            if self._sweep[0] != sweep["key"]:
                self._sweep = (sweep["key"], sweep_stats(
                    p["spectra"], sweep["affected"], sweep["sweep"], ref, mx, p["step_3d"],
                    sweep["shared"], check))
            stats = self._sweep[1]
            if pinned:
                stats = rescale_stats(stats, pinned["curve_peak"], pinned["surface_peak"])
        curve = compute_curve(spec_a, spec_b, ref, mx + CURVE_MARGIN,
                              norm=pinned["curve_peak"] if pinned
                              else stats["curve_norm"] if stats else None)
        check()
        if stats:
            curve["sweep_curves"] = stats["curves"]
            curve["raw_sweep_curves"] = stats["raw_curves"]
        self.stage.emit(gen, "curve", dict(curve, max_interval=mx, reference_id=ref_id))
        self.progress.emit(gen, 0.05)
        if p.get("curve_only"):
            return

        x3, y3, z3, surface_scale = compute_dissonance_3d(
            spec_a, spec_b, spec_c, ref, mx, p["step_3d"],
            progress=lambda f: self.progress.emit(gen, 0.05 + 0.3 * f), check=check,
            norm=(pinned["surface_peak"] if pinned and pinned["surface_peak"] is not None
                  else stats["surface_norm"] if stats else None), return_scale=True)
        check()
        diss_at = triad_evaluator((spec_a, spec_b, spec_c), ref, x3, y3, z3)
        self.stage.emit(gen, "surface", dict(
            x_3d=x3, y_3d=y3, z_3d=z3, diss_at=diss_at, surface_scale=surface_scale,
            levels=stats["levels"] if stats else None,
            raw_levels=stats["raw_levels"] if stats else None, reference_id=ref_id))

        tx, ty, tz = find_minima_3d(
            x3, y3, z3, (spec_a, spec_b, spec_c), ref, top_n=None,
            progress=lambda f: self.progress.emit(gen, 0.35 + 0.65 * f), check=check)
        check()
        self.stage.emit(gen, "triads", dict(tri_x=tx, tri_y=ty, tri_z=tz, reference_id=ref_id))
        if p.get("contours", True):
            contours = contour_paths(z3)
            check()
            self.stage.emit(gen, "contours", dict(contours=contours))
