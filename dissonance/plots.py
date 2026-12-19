"""2D plot views: dissonance curve, overtones and triad heatmap."""

from __future__ import annotations

import math

import numpy as np

from PySide6.QtCore import (QAbstractAnimation, QEasingCurve, QPointF, QRectF, QTimer,
                            QVariantAnimation, Qt, Signal)
from PySide6.QtGui import QColor, QFont, QPainter, QTransform
from PySide6.QtWidgets import QGraphicsItem, QGraphicsPathItem

import pyqtgraph as pg

from . import theme
from .music import (cents_text, just_ratio, ratio_to_cents, ratio_to_interval_name,
                    shared_partials, triad_proportion)
from .scale import place_name_boxes, SAME_CENTS
from .theme import diss_color, VOICE_COLORS, with_alpha
from .widgets import Tween


class SmoothImageItem(pg.ImageItem):
    """ImageItem drawn with bilinear filtering when scaled up."""

    def paint(self, p, *args):
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        super().paint(p, *args)


class ScrubViewBox(pg.ViewBox):
    """ViewBox where a left-drag glides the sound; Shift-drag, Ctrl-drag or middle-drag pans."""

    scrubStarted = Signal(object)
    scrubMoved = Signal(object)
    scrubEnded = Signal()

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._scrubbing = False

    def mouseDragEvent(self, ev, axis=None):
        if (axis is None and ev.button() == Qt.LeftButton
                and not ev.modifiers() & (Qt.ShiftModifier | Qt.ControlModifier)):
            ev.accept()
            pos = self.mapSceneToView(ev.scenePos())
            if ev.isStart():
                self._scrubbing = True
                self.scrubStarted.emit(pos)
            elif self._scrubbing:
                self.scrubMoved.emit(pos)
                if ev.isFinish():
                    self._scrubbing = False
                    self.scrubEnded.emit()
            return
        super().mouseDragEvent(ev, axis)


def _flip_anchor(vb, scene_pt, width=170, height=80):
    """Readout anchor that keeps a tooltip-sized label inside the view box."""
    view = vb.sceneBoundingRect()
    ax = 1.04 if scene_pt.x() > view.right() - width else -0.04
    ay = -0.08 if scene_pt.y() < view.top() + height else 1.06
    return ax, ay


def _within_three_decimals(v):
    return abs(v * 1000 - round(v * 1000)) < 1e-6


def progress_animation(owner, ms, on_step, curve=None):
    """A 0 -> 1 animation of *ms* milliseconds that feeds its progress to *on_step*."""
    anim = QVariantAnimation(owner)
    anim.setDuration(ms)
    if curve is not None:
        anim.setEasingCurve(curve)
    anim.setStartValue(0.0)
    anim.setEndValue(1.0)
    anim.valueChanged.connect(on_step)
    return anim


def _set_range_between(vb, start, end, t):
    """Show the view range a fraction *t* of the way from *start* to *end*, each given as
    ((x0, x1), (y0, y1))."""
    (fx, fy), (tx, ty) = start, end
    vb.setRange(xRange=(fx[0] + (tx[0] - fx[0]) * t, fx[1] + (tx[1] - fx[1]) * t),
                yRange=(fy[0] + (ty[0] - fy[0]) * t, fy[1] + (ty[1] - fy[1]) * t),
                padding=0)


class MarkerMixin:
    """The pointer's snap target, a highlighted result and the playing marker, shared by
    the curve, heatmap and 3D views. A view calls _init_markers in __init__ and supplies
    _refresh_markers, _pulse_step (the highlight ring's pulse) and _style_playing."""

    def _init_markers(self, hovered):
        self._hovered = hovered         # the signal told when the snap target changes
        self._hl = self._snap = self._playing = None
        self._pulse = progress_animation(self, 1100, self._pulse_step)
        self._pulse.setLoopCount(-1)
        self._play_alpha = Tween(self, 0.0, 300, self._style_playing)

    def setHighlight(self, target):
        self._hl = target
        self._refresh_markers()

    def setPlaying(self, target):
        if target is None:
            self._play_alpha.to(0.0, 420)
            return
        self._playing = target
        self._refresh_markers()
        animating_in = (self._play_alpha.running()
                        and float(self._play_alpha._anim.endValue()) >= 1.0)
        if self._play_alpha.value < 0.99 and not animating_in:
            self._play_alpha.to(1.0, 120)

    def _set_snap(self, snap):
        if snap != self._snap:
            self._snap = snap
            self._hovered.emit(snap)
            self._refresh_markers()


class RatioAxis(pg.AxisItem):
    """A frequency-ratio axis whose labels never show more than three decimals. Zoomed in
    past that, only ticks on the 0.001 grid keep a label; the others still draw."""

    def tickStrings(self, values, scale, spacing):
        if spacing * scale > 0.0015:        # pyqtgraph itself shows at most three decimals
            return super().tickStrings(values, scale, spacing)
        return [f"{v * scale:.3f}" if _within_three_decimals(v * scale) else ""
                for v in values]


class CurveView(MarkerMixin, pg.PlotWidget):
    """2D dissonance curve: crosshair readout, snapping to minima, glide, morphs."""

    picked = Signal(float)
    scrubStarted = Signal(float)
    scrubMoved = Signal(float)
    scrubEnded = Signal()
    hoveredMinimum = Signal(object)
    scaleDegreeToggled = Signal(float)      # Ctrl-click: the ratio to add or remove

    SNAP_PX = 10
    SCALE_ROWS = 2
    CURVE_HEAD = 1.08

    def __init__(self, parent=None):
        # The wheel zooms x about the mouse; y stays put (mouse y is off). The x limits set
        # in setData make pyqtgraph slide the view back inside the curve rather than show
        # empty space, so a zoom-out that reaches the left edge stays pinned there.
        self.vb = ScrubViewBox()
        super().__init__(parent, viewBox=self.vb, axisItems={'bottom': RatioAxis('bottom')})
        pi = self.getPlotItem()
        pi.setMenuEnabled(False)
        pi.setMouseEnabled(x=True, y=False)
        pi.hideButtons()
        # The view is always set explicitly; auto-range would show the margin past MAX RATIO.
        pi.disableAutoRange()

        self._curve = pi.plot([], [], fillLevel=0.0)
        # Only what is on screen is drawn, thinned to the pixels available (peaks kept).
        self._curve.setClipToView(True)
        self._curve.setDownsampling(auto=True, method='peak')
        # The pinned reference: a faint line behind the live curve, on its own ratios.
        self._ref_curve = pi.plot([], [])
        self._ref_curve.setClipToView(True)
        self._ref_curve.setDownsampling(auto=True, method='peak')
        self._ref_curve.setZValue(-5)
        self._ref_curve.setVisible(False)
        self._ref_xy = None
        self._dots = pg.ScatterPlotItem(size=9)
        pi.addItem(self._dots)
        self._ring = pg.ScatterPlotItem(size=22, brush=pg.mkBrush(0, 0, 0, 0))
        self._ring.setVisible(False)
        pi.addItem(self._ring, ignoreBounds=True)
        self._play_line = pg.InfiniteLine(angle=90, movable=False)
        self._play_dot = pg.ScatterPlotItem(size=13)
        for item in (self._play_line, self._play_dot):
            item.setVisible(False)
            pi.addItem(item, ignoreBounds=True)
        self._scale_playing = ()
        self._scale_play_items = {}
        self._scale_play_active = set()

        self._vline = pg.InfiniteLine(angle=90, movable=False)
        self._vline.setVisible(False)
        pi.addItem(self._vline, ignoreBounds=True)
        self._readout = pg.TextItem(anchor=(0, 1))
        self._readout.setVisible(False)
        self._readout.setZValue(50)
        pi.addItem(self._readout, ignoreBounds=True)

        self._scale = None
        self._scale_lines = []
        self._scale_labels = []
        self._scale_rects = []
        self._labels = []
        self._x = self._y = self._mx = self._my = None
        self._xmax = None
        self._shown_y = None
        self._from_y = self._to_y = None
        self._sweep_curves = None

        self._morph = progress_animation(self, 320, self._morph_step, QEasingCurve.OutCubic)
        self._range_anim = progress_animation(self, 420, self._range_step, QEasingCurve.OutCubic)
        self._range_from = self._range_to = None
        self._init_markers(self.hoveredMinimum)

        self._place_timer = QTimer(self)
        self._place_timer.setSingleShot(True)
        self._place_timer.setInterval(60)
        self._place_timer.timeout.connect(self._place_labels)
        self.vb.sigRangeChanged.connect(lambda *_: self._place_timer.start())
        self.vb.sigResized.connect(lambda *_: self._place_timer.start())
        self.vb.scrubStarted.connect(lambda p: self.scrubStarted.emit(self._clamp(p.x())))
        self.vb.scrubMoved.connect(lambda p: self.scrubMoved.emit(self._clamp(p.x())))
        self.vb.scrubEnded.connect(self.scrubEnded.emit)

        self.apply_palette()
        # Axes paint the grid too; caching them makes live curve updates cheap to redraw.
        for name in ('bottom', 'left'):
            pi.getAxis(name).setCacheMode(QGraphicsItem.DeviceCoordinateCache)
        self.scene().sigMouseMoved.connect(self._on_move)
        self.scene().sigMouseClicked.connect(self._on_click)

    @staticmethod
    def _clamp(x):
        return float(np.clip(x, 0.25, 8.0))

    def _y_label(self):
        return ('Sensory Dissonance (vs. pinned reference peak)' if self._ref_xy is not None
                else 'Sensory Dissonance (Normalized)')

    def apply_palette(self):
        self.setBackground(theme.MANTLE)
        self.showGrid(x=True, y=True, alpha=theme.GRID_ALPHA)
        pi = self.getPlotItem()
        pi.setLabel('bottom', 'Frequency Ratio', color=theme.SUBTEXT, size='10pt')
        pi.setLabel('left', self._y_label(), color=theme.SUBTEXT, size='10pt')
        for axis in ('bottom', 'left'):
            ax = pi.getAxis(axis)
            ax.setPen(pg.mkPen(theme.BORDER))
            ax.setTextPen(pg.mkPen(theme.SUBTEXT))
            # Paper mode drops the sub-minor grid, which prints as noise.
            ax.setStyle(maxTickLevel=theme.TICK_LEVEL)

        fill = QColor(theme.BLUE)
        fill.setAlpha(32)
        self._curve.setPen(pg.mkPen(theme.BLUE, width=theme.PLOT_LW))
        faint = QColor(theme.TEXT)
        faint.setAlpha(110)
        self._ref_curve.setPen(pg.mkPen(faint, width=max(1.5, theme.PLOT_LW), style=Qt.DashLine))
        self._curve.setBrush(pg.mkBrush(fill))
        self._dots.setPen(pg.mkPen(theme.MARKER_EDGE, width=1.0))
        self._dots.setBrush(pg.mkBrush(theme.YELLOW))
        self._vline.setPen(pg.mkPen(theme.MUTED, width=1, style=Qt.DashLine))
        self._play_dot.setPen(pg.mkPen(theme.MARKER_EDGE, width=1.2))
        self._play_dot.setBrush(pg.mkBrush(theme.GREEN))
        self._style_playing()

        box = QColor(theme.SURFACE)
        box.setAlpha(235)
        self._readout.fill = pg.mkBrush(box)
        self._readout.border = pg.mkPen(theme.PANEL)
        self._readout.setColor(theme.TEXT)
        for t in self._labels:
            t.setColor(theme.YELLOW)
        self._style_scale()
        self._style_scale_playing()

    # ── data ───────────────────────────────────────────────────────────────

    def setData(self, ratios, values, minima_x, minima_y, xmax, reset_view=True, animate=False):
        same_grid = (self._x is not None and len(self._x) == len(ratios)
                     and np.isclose(self._x[0], ratios[0]) and np.isclose(self._x[-1], ratios[-1]))
        self._x, self._y = ratios, values
        self._mx, self._my = minima_x, minima_y
        self._xmax = xmax
        if animate and same_grid and self._shown_y is not None:
            self._from_y = self._shown_y.copy()
            self._to_y = values
            self._morph.stop()
            self._morph.start()
        else:
            self._morph.stop()
            self._shown_y = values
            self._curve.setData(ratios, values)
        self.vb.setLimits(xMin=float(ratios[0]), xMax=float(xmax), yMin=0.0)
        self._rebuild_labels()
        if reset_view:
            self.setViewRatioRange(xmax, animate=animate)
        else:
            self._fit_y()
        self._refresh_markers()

    def _morph_step(self, t):
        if self._from_y is None or self._to_y is None:
            return
        self._shown_y = self._from_y + (self._to_y - self._from_y) * float(t)
        self._curve.setData(self._x, self._shown_y)
        self._refresh_markers()
        if self._scale is not None:
            self._place_timer.start()

    def _y_at(self, x):
        y = self._shown_y if self._shown_y is not None else self._y
        return float(np.interp(x, self._x, y))

    def _marker_y_at(self, x):
        if self._mx is not None and len(self._mx):
            k = int(np.argmin(np.abs(self._mx - x)))
            if np.isclose(self._mx[k], x, rtol=0.0, atol=1e-12):
                return float(self._my[k])
        return self._y_at(x)

    def _rebuild_labels(self):
        pi = self.getPlotItem()
        n = 0 if self._mx is None else len(self._mx)
        mx, my = (self._mx, self._my) if n else ([], [])
        self._dots.setData(mx, my)
        while len(self._labels) > n:
            pi.removeItem(self._labels.pop())
        while len(self._labels) < n:
            t = pg.TextItem(anchor=(0.5, 0.0), color=theme.YELLOW)
            t.setFont(QFont("Segoe UI", 7))
            pi.addItem(t, ignoreBounds=True)
            self._labels.append(t)
        for t, x, y in zip(self._labels, mx, my):
            t.setText(f"{ratio_to_interval_name(x)}\n{x:.3f}")
            t.setPos(x, y)
            t.setVisible(bool(x <= self._xmax))
        self._place_timer.start()

    def _place_labels(self):
        """Nudge minima labels (below first, then above) so none overlap."""
        self._place_scale()
        self._style_scale_playing()
        if not self._labels or self._mx is None:
            return
        view = self.vb.sceneBoundingRect()
        placed = list(self._scale_rects)
        for k in np.argsort(self._my):
            t = self._labels[k]
            if not t.isVisible():
                continue
            pt = self.vb.mapViewToScene(QPointF(float(self._mx[k]), float(self._my[k])))
            br = t.textItem.boundingRect()
            w, h = br.width(), br.height()
            # Slide the label sideways rather than let it run off either edge.
            ax = float(np.clip(0.5, 1 - (view.right() - 2 - pt.x()) / w,
                               (pt.x() - view.left() - 2) / w))
            chosen = None
            for ay in (-0.12, -1.1, -2.1, 1.15, 2.15):
                rect = QRectF(pt.x() - ax * w, pt.y() - ay * h, w, h)
                if rect.bottom() > view.bottom() + 2 or rect.top() < view.top() - 2:
                    continue
                if any(rect.intersects(r) for r in placed):
                    continue
                chosen = (ay, rect)
                break
            if chosen is None:
                chosen = (-0.12, QRectF(pt.x() - ax * w, pt.y() + 0.12 * h, w, h))
            t.setAnchor((ax, chosen[0]))
            placed.append(chosen[1])

    # --- scale overlay ---

    def setScale(self, scale):
        """Draw faint guides and degree names for *scale*'s ratios (a Scale, or None)."""
        pi = self.getPlotItem()
        self._scale = scale if scale is not None and scale.degrees else None
        for item in self._scale_lines + self._scale_labels:
            pi.removeItem(item)
        self._scale_lines, self._scale_labels, self._scale_rects = [], [], []
        if self._scale is not None:
            for ratio, name in self._scale.degrees:
                line = pg.InfiniteLine(pos=ratio, angle=90, movable=False)
                line.setZValue(-8)
                pi.addItem(line, ignoreBounds=True)
                self._scale_lines.append(line)
                t = pg.TextItem(" ".join(name.split()), anchor=(0.5, 0.0))
                t.setFont(QFont("Segoe UI", 7))
                t.setZValue(30)
                pi.addItem(t, ignoreBounds=True)
                self._scale_labels.append(t)
        # Held notes light the new guides; markers that stay lit keep their fades.
        self._update_scale_play()
        self._style_scale()
        self._place_scale()
        self._place_timer.start()

    def _style_scale(self):
        guide = QColor(theme.TEXT)
        guide.setAlpha(70)
        box = QColor(theme.MANTLE)
        box.setAlpha(215)
        for line in self._scale_lines:
            line.setPen(pg.mkPen(guide, width=1.2, style=Qt.DotLine))
        for t in self._scale_labels:
            t.setColor(theme.SUBTEXT)
            t.fill = pg.mkBrush(box)

    def _place_scale(self):
        """Show the degrees inside the view and give each name a row along the top
        where it clears the others; a name with no room is hidden, its guide stays."""
        self._scale_rects = []
        if self._scale is None:
            return
        (x0, x1), (_, top_y) = self.vb.viewRange()
        view = self.vb.sceneBoundingRect()
        inside = []
        for k, (ratio, _) in enumerate(self._scale.degrees):
            on = x0 <= ratio <= x1
            self._scale_lines[k].setVisible(on)
            self._scale_labels[k].setVisible(False)
            if on:
                inside.append(k)
        items = []
        for k in inside:
            t = self._scale_labels[k]
            br = t.textItem.boundingRect()
            px = self.vb.mapViewToScene(QPointF(self._scale.degrees[k][0], top_y)).x()
            items.append((px, br.width(), br.height()))
        spots = place_name_boxes(
            items, (view.left(), view.top(), view.right(), view.bottom()),
            blocks=self._scale_curve_blocks(view, max((h for _, _, h in items), default=0)),
            rows=self.SCALE_ROWS)
        for k, (px, w, h), spot in zip(inside, items, spots):
            if spot is None:
                continue
            t = self._scale_labels[k]
            t.setAnchor(((px - spot[0]) / w, -(spot[1] - view.top()) / h))
            t.setPos(self._scale.degrees[k][0], top_y)
            t.setVisible(True)
            self._scale_rects.append(QRectF(spot[0], spot[1], w, h))

    def _scale_curve_blocks(self, view, height):
        """Keep top-row names clear of curve peaks without changing the y range."""
        if self._x is None or not height:
            return []
        x0, x1 = self.vb.viewRange()[0]
        curves = [(self._x, self._shown_y)]
        if self._ref_xy is not None:
            curves.append(self._ref_xy)
        if self._sweep_curves is not None and self._sweep_curves.shape[1] == len(self._x):
            curves.append((self._x, self._sweep_curves.max(axis=0)))
        left = self.vb.mapViewToScene(QPointF(x0, 0)).x()
        right = self.vb.mapViewToScene(QPointF(x1, 0)).x()
        count = max(1, int(math.ceil((right - left) / 8)))
        edges = np.linspace(x0, x1, count + 1)
        peaks = np.full(count, -np.inf)
        for x, y in curves:
            if y is None:
                continue
            keep = (x >= x0) & (x <= x1)
            bins = np.clip(np.searchsorted(edges, x[keep], side="right") - 1, 0, count - 1)
            np.maximum.at(peaks, bins, y[keep])
            boundary = np.interp(edges, x, y)
            peaks = np.maximum(peaks, np.maximum(boundary[:-1], boundary[1:]))
        blocks = []
        band_bottom = view.top() + 1 + self.SCALE_ROWS * height
        for k, peak in enumerate(peaks):
            top = self.vb.mapViewToScene(QPointF(edges[k], float(peak))).y() - 3
            if top < band_bottom:
                blocks.append((left + (right - left) * k / count, top,
                               left + (right - left) * (k + 1) / count, view.bottom()))
        return blocks

    def setSweepCurves(self, curves):
        """Curves sampled across a running sweep, or None: the y axis then fits all of
        them, so it holds still while the sweep plays."""
        self._sweep_curves = curves

    def setReference(self, x, y):
        """Show the pinned curve (*x*, *y*) faintly behind the live one; None clears it."""
        if x is None or y is None or not len(x):
            self._ref_xy = None
            self._ref_curve.setVisible(False)
            self._ref_curve.setData([], [])
        else:
            self._ref_xy = (np.asarray(x, dtype=float), np.asarray(y, dtype=float))
            self._ref_curve.setData(*self._ref_xy)
            self._ref_curve.setVisible(True)
        self.getPlotItem().setLabel('left', self._y_label(), color=theme.SUBTEXT, size='10pt')
        if self._x is not None:
            self._fit_y()

    def _visible_top(self, x0, x1):
        keep = (self._x >= x0) & (self._x <= x1)
        curves = self._sweep_curves
        if curves is not None and curves.shape[1] == len(self._x) and keep.any():
            top = float(curves[:, keep].max())
        else:
            vis = self._y[keep]
            top = float(np.max(vis)) if len(vis) else float(np.max(self._y))
        if self._ref_xy is not None:
            rx, ry = self._ref_xy
            rk = (rx >= x0) & (rx <= x1)
            if rk.any():
                top = max(top, float(ry[rk].max()))
        return top

    def setViewRatioRange(self, xmax, animate=False):
        """Zoom to ratios 0.9..xmax and rescale y to what's actually visible."""
        if self._x is None or not len(self._x):
            return
        top = self._visible_top(float(self._x[0]), xmax)
        xr, yr = (float(self._x[0]), float(xmax)), (0.0, top * self.CURVE_HEAD)
        if animate:
            (ax0, ax1), (ay0, ay1) = self.vb.viewRange()
            self._range_from = ((ax0, ax1), (ay0, ay1))
            self._range_to = (xr, yr)
            self._range_anim.stop()
            self._range_anim.start()
        else:
            self.setXRange(*xr, padding=0)
            self.setYRange(*yr, padding=0)
        if self._mx is not None and len(self._mx) == len(self._labels):
            for x, t in zip(self._mx, self._labels):
                t.setVisible(bool(x <= xmax))
        self._place_timer.start()

    def _range_step(self, t):
        if self._range_from is None:
            return
        _set_range_between(self.vb, self._range_from, self._range_to, float(t))

    def _fit_y(self):
        (x0, x1), _ = self.vb.viewRange()
        self.setYRange(0, self._visible_top(x0, x1) * self.CURVE_HEAD, padding=0)

    # ── highlight, playing marker ──────────────────────────────────────────

    def setPlaying(self, x):
        super().setPlaying(None if x is None else float(x))

    def setScalePlaying(self, notes):
        """Green lines stay lit while their notes are audible (a pluck's until its decay
        drops below the level meter's silence), then fade like the click marker. A note
        lights the overlay guide a whole number of octaves away instead of its own ratio."""
        self._scale_playing = tuple(dict.fromkeys((float(r), label) for r, label in notes))
        self._update_scale_play()

    def _scale_play_targets(self):
        """One line per played ratio: the overlay guide octave-equivalent to it (to the
        overlay's SAME_CENTS), else the ratio itself. Root octaves use 1/1 except 2/1."""
        guides = self._scale.ratios if self._scale is not None else ()
        targets = set()
        for ratio, _ in self._scale_playing:
            octave = math.log2(ratio)
            if self._scale is not None and abs(1200.0 * (octave - round(octave))) < SAME_CENTS:
                targets.add(2.0 if abs(1200.0 * (octave - 1)) < SAME_CENTS else 1.0)
                continue
            same = []
            for guide in guides:
                cents = 1200.0 * math.log2(guide / ratio)
                if abs(cents - 1200.0 * round(cents / 1200.0)) < SAME_CENTS:
                    same.append(guide)
            targets.add(min(same, key=self._octaves_from_first) if same else ratio)
        return targets

    @staticmethod
    def _octaves_from_first(ratio):
        """Sort key: a guide in [1, 2) first, then the nearest octave (the upper on a tie)."""
        octave = math.floor(math.log2(ratio))
        return abs(octave), -octave

    def _update_scale_play(self):
        active = self._scale_play_targets()
        previous = self._scale_play_active
        self._scale_play_active = active
        pi = self.getPlotItem()
        for ratio in active:
            if ratio not in self._scale_play_items:
                line = pg.InfiniteLine(pos=ratio, angle=90, movable=False)
                line.setZValue(40)
                line.setVisible(False)
                pi.addItem(line, ignoreBounds=True)
                alpha = Tween(self, 0.0, 120, lambda r=ratio: self._style_scale_note(r))
                alpha._anim.finished.connect(lambda r=ratio: self._finish_scale_note(r))
                self._scale_play_items[ratio] = (line, alpha)
            if ratio not in previous:
                self._fade_scale_note(ratio, 1.0, 120)
        for ratio in previous - active:
            alpha = self._scale_play_items[ratio][1]
            self._fade_scale_note(ratio, 0.0, 420)
            if not alpha.running():
                self._finish_scale_note(ratio)

    def _fade_scale_note(self, ratio, target, duration):
        alpha = self._scale_play_items[ratio][1]
        # Changing duration at a nonzero time emits an old interpolated value in Qt.
        # Preserve the live alpha before Tween re-keys the animation.
        alpha.stop()
        blocked = alpha._anim.blockSignals(True)
        alpha._anim.setDuration(duration)
        alpha._anim.blockSignals(blocked)
        alpha.to(target)

    def _style_scale_playing(self):
        for ratio in self._scale_play_items:
            self._style_scale_note(ratio)

    def _style_scale_note(self, ratio):
        line, alpha = self._scale_play_items[ratio]
        x0, x1 = self.vb.viewRange()[0]
        line.setVisible(alpha.value > 0.01 and x0 <= ratio <= x1)
        line.setPen(pg.mkPen(with_alpha(theme.GREEN, 0.75 * alpha.value), width=1.6))

    def _finish_scale_note(self, ratio):
        if ratio in self._scale_play_active:
            return
        line, alpha = self._scale_play_items.pop(ratio)
        self.getPlotItem().removeItem(line)
        alpha._anim.valueChanged.disconnect()
        alpha._anim.finished.disconnect()
        alpha._anim.deleteLater()

    def _refresh_markers(self):
        if self._x is None:
            return
        target = self._snap if self._snap is not None else self._hl
        if target is not None:
            self._ring.setData([target], [self._marker_y_at(target)])
            self._ring.setVisible(True)
            if self._pulse.state() != QAbstractAnimation.Running:
                self._pulse.start()
        else:
            self._ring.setVisible(False)
            self._pulse.stop()
        if self._playing is not None:
            self._play_line.setPos(self._playing)
            self._play_dot.setData([self._playing], [self._y_at(self._playing)])

    def _pulse_step(self, t):
        s = math.sin(math.pi * float(t))
        self._ring.setSize(18 + 8 * s)
        self._ring.setPen(pg.mkPen(with_alpha(theme.BLUE, 0.95 - 0.55 * s), width=2.0))

    def _style_playing(self):
        a = self._play_alpha.value
        on = a > 0.01 and self._playing is not None
        self._play_line.setVisible(on)
        self._play_dot.setVisible(on)
        if on:
            self._play_line.setPen(pg.mkPen(with_alpha(theme.GREEN, 0.75 * a), width=1.6))
            self._play_dot.setOpacity(a)

    # ── mouse ──────────────────────────────────────────────────────────────

    def _on_move(self, pos):
        if self._x is None or not self.vb.sceneBoundingRect().contains(pos):
            self.hideCrosshair()
            return
        x = self.vb.mapSceneToView(pos).x()
        k = self._minimum_near(x)
        snap = float(self._mx[k]) if k is not None else None
        if snap is not None:
            x, y = snap, float(self._my[k])
        else:
            i = int(np.argmin(np.abs(self._x - x)))
            x, y = float(self._x[i]), float(self._y[i])
        self._set_snap(snap)
        self._vline.setPos(x)
        self._vline.setVisible(True)
        jr = just_ratio(x)
        just = (f"<br><span style='color:{theme.MUTED}'>\u2248 {jr[0]}/{jr[1]}  {cents_text(jr[2])}</span>"
                if jr and abs(jr[2]) <= 12 else "")
        self._readout.setHtml(
            f"<div style='font-family:Consolas;font-size:11px;line-height:150%'>"
            f"<b style='color:{theme.BLUE}'>{x:.3f}</b> &nbsp;"
            f"<span style='color:{theme.MUTED}'>{ratio_to_cents(x):.0f}\u00a2</span><br>"
            f"<span style='color:{theme.SUBTEXT}'>{ratio_to_interval_name(x)}</span>{just}<br>"
            f"<span style='color:{diss_color(y).name()}'>diss {y:.3f}</span></div>")
        self._readout.setAnchor(_flip_anchor(self.vb, self.vb.mapViewToScene(QPointF(x, y))))
        self._readout.setPos(x, y)
        self._readout.setVisible(True)

    def _minimum_near(self, x):
        """Index of the minimum within the snap distance of *x*, or None."""
        if self._mx is None or not len(self._mx):
            return None
        k = int(np.argmin(np.abs(self._mx - x)))
        if abs(self._mx[k] - x) <= self.SNAP_PX * self.vb.viewPixelSize()[0] \
                and self._mx[k] <= self._xmax:
            return k
        return None

    def _toggle_scale_degree(self, pos):
        """Ctrl-click: a scale degree within the snap distance is the one to remove (the
        nearest, so a degree at any ratio can go); otherwise a nearby minimum, or the
        clicked ratio itself, is the one to add."""
        x = self.vb.mapSceneToView(pos).x()
        reach = self.SNAP_PX * self.vb.viewPixelSize()[0]
        if self._scale is not None:
            near = [r for r in self._scale.ratios if abs(r - x) <= reach]
            if near:
                self.scaleDegreeToggled.emit(float(min(near, key=lambda r: abs(r - x))))
                return
        k = self._minimum_near(x)
        self.scaleDegreeToggled.emit(float(self._mx[k]) if k is not None else float(x))

    def _on_click(self, ev):
        if ev.button() != Qt.LeftButton or ev.double():
            return
        if not self.vb.sceneBoundingRect().contains(ev.scenePos()):
            return
        if ev.modifiers() & Qt.ControlModifier:
            self._toggle_scale_degree(ev.scenePos())
            return
        x = self._snap if self._snap is not None else self.vb.mapSceneToView(ev.scenePos()).x()
        self.picked.emit(float(x))

    def leaveEvent(self, ev):
        self.hideCrosshair()
        super().leaveEvent(ev)

    def hideCrosshair(self):
        self._vline.setVisible(False)
        self._readout.setVisible(False)
        self._set_snap(None)


class OvertoneView(pg.PlotWidget):
    """Partials of the last sound on one log-frequency axis; partials of
    different voices that coincide get a ring."""

    WIDTHS = (6.0, 3.5, 1.8)          # nested so coinciding stems stay visible

    def __init__(self, parent=None):
        super().__init__(parent)
        pi = self.getPlotItem()
        pi.setMenuEnabled(False)
        pi.hideButtons()
        pi.setMouseEnabled(False, False)
        pi.hideAxis('left')
        pi.layout.setContentsMargins(4, 2, 10, 0)
        self._ref = None
        self._parts = []
        self._rings = []
        self._stems = []            # one stem plot per voice, reused while the count holds
        self._ring_item = None
        self._ticks = None
        self._grow = Tween(self, 1.0, 300, self._draw)
        self.apply_palette()

    def apply_palette(self):
        self.setBackground(theme.MANTLE)
        ax = self.getPlotItem().getAxis('bottom')
        ax.setPen(pg.mkPen(theme.BORDER))
        ax.setTextPen(pg.mkPen(theme.SUBTEXT))
        self._draw()

    def setVoices(self, voices, ref_freq, animate=False):
        """*voices*: list of (letter, spectrum, ratio). Returns the number of shared partials."""
        self._ref = ref_freq
        self._parts = []
        for letter, spec, ratio in voices:
            f = ref_freq * ratio * np.asarray(spec["freq"], dtype=float)
            a = np.abs(np.asarray(spec["amp"], dtype=float))
            a = a / a.max() if a.size and a.max() > 0 else a
            self._parts.append((letter, f, a))
        self._rings = shared_partials(voices, ref_freq)
        if animate:
            self._grow.set(0.0)
            self._grow.to(1.0)
        else:
            self._draw()
        return len(self._rings)

    def _draw(self):
        # Items are updated in place: a sweep redraws this many times a second.
        pi = self.getPlotItem()
        if not self._parts:
            pi.clear()
            self._stems, self._ring_item, self._ticks = [], None, None
            pi.hideAxis('bottom')
            msg = pg.TextItem("Play something to see how its partials line up",
                              anchor=(0.5, 0.5), color=theme.MUTED)
            pi.addItem(msg)
            msg.setPos(0.5, 0.5)
            pi.setXRange(0, 1, padding=0)
            pi.setYRange(0, 1, padding=0)
            return
        if len(self._stems) != len(self._parts):
            pi.clear()
            pi.showAxis('bottom')
            self._ring_item = pg.ScatterPlotItem(size=9, symbol='o',
                                                 brush=pg.mkBrush(0, 0, 0, 0))
            pi.addItem(self._ring_item)
            self._stems = [pi.plot([], []) for _ in self._parts]
        ref = self._ref
        g = self._grow.value

        def lx(f):
            return np.log2(np.asarray(f) / ref)

        self._ring_item.setData(x=[float(lx(f)) for f, _ in self._rings],
                                y=[(h + 0.12) * g for _, h in self._rings],
                                pen=pg.mkPen(with_alpha(theme.TEXT, g), width=1.4))
        for k, (stem, (letter, f, a)) in enumerate(zip(self._stems, self._parts)):
            color = QColor(VOICE_COLORS[letter])
            color.setAlpha(200)
            x = np.repeat(lx(f), 2)
            y = np.column_stack([np.zeros_like(a), a * g]).ravel()
            stem.setData(x, y, connect='pairs', pen=pg.mkPen(color, width=self.WIDTHS[min(k, 2)]))

        all_x = np.concatenate([lx(f) for _, f, _ in self._parts])
        lo, hi = float(all_x.min()), float(all_x.max())
        pad = max(0.08, 0.04 * (hi - lo))
        pi.setXRange(lo - pad, hi + pad, padding=0)
        pi.setYRange(0, 1.25, padding=0)
        octaves = range(int(np.floor(lo - pad)), int(np.ceil(hi + pad)) + 1)
        if self._ticks != (ref, octaves):
            self._ticks = (ref, octaves)
            pi.getAxis('bottom').setTicks([
                [(n, f"{ref * 2 ** n:.0f} Hz") for n in octaves],
                [(n + np.log2(h), "") for n in octaves for h in (1.25, 1.5, 1.75)],
            ])


class HeatmapView(MarkerMixin, pg.PlotWidget):
    """Triad space as an image with iso-contours, hover readout and glide."""

    picked = Signal(float, float)
    scrubStarted = Signal(float, float)
    scrubMoved = Signal(float, float)
    scrubEnded = Signal()
    hoveredTriad = Signal(object)

    SNAP_PX = 10

    def __init__(self, parent=None):
        self.vb = ScrubViewBox()
        super().__init__(parent, viewBox=self.vb,
                         axisItems={'bottom': RatioAxis('bottom'), 'left': RatioAxis('left')})
        pi = self.getPlotItem()
        pi.setMenuEnabled(False)
        pi.setAspectLocked(True)
        pi.hideButtons()
        # Headroom for the top tick label, matching the colour-bar strip beside the map.
        pi.layout.setContentsMargins(1, 10, 1, 1)

        self.img = SmoothImageItem()
        self.img.setAutoDownsample(True)
        pi.addItem(self.img)
        self._home_range = None
        self._resize_was_full = True
        # A resize drag fires many events; the range is refit once it settles.
        self._resize_timer = QTimer(self)
        self._resize_timer.setSingleShot(True)
        self._resize_timer.setInterval(60)
        self._resize_timer.timeout.connect(self._apply_resize)
        self._snapping = False
        self._at_home = True
        self.vb.sigResized.connect(lambda *_: self._on_resized())
        self.vb.sigRangeChanged.connect(lambda *_: QTimer.singleShot(0, self._snap_home))

        self._iso = []
        # Overlay stays white in both themes: minima sit in the dark end of the
        # colour map, so white reads better than the theme's text colour.
        self._dots = pg.ScatterPlotItem()
        pi.addItem(self._dots)
        self._ring = pg.ScatterPlotItem()
        self._ring.setZValue(1)
        pi.addItem(self._ring, ignoreBounds=True)
        self._play = pg.ScatterPlotItem()
        self._play.setZValue(2)
        pi.addItem(self._play, ignoreBounds=True)
        self._hline = pg.InfiniteLine(angle=0, movable=False)
        self._vline = pg.InfiniteLine(angle=90, movable=False)
        for item in (self._hline, self._vline):
            item.setVisible(False)
            pi.addItem(item, ignoreBounds=True)
        self._readout = pg.TextItem(anchor=(0, 1))
        self._readout.setVisible(False)
        self._readout.setZValue(50)
        pi.addItem(self._readout, ignoreBounds=True)

        self._labels = []
        self._x = self._y = self._z = None
        self._shown_z = self._shown_levels = None
        self._morph_from = self._morph_to = None
        self._morph_from_levels = self._morph_to_levels = None
        self._tri = (np.array([]), np.array([]))
        self._ring_size, self._ring_alpha = 20, 0.95
        self._init_markers(self.hoveredTriad)
        self._morph = progress_animation(self, 320, self._morph_step, QEasingCurve.OutCubic)
        self._place_timer = QTimer(self)
        self._place_timer.setSingleShot(True)
        self._place_timer.setInterval(60)
        self._place_timer.timeout.connect(self._place_labels)
        self.vb.sigRangeChanged.connect(lambda *_: self._place_timer.start())
        self.vb.sigResized.connect(lambda *_: self._place_timer.start())
        self.vb.scrubStarted.connect(lambda p: self._emit_scrub(p, self.scrubStarted))
        self.vb.scrubMoved.connect(lambda p: self._emit_scrub(p, self.scrubMoved))
        self.vb.scrubEnded.connect(self.scrubEnded.emit)

        self.apply_palette()
        self.scene().sigMouseClicked.connect(self._on_click)
        self.scene().sigMouseMoved.connect(self._on_move)

    def apply_palette(self):
        self.setBackground(theme.MANTLE)
        pi = self.getPlotItem()
        pi.setLabel('bottom', 'Voice B Ratio  (B / A)', color=theme.SUBTEXT, size='10pt')
        pi.setLabel('left', 'Voice C Ratio  (C / A)', color=theme.SUBTEXT, size='10pt')
        for axis in ('bottom', 'left'):
            ax = pi.getAxis(axis)
            ax.setPen(pg.mkPen(theme.BORDER))
            ax.setTextPen(pg.mkPen(theme.SUBTEXT))
        self.img.setColorMap(theme_cmap())
        self._refresh_dots()
        cross = pg.mkPen(255, 255, 255, 90, width=1, style=Qt.DashLine)
        self._hline.setPen(cross)
        self._vline.setPen(cross)
        box = QColor(theme.SURFACE)
        box.setAlpha(235)
        self._readout.fill = pg.mkBrush(box)
        self._readout.border = pg.mkPen(theme.PANEL)
        self._readout.setColor(theme.TEXT)
        self._refresh_markers()

    def setData(self, x, y, z, tri_x, tri_y, tri_z, levels=None, animate=False):
        """*levels* fixes the colour range (a running sweep); by default it spans *z*."""
        first_data = self._x is None
        same_grid = (self._x is not None and self._shown_z is not None
                     and self._shown_z.shape == z.shape
                     and np.array_equal(self._x, x) and np.array_equal(self._y, y))
        self._x, self._y, self._z = x, y, z
        self._tri = (np.asarray(tri_x), np.asarray(tri_y))
        target_levels = (tuple(float(value) for value in levels) if levels is not None else
                         (float(z.min()), float(z.max())))
        if animate and same_grid:
            self._morph_from = self._shown_z.copy()
            self._morph_to = np.asarray(z)
            self._morph_from_levels = self._shown_levels
            self._morph_to_levels = target_levels
            self._morph.stop()
            self._morph_step(0.0)
            self._morph.start()
        else:
            self._morph.stop()
            self._shown_z = np.asarray(z)
            self._shown_levels = target_levels
            self.img.setImage(self._shown_z, autoLevels=False)
            self.img.setLevels(self._shown_levels)
        self.img.setRect(QRectF(x[0], y[0], x[-1] - x[0], y[-1] - y[0]))
        self._limit_to_home()
        if first_data:
            self._show_home()

        pi = self.getPlotItem()
        n = len(tri_x)
        while len(self._labels) > n:
            pi.removeItem(self._labels.pop())
        while len(self._labels) < n:
            t = pg.TextItem(anchor=(0, 1), color='#ffffff', fill=pg.mkBrush(0, 0, 0, 130))
            t.setFont(QFont("Segoe UI", 7, QFont.Bold))
            pi.addItem(t, ignoreBounds=True)
            self._labels.append(t)
        for t, bx, cy in zip(self._labels, tri_x, tri_y):
            t.setText(f"{bx:.2f} \u00b7 {cy:.2f}")
            t.setPos(bx, cy)
        self._refresh_dots()
        self._refresh_markers()
        self._place_timer.start()

    def _morph_step(self, t):
        if self._morph_from is None or self._morph_to is None:
            return
        t = float(t)
        self._shown_z = self._morph_from + (self._morph_to - self._morph_from) * t
        self._shown_levels = tuple(
            start + (end - start) * t
            for start, end in zip(self._morph_from_levels, self._morph_to_levels))
        self.img.setImage(self._shown_z, autoLevels=False)
        self.img.setLevels(self._shown_levels)

    def showEvent(self, ev):
        super().showEvent(ev)
        if self._x is not None and self._at_home:
            self._limit_to_home()
            self._show_home()

    def setContours(self, contours):
        """*contours*: (scale, [QPainterPath per level]) from contour_paths(), or None to hide."""
        if contours is None:
            for item in self._iso:
                item.setVisible(False)
            return
        scale, paths = contours
        while len(self._iso) < len(paths):
            item = QGraphicsPathItem(self.img)
            item.setPen(pg.mkPen(255, 255, 255, 34, width=1))
            item.setZValue(5)
            self._iso.append(item)
        for item, path in zip(self._iso, paths):
            item.setPath(path)
            item.setTransform(QTransform.fromScale(scale, scale))
            item.setVisible(True)
        for item in self._iso[len(paths):]:
            item.setVisible(False)

    def _limit_to_home(self):
        """Zoom and pan freely, but never out past the default (Reset view) range."""
        home = self._home()
        if home is not None:
            self._home_range = home
            x0, x1, y0, y1 = home
            self.vb.setLimits(xMin=x0, xMax=x1, yMin=y0, yMax=y1)

    def _near_home(self, home):
        (x0, x1), (y0, y1) = self.vb.viewRange()
        return (x1 - x0 >= 0.98 * (home[1] - home[0])
                or y1 - y0 >= 0.98 * (home[3] - home[2]))

    def _show_home(self):
        x0, x1, y0, y1 = self._home_range
        self._snapping = True
        self.vb.setRange(xRange=(x0, x1), yRange=(y0, y1), padding=0)
        self._snapping = False
        self._at_home = True

    def _snap_home(self):
        # Square axes and the limits can leave a fully zoomed-out view a little short of
        # the Reset view; finish the job so the two always match.
        home = self._home_range
        if self._snapping or home is None or self._resize_timer.isActive():
            return
        self._at_home = self._near_home(home)
        if not self._at_home:
            return
        (x0, x1), (y0, y1) = self.vb.viewRange()
        if max(abs(x0 - home[0]), abs(x1 - home[1]), abs(y0 - home[2]),
               abs(y1 - home[3])) > 1e-6:
            self._show_home()

    def _on_resized(self):
        if not self._resize_timer.isActive():
            self._resize_was_full = self._at_home
        self._resize_timer.start()

    def _apply_resize(self):
        # Decided from before the resize: the resize itself may already have cropped it.
        was_full = self._resize_was_full
        self._limit_to_home()
        if was_full and self._home_range is not None:
            self._show_home()

    def _home(self):
        """The default (Reset view) range: the whole map, widened on one axis to the
        view's shape since the axes are kept to the same scale."""
        if self._x is None:
            return None
        x0, x1 = float(self._x[0]), float(self._x[-1])
        y0, y1 = float(self._y[0]), float(self._y[-1])
        box = self.vb.boundingRect()
        if box.width() <= 0 or box.height() <= 0:
            return x0, x1, y0, y1
        shape = box.width() / box.height()
        w, h = x1 - x0, y1 - y0
        if w / h < shape:
            extra = (h * shape - w) / 2
            x0, x1 = x0 - extra, x1 + extra
        else:
            extra = (w / shape - h) / 2
            y0, y1 = y0 - extra, y1 + extra
        return x0, x1, y0, y1

    def resetRange(self, animate=True):
        if self._x is None:
            return
        self._limit_to_home()
        x0, x1, y0, y1 = self._home()
        target = ((x0, x1), (y0, y1))
        if not animate:
            self.vb.setRange(xRange=target[0], yRange=target[1], padding=0)
            return
        start = tuple(tuple(r) for r in self.vb.viewRange())
        anim = progress_animation(
            self, 420, lambda t: _set_range_between(self.vb, start, target, float(t)),
            QEasingCurve.OutCubic)
        anim.start(QAbstractAnimation.DeleteWhenStopped)

    def _place_labels(self):
        """Try the four corners around each triad so labels don't cover each other."""
        if not self._labels:
            return
        placed = []
        tx, ty = self._tri
        for k, t in enumerate(self._labels):
            pt = self.vb.mapViewToScene(QPointF(float(tx[k]), float(ty[k])))
            br = t.textItem.boundingRect()
            w, h = br.width(), br.height()
            chosen = None
            for ax, ay in ((-0.06, 1.06), (1.06, 1.06), (-0.06, -0.06), (1.06, -0.06),
                           (-0.06, 2.1), (-0.06, -1.1)):
                rect = QRectF(pt.x() - ax * w, pt.y() - ay * h, w, h)
                if not any(rect.intersects(r) for r in placed):
                    chosen = ((ax, ay), rect)
                    break
            if chosen is None:
                chosen = ((-0.06, 1.06), QRectF(pt.x() + 0.06 * w, pt.y() - 1.06 * h, w, h))
            t.setAnchor(chosen[0])
            placed.append(chosen[1])

    def _inside(self, p):
        return (self._x is not None and self._x[0] <= p.x() <= self._x[-1]
                and self._y[0] <= p.y() <= self._y[-1])

    def _emit_scrub(self, p, signal):
        if self._x is None:
            return
        signal.emit(float(np.clip(p.x(), self._x[0], self._x[-1])),
                    float(np.clip(p.y(), self._y[0], self._y[-1])))

    def _z_at(self, bx, cy):
        bi = int(np.argmin(np.abs(self._x - bx)))
        ci = int(np.argmin(np.abs(self._y - cy)))
        return float(self._z[bi, ci])

    def _refresh_markers(self):
        target = self._snap if self._snap is not None else self._hl
        if target is not None:
            if self._pulse.state() != QAbstractAnimation.Running:
                self._pulse.start()
        else:
            self._pulse.stop()

        self._refresh_ring()
        self._style_playing()

    def _refresh_dots(self):
        spots = [{'pos': (float(bx), float(cy)), 'size': 12,
                  'pen': pg.mkPen('#ffffff', width=1.4), 'brush': pg.mkBrush(theme.YELLOW)}
                 for bx, cy in zip(*self._tri)]
        self._dots.setData(spots=spots)

    def _refresh_ring(self):
        target = self._snap if self._snap is not None else self._hl
        if target is not None:
            self._ring.setData(spots=[{
                'pos': (float(target[0]), float(target[1])),
                'size': self._ring_size,
                'pen': pg.mkPen(with_alpha(theme.BLUE, self._ring_alpha), width=2.0),
                'brush': pg.mkBrush(0, 0, 0, 0),
            }])
            self._ring.setVisible(True)
        else:
            self._ring.setData(spots=[])
            self._ring.setVisible(False)

    def _style_playing(self):
        alpha = self._play_alpha.value
        if self._playing is not None and alpha > 0.01:
            self._play.setData(spots=[{
                'pos': (float(self._playing[0]), float(self._playing[1])),
                'size': 12,
                'pen': pg.mkPen('#ffffff', width=1.4),
                'brush': pg.mkBrush(theme.GREEN),
            }])
            self._play.setOpacity(alpha)
            self._play.setVisible(True)
        else:
            self._play.setData(spots=[])
            self._play.setVisible(False)

    def _pulse_step(self, t):
        s = math.sin(math.pi * float(t))
        self._ring_size = 20 + 9 * s
        self._ring_alpha = 0.95 - 0.55 * s
        self._refresh_ring()

    def _nearest_triad(self, pos):
        """The best triad within SNAP_PX of scene point *pos*, or None."""
        tx, ty = self._tri
        best, best_d = None, self.SNAP_PX
        for bx, cy in zip(tx, ty):
            q = self.vb.mapViewToScene(QPointF(float(bx), float(cy)))
            d = math.hypot(q.x() - pos.x(), q.y() - pos.y())
            if d <= best_d:
                best, best_d = (float(bx), float(cy)), d
        return best

    def _on_move(self, pos):
        if self._z is None or not self.vb.sceneBoundingRect().contains(pos):
            self.hideCrosshair()
            return
        p = self.vb.mapSceneToView(pos)
        snap = self._nearest_triad(pos)
        if snap is None and not self._inside(p):
            self.hideCrosshair()
            return
        self._set_snap(snap)
        bx, cy = snap if snap is not None else (float(p.x()), float(p.y()))
        d = self._z_at(bx, cy)
        self._hline.setPos(cy)
        self._vline.setPos(bx)
        self._hline.setVisible(True)
        self._vline.setVisible(True)
        prop = triad_proportion(bx, cy, max_base=16, tol_cents=8)
        chord = (f" &nbsp;<span style='color:{theme.MUTED}'>\u2248 {prop[0]}:{prop[1]}:{prop[2]}</span>"
                 if prop else "")
        self._readout.setHtml(
            f"<div style='font-family:Consolas;font-size:11px;line-height:150%'>"
            f"<b style='color:{VOICE_COLORS['B']}'>B {bx:.3f}</b> &nbsp;"
            f"<b style='color:{VOICE_COLORS['C']}'>C {cy:.3f}</b><br>"
            f"<span style='color:{theme.SUBTEXT}'>{ratio_to_interval_name(bx)} \u00b7 "
            f"{ratio_to_interval_name(cy)}</span><br>"
            f"<span style='color:{diss_color(d).name()}'>diss {d:.3f}</span>{chord}</div>")
        self._readout.setAnchor(_flip_anchor(self.vb, self.vb.mapViewToScene(QPointF(bx, cy)), 220, 80))
        self._readout.setPos(bx, cy)
        self._readout.setVisible(True)

    def hideCrosshair(self):
        for item in (self._hline, self._vline, self._readout):
            item.setVisible(False)
        self._set_snap(None)

    def leaveEvent(self, ev):
        self.hideCrosshair()
        super().leaveEvent(ev)

    def _on_click(self, ev):
        if ev.button() != Qt.LeftButton or self._z is None or ev.double():
            return
        if not self.vb.sceneBoundingRect().contains(ev.scenePos()):
            return
        snap = self._nearest_triad(ev.scenePos())
        if snap is not None:
            self.picked.emit(*snap)
            return
        p = self.vb.mapSceneToView(ev.scenePos())
        if self._inside(p):
            self.picked.emit(float(p.x()), float(p.y()))


class ColorBarStrip(pg.GraphicsLayoutWidget):
    """Stand-alone dissonance colour bar, beside the surface and the heatmap alike."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.ci.layout.setContentsMargins(4, 10, 4, 10)
        self.bar = _dissonance_colorbar(values=(0.0, 1.0), colorMap=theme_cmap())
        self.addItem(self.bar)
        self.setFixedWidth(84)
        self.apply_palette()

    def setLevels(self, lo, hi):
        self.bar.setLevels((lo, hi))

    def apply_palette(self):
        self.setBackground(theme.MANTLE)
        _style_colorbar(self.bar, theme_cmap())


def _dissonance_colorbar(**kwargs):
    bar = pg.ColorBarItem(interactive=False, label='Sensory Dissonance (Normalized)', width=12, **kwargs)
    # Let the end tick labels draw into the margin instead of being hidden.
    bar.axis.setStyle(hideOverlappingLabels=False)
    return bar


def _style_colorbar(bar, cmap):
    bar.axis.setPen(pg.mkPen(theme.BORDER))
    bar.axis.setTextPen(pg.mkPen(theme.SUBTEXT))
    # ColorBarItem puts its tick values on one axis and the caption on the
    # opposite one, so the caption has to be recoloured separately.
    bar.getAxis('left').setLabel('Sensory Dissonance (Normalized)', color=theme.SUBTEXT)
    bar.setColorMap(cmap)


def theme_cmap():
    # Name comes from the active palette; pyqtgraph bundles magma and viridis.
    for name in (theme.CMAP, 'magma', 'CET-L8', 'CET-L16'):
        try:
            cmap = pg.colormap.get(name)
        except Exception:
            continue
        if cmap is not None:
            return cmap
    raise RuntimeError('pyqtgraph has no usable colormap installed')


def to_unit(values, axis):
    """Map *values* on the ratio *axis* to GL scene coordinates in [-1, 1]."""
    lo, hi = axis[0], axis[-1]
    return (np.asarray(values, dtype=float) - lo) / max(hi - lo, 1e-12) * 2.0 - 1.0


def nice_ticks(lo, hi, target=5):
    """Round values across [lo, hi] in steps of 1, 2, 2.5 or 5 times a power of ten,
    about *target* of them; shared by the 3D axes and the exported figures."""
    span = max(hi - lo, 1e-12)
    mag = 10 ** np.floor(np.log10(span / target))
    for m in (1, 2, 2.5, 5, 10):
        step = m * mag
        if span / step <= target + 1:
            break
    start = np.ceil(lo / step - 1e-9) * step
    return [round(v, 6) for v in np.arange(start, hi + step * 1e-6, step)]


def ratio_ticks(lo, hi, target=5):
    """nice_ticks along a ratio axis, keeping only values with at most three decimals."""
    return [v for v in nice_ticks(lo, hi, target) if _within_three_decimals(v)]


def contour_paths(z, levels=7, max_side=140):
    """Iso-contours of the smoothed surface as (scale, [QPainterPath per level]).

    pyqtgraph traces contours in Python, so this runs on the worker thread, on a grid
    capped at *max_side*; the smoothing removes finer detail than the cap anyway.
    """
    s = max(1, -(-max(z.shape) // max_side))
    smooth = pg.gaussianFilter(z, (1.6, 1.6))[::s, ::s]
    lo, hi = float(z.min()), float(z.max())
    return s, [pg.functions.isocurve(smooth, lo + (hi - lo) * frac, connected=True,
                                     extendToEdge=True, path=True)
               for frac in np.linspace(0.12, 0.9, levels)]
