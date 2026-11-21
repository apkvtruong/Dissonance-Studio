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
from .theme import diss_color, VOICE_COLORS, with_alpha
from .widgets import Tween


class SmoothImageItem(pg.ImageItem):
    """ImageItem drawn with bilinear filtering when scaled up."""

    def paint(self, p, *args):
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        super().paint(p, *args)


class ScrubViewBox(pg.ViewBox):
    """ViewBox where a left-drag glides the sound; Shift-drag or middle-drag pans."""

    scrubStarted = Signal(object)
    scrubMoved = Signal(object)
    scrubEnded = Signal()

    def __init__(self, corner_zoom=False, **kwargs):
        super().__init__(**kwargs)
        self.corner_zoom = corner_zoom
        self._scrubbing = False

    def scaleBy(self, s=None, center=None, x=None, y=None):
        # Corner zoom: wheel and right-drag zoom about the bottom-left, so only top and right move.
        if self.corner_zoom:
            r = self.targetRect().normalized()
            center = pg.Point(r.left(), r.top())
        super().scaleBy(s, center, x, y)

    def mouseDragEvent(self, ev, axis=None):
        if (axis is None and ev.button() == Qt.LeftButton
                and not ev.modifiers() & Qt.ShiftModifier):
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


class CurveView(pg.PlotWidget):
    """2D dissonance curve: crosshair readout, snapping to minima, glide, morphs."""

    picked = Signal(float)
    scrubStarted = Signal(float)
    scrubMoved = Signal(float)
    scrubEnded = Signal()
    hoveredMinimum = Signal(object)

    SNAP_PX = 10

    def __init__(self, parent=None):
        self.vb = ScrubViewBox(corner_zoom=True)
        super().__init__(parent, viewBox=self.vb)
        pi = self.getPlotItem()
        pi.setMenuEnabled(False)
        pi.setMouseEnabled(x=True, y=False)
        pi.hideButtons()
        # The view is always set explicitly; auto-range would show the margin past MAX RATIO.
        pi.disableAutoRange()

        self._curve = pi.plot([], [], fillLevel=0.0)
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

        self._vline = pg.InfiniteLine(angle=90, movable=False)
        self._vline.setVisible(False)
        pi.addItem(self._vline, ignoreBounds=True)
        self._readout = pg.TextItem(anchor=(0, 1))
        self._readout.setVisible(False)
        self._readout.setZValue(50)
        pi.addItem(self._readout, ignoreBounds=True)

        self._labels = []
        self._x = self._y = self._mx = self._my = None
        self._xmax = None
        self._shown_y = None
        self._from_y = self._to_y = None
        self._hl = None
        self._snap = None
        self._playing = None

        self._morph = QVariantAnimation(self)
        self._morph.setDuration(170)
        self._morph.setEasingCurve(QEasingCurve.OutCubic)
        self._morph.setStartValue(0.0)
        self._morph.setEndValue(1.0)
        self._morph.valueChanged.connect(self._morph_step)
        self._range_anim = QVariantAnimation(self)
        self._range_anim.setDuration(420)
        self._range_anim.setEasingCurve(QEasingCurve.OutCubic)
        self._range_anim.setStartValue(0.0)
        self._range_anim.setEndValue(1.0)
        self._range_anim.valueChanged.connect(self._range_step)
        self._range_from = self._range_to = None
        self._pulse = QVariantAnimation(self)
        self._pulse.setDuration(1100)
        self._pulse.setStartValue(0.0)
        self._pulse.setEndValue(1.0)
        self._pulse.setLoopCount(-1)
        self._pulse.valueChanged.connect(self._pulse_step)
        self._play_alpha = Tween(self, 0.0, 300, self._style_playing)

        self._place_timer = QTimer(self)
        self._place_timer.setSingleShot(True)
        self._place_timer.setInterval(20)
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

    def apply_palette(self):
        self.setBackground(theme.MANTLE)
        self.showGrid(x=True, y=True, alpha=theme.GRID_ALPHA)
        pi = self.getPlotItem()
        pi.setLabel('bottom', 'Frequency ratio  B / A', color=theme.SUBTEXT, size='10pt')
        pi.setLabel('left', 'Sensory dissonance (normalised)', color=theme.SUBTEXT, size='10pt')
        for axis in ('bottom', 'left'):
            ax = pi.getAxis(axis)
            ax.setPen(pg.mkPen(theme.BORDER))
            ax.setTextPen(pg.mkPen(theme.SUBTEXT))
            # Paper mode drops the sub-minor grid, which prints as noise.
            ax.setStyle(maxTickLevel=theme.TICK_LEVEL)

        fill = QColor(theme.BLUE)
        fill.setAlpha(32)
        self._curve.setPen(pg.mkPen(theme.BLUE, width=theme.PLOT_LW))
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

    def _y_at(self, x):
        y = self._shown_y if self._shown_y is not None else self._y
        return float(np.interp(x, self._x, y))

    def _rebuild_labels(self):
        pi = self.getPlotItem()
        n = 0 if self._mx is None else len(self._mx)
        self._dots.setData(self._mx if n else [], self._my if n else [])
        while len(self._labels) > n:
            pi.removeItem(self._labels.pop())
        while len(self._labels) < n:
            t = pg.TextItem(anchor=(0.5, 0.0), color=theme.YELLOW)
            t.setFont(QFont("Segoe UI", 7))
            pi.addItem(t, ignoreBounds=True)
            self._labels.append(t)
        for t, x, y in zip(self._labels, self._mx if n else [], self._my if n else []):
            t.setText(f"{ratio_to_interval_name(x)}\n{x:.3f}")
            t.setPos(x, y)
            t.setVisible(bool(x <= self._xmax))
        self._place_timer.start()

    def _place_labels(self):
        """Nudge minima labels (below first, then above) so none overlap."""
        if not self._labels or self._mx is None:
            return
        view = self.vb.sceneBoundingRect()
        placed = []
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

    def setViewRatioRange(self, xmax, animate=False):
        """Zoom to ratios 0.9..xmax and rescale y to what's actually visible."""
        if self._x is None or not len(self._x):
            return
        visible = self._y[self._x <= xmax]
        top = float(np.max(visible)) if len(visible) else float(np.max(self._y))
        xr, yr = (float(self._x[0]), float(xmax)), (0.0, top * 1.08)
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
        t = float(t)
        (fx, fy), (tx, ty) = self._range_from, self._range_to
        self.vb.setRange(xRange=(fx[0] + (tx[0] - fx[0]) * t, fx[1] + (tx[1] - fx[1]) * t),
                         yRange=(fy[0] + (ty[0] - fy[0]) * t, fy[1] + (ty[1] - fy[1]) * t),
                         padding=0)

    def _fit_y(self):
        (x0, x1), _ = self.vb.viewRange()
        vis = self._y[(self._x >= x0) & (self._x <= x1)]
        top = float(np.max(vis)) if len(vis) else float(np.max(self._y))
        self.setYRange(0, top * 1.08, padding=0)

    # ── highlight, playing marker ──────────────────────────────────────────

    def setHighlight(self, x):
        self._hl = x
        self._refresh_markers()

    def setPlaying(self, x):
        if x is None:
            self._play_alpha.to(0.0, 420)
            return
        self._playing = float(x)
        self._refresh_markers()
        self._play_alpha.to(1.0, 120)

    def _refresh_markers(self):
        if self._x is None:
            return
        target = self._snap if self._snap is not None else self._hl
        if target is not None:
            self._ring.setData([target], [self._y_at(target)])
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
        snap = None
        if self._mx is not None and len(self._mx):
            k = int(np.argmin(np.abs(self._mx - x)))
            px_w = self.vb.viewPixelSize()[0]
            if abs(self._mx[k] - x) <= self.SNAP_PX * px_w and self._mx[k] <= self._xmax:
                snap = float(self._mx[k])
        if snap is not None:
            x, y = snap, float(self._my[k])
        else:
            i = int(np.argmin(np.abs(self._x - x)))
            x, y = float(self._x[i]), float(self._y[i])
        if snap != self._snap:
            self._snap = snap
            self.hoveredMinimum.emit(snap)
            self._refresh_markers()
        self._vline.setPos(x)
        self._vline.setVisible(True)
        jr = just_ratio(x)
        just = (f"<br><span style='color:{theme.MUTED}'>\u2248 {jr[0]}/{jr[1]}  {cents_text(jr[2])}</span>"
                if jr and abs(jr[2]) <= 12 else "")
        self._readout.setHtml(
            f"<div style='font-family:Consolas;font-size:11px;line-height:150%'>"
            f"<b style='color:{theme.BLUE}'>{x:.4f}</b> &nbsp;"
            f"<span style='color:{theme.MUTED}'>{ratio_to_cents(x):.0f}\u00a2</span><br>"
            f"<span style='color:{theme.SUBTEXT}'>{ratio_to_interval_name(x)}</span>{just}<br>"
            f"<span style='color:{diss_color(y).name()}'>diss {y:.3f}</span></div>")
        self._readout.setAnchor(_flip_anchor(self.vb, self.vb.mapViewToScene(QPointF(x, y))))
        self._readout.setPos(x, y)
        self._readout.setVisible(True)

    def _on_click(self, ev):
        if ev.button() != Qt.LeftButton or ev.double():
            return
        if not self.vb.sceneBoundingRect().contains(ev.scenePos()):
            return
        x = self._snap if self._snap is not None else self.vb.mapSceneToView(ev.scenePos()).x()
        self.picked.emit(float(x))

    def leaveEvent(self, ev):
        self.hideCrosshair()
        super().leaveEvent(ev)

    def hideCrosshair(self):
        self._vline.setVisible(False)
        self._readout.setVisible(False)
        if self._snap is not None:
            self._snap = None
            self.hoveredMinimum.emit(None)
            self._refresh_markers()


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
        pi = self.getPlotItem()
        pi.clear()
        if not self._parts:
            pi.hideAxis('bottom')
            msg = pg.TextItem("Play something to see how its partials line up",
                              anchor=(0.5, 0.5), color=theme.MUTED)
            pi.addItem(msg)
            msg.setPos(0.5, 0.5)
            pi.setXRange(0, 1, padding=0)
            pi.setYRange(0, 1, padding=0)
            return
        pi.showAxis('bottom')
        ref = self._ref
        g = self._grow.value

        def lx(f):
            return np.log2(np.asarray(f) / ref)

        for f, h in self._rings:
            pi.addItem(pg.ScatterPlotItem(
                x=[float(lx(f))], y=[(h + 0.12) * g], size=9, symbol='o',
                pen=pg.mkPen(with_alpha(theme.TEXT, g), width=1.4), brush=pg.mkBrush(0, 0, 0, 0)))

        for k, (letter, f, a) in enumerate(self._parts):
            color = QColor(VOICE_COLORS[letter])
            color.setAlpha(200)
            x = np.repeat(lx(f), 2)
            y = np.column_stack([np.zeros_like(a), a * g]).ravel()
            pi.plot(x, y, connect='pairs', pen=pg.mkPen(color, width=self.WIDTHS[min(k, 2)]))

        all_x = np.concatenate([lx(f) for _, f, _ in self._parts])
        lo, hi = float(all_x.min()), float(all_x.max())
        pad = max(0.08, 0.04 * (hi - lo))
        pi.setXRange(lo - pad, hi + pad, padding=0)
        pi.setYRange(0, 1.25, padding=0)
        octaves = range(int(np.floor(lo - pad)), int(np.ceil(hi + pad)) + 1)
        pi.getAxis('bottom').setTicks([
            [(n, f"{ref * 2 ** n:.0f} Hz") for n in octaves],
            [(n + np.log2(h), "") for n in octaves for h in (1.25, 1.5, 1.75)],
        ])


class HeatmapView(pg.PlotWidget):
    """Triad space as an image with iso-contours, hover readout and glide."""

    picked = Signal(float, float)
    scrubStarted = Signal(float, float)
    scrubMoved = Signal(float, float)
    scrubEnded = Signal()
    hoveredTriad = Signal(object)

    SNAP_PX = 10

    def __init__(self, parent=None):
        self.vb = ScrubViewBox()
        super().__init__(parent, viewBox=self.vb)
        pi = self.getPlotItem()
        pi.setMenuEnabled(False)
        pi.setAspectLocked(True)
        pi.hideButtons()
        # Headroom so the top colour-bar tick label isn't clipped by the widget edge.
        pi.layout.setContentsMargins(1, 10, 1, 1)

        self.cmap = theme_cmap()
        self.img = SmoothImageItem()
        self.img.setColorMap(self.cmap)
        pi.addItem(self.img)

        self.bar = _dissonance_colorbar(colorMap=self.cmap)
        self.bar.setImageItem(self.img, insert_in=pi)

        self._iso = []
        # Overlay stays white in both themes: minima sit in the dark end of the
        # colour map, so white reads better than the theme's text colour.
        self._dots = pg.ScatterPlotItem(size=12, pen=pg.mkPen('#ffffff', width=1.4),
                                        brush=pg.mkBrush(theme.YELLOW))
        pi.addItem(self._dots)
        self._ring = pg.ScatterPlotItem(size=24, brush=pg.mkBrush(0, 0, 0, 0))
        self._play = pg.ScatterPlotItem(size=18, brush=pg.mkBrush(0, 0, 0, 0))
        self._hline = pg.InfiniteLine(angle=0, movable=False)
        self._vline = pg.InfiniteLine(angle=90, movable=False)
        for item in (self._ring, self._play, self._hline, self._vline):
            item.setVisible(False)
            pi.addItem(item, ignoreBounds=True)
        self._readout = pg.TextItem(anchor=(0, 1))
        self._readout.setVisible(False)
        self._readout.setZValue(50)
        pi.addItem(self._readout, ignoreBounds=True)

        self._labels = []
        self._x = self._y = self._z = None
        self._tri = (np.array([]), np.array([]))
        self._hl = None
        self._snap = None
        self._playing = None
        self._play_alpha = Tween(self, 0.0, 300, self._style_playing)
        self._pulse = QVariantAnimation(self)
        self._pulse.setDuration(1100)
        self._pulse.setStartValue(0.0)
        self._pulse.setEndValue(1.0)
        self._pulse.setLoopCount(-1)
        self._pulse.valueChanged.connect(self._pulse_step)
        self._place_timer = QTimer(self)
        self._place_timer.setSingleShot(True)
        self._place_timer.setInterval(20)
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
        pi.setLabel('bottom', 'Voice B ratio  (B / A)', color=theme.SUBTEXT, size='10pt')
        pi.setLabel('left', 'Voice C ratio  (C / A)', color=theme.SUBTEXT, size='10pt')
        for axis in ('bottom', 'left'):
            ax = pi.getAxis(axis)
            ax.setPen(pg.mkPen(theme.BORDER))
            ax.setTextPen(pg.mkPen(theme.SUBTEXT))
        self.cmap = theme_cmap()
        self.img.setColorMap(self.cmap)
        _style_colorbar(self.bar, self.cmap)
        self._dots.setBrush(pg.mkBrush(theme.YELLOW))
        cross = pg.mkPen(255, 255, 255, 90, width=1, style=Qt.DashLine)
        self._hline.setPen(cross)
        self._vline.setPen(cross)
        box = QColor(theme.SURFACE)
        box.setAlpha(235)
        self._readout.fill = pg.mkBrush(box)
        self._readout.border = pg.mkPen(theme.PANEL)
        self._readout.setColor(theme.TEXT)
        self._style_playing()

    def setData(self, x, y, z, tri_x, tri_y, tri_z):
        self._x, self._y, self._z = x, y, z
        self._tri = (np.asarray(tri_x), np.asarray(tri_y))
        self.img.setImage(z, autoLevels=False)
        self.img.setRect(QRectF(x[0], y[0], x[-1] - x[0], y[-1] - y[0]))
        lo, hi = float(z.min()), float(z.max())
        self.img.setLevels((lo, hi))
        self.bar.setLevels((lo, hi))

        pi = self.getPlotItem()
        n = len(tri_x)
        self._dots.setData(tri_x if n else [], tri_y if n else [])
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
        self._refresh_markers()
        self._place_timer.start()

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

    def resetRange(self, animate=True):
        if self._x is None:
            return
        target = ((float(self._x[0]), float(self._x[-1])), (float(self._y[0]), float(self._y[-1])))
        if not animate:
            self.vb.setRange(xRange=target[0], yRange=target[1], padding=0)
            return
        start = tuple(tuple(r) for r in self.vb.viewRange())
        anim = QVariantAnimation(self)
        anim.setDuration(420)
        anim.setEasingCurve(QEasingCurve.OutCubic)
        anim.setStartValue(0.0)
        anim.setEndValue(1.0)

        def step(t):
            t = float(t)
            (fx, fy), (tx, ty) = start, target
            self.vb.setRange(xRange=(fx[0] + (tx[0] - fx[0]) * t, fx[1] + (tx[1] - fx[1]) * t),
                             yRange=(fy[0] + (ty[0] - fy[0]) * t, fy[1] + (ty[1] - fy[1]) * t),
                             padding=0)

        anim.valueChanged.connect(step)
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

    def setHighlight(self, bc):
        self._hl = bc
        self._refresh_markers()

    def setPlaying(self, bc):
        if bc is None:
            self._play_alpha.to(0.0, 420)
            return
        self._playing = bc
        self._refresh_markers()
        self._play_alpha.to(1.0, 120)

    def _refresh_markers(self):
        target = self._snap if self._snap is not None else self._hl
        if target is not None:
            self._ring.setData([target[0]], [target[1]])
            self._ring.setVisible(True)
            if self._pulse.state() != QAbstractAnimation.Running:
                self._pulse.start()
        else:
            self._ring.setVisible(False)
            self._pulse.stop()
        if self._playing is not None:
            self._play.setData([self._playing[0]], [self._playing[1]])

    def _pulse_step(self, t):
        s = math.sin(math.pi * float(t))
        self._ring.setSize(20 + 9 * s)
        self._ring.setPen(pg.mkPen(255, 255, 255, int(240 - 140 * s), width=2.0))

    def _style_playing(self):
        a = self._play_alpha.value
        on = a > 0.01 and self._playing is not None
        self._play.setVisible(on)
        if on:
            self._play.setPen(pg.mkPen(with_alpha(theme.GREEN, a), width=2.4))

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

    def _set_snap(self, snap):
        if snap != self._snap:
            self._snap = snap
            self.hoveredTriad.emit(snap)
            self._refresh_markers()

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
        if self._snap is not None:
            self.picked.emit(*self._snap)
            return
        p = self.vb.mapSceneToView(ev.scenePos())
        if self._inside(p):
            self.picked.emit(float(p.x()), float(p.y()))


class ColorBarStrip(pg.GraphicsLayoutWidget):
    """Stand-alone dissonance colour bar styled like the heatmap's."""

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
    bar = pg.ColorBarItem(interactive=False, label='Sensory dissonance', width=12, **kwargs)
    # Let the end tick labels draw into the margin instead of being hidden.
    bar.axis.setStyle(hideOverlappingLabels=False)
    return bar


def _style_colorbar(bar, cmap):
    bar.axis.setPen(pg.mkPen(theme.BORDER))
    bar.axis.setTextPen(pg.mkPen(theme.SUBTEXT))
    # ColorBarItem puts its tick values on one axis and the caption on the
    # opposite one, so the caption has to be recoloured separately.
    bar.getAxis('left').setLabel('Sensory dissonance', color=theme.SUBTEXT)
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
