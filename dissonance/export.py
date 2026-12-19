"""Publication figure export: rendering and the figure editor."""

from __future__ import annotations

import subprocess
import sys
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import numpy as np

from PySide6.QtCore import QMarginsF, QPoint, QPointF, QRectF, QSize, QSizeF, QTimer, QUrl, Qt
from PySide6.QtGui import (QColor, QDesktopServices, QFont, QFontMetricsF, QImage, QPageSize,
                           QPainter,
                           QPdfWriter)
from PySide6.QtSvg import QSvgGenerator
from PySide6.QtWidgets import (QApplication, QCheckBox, QDialog, QDoubleSpinBox,
                               QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QLayout, QLineEdit, QScrollArea, QVBoxLayout, QWidget)

import pyqtgraph as pg

from . import theme
from .animation import (ANIM_FORMATS, ANIM_FPS, add_caption, caption_height, caption_text,
                        GIF_MAX_FPS, make_writer)
from .music import ratio_to_interval_name
from .scale import layout_name_rows, place_name_boxes, ScaleStore
from .scale_panel import ScaleControls
from .plots import nice_ticks, RatioAxis, SmoothImageItem
from .sweep import PARAM_NAMES
from .spectrum import WaveformPreview
from .sweep_panel import Scrubber, SHARED_SCALE_TIP, SweepForm
from .widgets import (Button, Card, crossfade, DropDownCombo, line_edit_height, NoWheelCombo,
                      SmoothScroller)


QWIDGET_MAX = 16777215      # Qt's QWIDGETSIZE_MAX, which PySide6 doesn't export
SCREEN_DPI = 96.0
FIG_FONTS = [("Serif \u2014 Times New Roman", "Times New Roman"),
             ("Sans \u2014 Arial", "Arial"),
             ("Sans \u2014 Calibri", "Calibri")]
FIG_CMAPS = [("Viridis", "viridis"), ("Cividis", "cividis"), ("Magma", "magma"),
             ("Inferno", "inferno"), ("Greyscale", "CET-L1")]
FIG_FORMATS = [("PDF \u2014 vector", "pdf", "PDF document (*.pdf)"),
               ("SVG \u2014 vector", "svg", "SVG vector (*.svg)"),
               ("PNG \u2014 raster", "png", "PNG image (*.png)")]
FIG_LABEL_MODES = ["None", "Ratio", "Interval name", "Both"]

FIGURE_COMMON = dict(
    font="Times New Roman", size=9.0, line=1.0, axis=0.8, ticks_in=True,
    frame=False, grid=False, fill=False, markers=True, cmap="viridis",
    contours=True, square=False, dpi=600, fmt="pdf", xmin=0.9, xmax=2.3, ymax=0.0,
    scale_overlay=True, scale_names=True, hide_axes=False,
)
FIGURE_DEFAULTS = {
    "curve": dict(title="", xlabel="Frequency Ratio",
                  ylabel="Sensory Dissonance (Normalized)", cbar="",
                  labels="Ratio", width=6.0, height=3.5),
    "waveform": dict(title="", xlabel="Cycles",
                     ylabel="Amplitude", width=6.0, height=2.8,
                     cycles=3),
    "heatmap": dict(title="", xlabel="Voice B Ratio  (B / A)",
                    ylabel="Voice C Ratio  (C / A)",
                    cbar="Sensory Dissonance (Normalized)",
                    labels="None", width=4.8, height=4.0),
}


def _figure_label(x, mode):
    name = ratio_to_interval_name(x)
    return {"Ratio": f"{x:.3f}", "Interval name": name}.get(mode, f"{name}\n{x:.3f}")


def triad_figure_label(bx, cy, mode, newline="\n"):
    ratios = f"{bx:.3f} : {cy:.3f}"
    if mode == "Ratio":
        return ratios
    names = f"{ratio_to_interval_name(bx)} \u00b7 {ratio_to_interval_name(cy)}"
    return names + newline + ratios if mode == "Both" else names


def _pad_axis_label(ax, gap):
    """Clear the axis title from the tick numbers; pyqtgraph reserves only 80 % of it."""
    def width():
        pg.AxisItem._updateWidth(ax)
        if ax.fixedWidth is None and ax.label.isVisible() and ax.style["showValues"]:
            w = ax.maximumWidth() + 0.2 * ax.label.boundingRect().height() + gap
            ax.setMaximumWidth(w)
            ax.setMinimumWidth(w)

    def height():
        pg.AxisItem._updateHeight(ax)
        if ax.fixedHeight is None and ax.label.isVisible() and ax.style["showValues"]:
            h = ax.maximumHeight() + 0.2 * ax.label.boundingRect().height() + gap
            ax.setMaximumHeight(h)
            ax.setMinimumHeight(h)

    ax._updateWidth = width
    ax._updateHeight = height


def leader_line(q, box, radius):
    """Ends of a short line from the edge of a marker at *q* to the nearest point of
    *box*, or None when the box already touches the marker."""
    c = QPointF(min(max(q.x(), box.left()), box.right()),
                min(max(q.y(), box.top()), box.bottom()))
    dx, dy = c.x() - q.x(), c.y() - q.y()
    d = (dx * dx + dy * dy) ** 0.5
    if d <= radius * 1.5:
        return None
    return QPointF(q.x() + dx / d * radius, q.y() + dy / d * radius), c


def _place_labels_apart(fig, pi, labels, marker=None, pt=1.0, leader="#000000", fixed=None):
    """Give each label the first of its anchors whose box stays in the plot and clears
    the labels already placed and the other markers; labels with no free spot are
    hidden. *fixed*, when given, places other text first and returns its boxes, which
    these labels then avoid. *labels* holds (TextItem, x, y, anchors) in priority order.

    *marker* is (ScatterPlotItem, xs, ys, size px, brush[, faded brush]). When some
    labels don't fit, the unlabelled markers shrink and fade (hollow by default) and
    every label gets a thin leader to its marker, so it's clear which label belongs to
    which. Boxes are in pixels, so this runs once the figure is laid out (and again if
    the plot area changes).
    """
    vb = pi.vb
    leaders = pg.PlotDataItem(pen=pg.mkPen(leader, width=0.5 * pt))
    pi.addItem(leaders, ignoreBounds=True)
    radius = marker[3] / 2 if marker is not None else 0.0
    dots = list(zip(marker[1], marker[2])) if marker is not None else []

    def place():
        view = vb.sceneBoundingRect()
        marks = []
        for x, y in dots:
            q = vb.mapViewToScene(QPointF(float(x), float(y)))
            marks.append(((float(x), float(y)),
                          QRectF(q.x() - radius, q.y() - radius, 2 * radius, 2 * radius)))
        placed, shown = (list(fixed()) if fixed else []), {}
        for t, x, y, anchors in labels:
            # A label sits right beside its own marker, so only the others are in the way.
            blocks = placed + [r for at, r in marks if at != (x, y)]
            pt_ = vb.mapViewToScene(QPointF(x, y))
            br = t.textItem.boundingRect()
            w, h = br.width(), br.height()
            t.setVisible(False)
            for ax, ay in anchors:
                if ax == 0.5:
                    # Slide a centred label sideways rather than lose it at an edge.
                    ax = float(np.clip(0.5, 1 - (view.right() - pt_.x()) / w,
                                       (pt_.x() - view.left()) / w))
                box = QRectF(pt_.x() - ax * w, pt_.y() - ay * h, w, h)
                if view.contains(box) and not any(box.intersects(r) for r in blocks):
                    t.setAnchor((ax, ay))
                    t.setVisible(True)
                    placed.append(box)
                    shown[(x, y)] = (pt_, box)
                    break
        lx, ly = [], []
        fig._label_shown = set(shown)
        if marker is not None:
            scatter, xs, ys, size, brush = marker[:5]
            keys = [(float(x), float(y)) for x, y in zip(xs, ys)]
            partial = len(shown) < len(keys)
            faded = marker[5] if len(marker) > 5 else pg.mkBrush(255, 255, 255, 0)
            scatter.setSize([size if not partial or k in shown else size * 0.7 for k in keys])
            scatter.setBrush([brush if not partial or k in shown else faded for k in keys])
            if partial:
                for q, box in shown.values():
                    ends = leader_line(q, box, radius)
                    if ends is not None:
                        for e in ends:
                            v = vb.mapSceneToView(e)
                            lx.append(v.x())
                            ly.append(v.y())
        leaders.setData(lx, ly, connect="pairs")

    fig._place_labels = place
    vb.sigResized.connect(lambda *_: place())
    vb.sigRangeChanged.connect(lambda *_: place())


SCALE_NAME_ROWS = 3
SCALE_GUIDE = "#8a8a8a"


def _scale_degrees(st, x0, x1):
    """The active scale's degrees inside the plotted range, or [] when it's hidden."""
    if not st.get("scale_overlay"):
        return []
    return [d for d in st.get("scale_degrees") or () if x0 <= d[0] <= x1]


def _scale_text(name):
    return " ".join(name.split())


def _scale_headroom(st, degrees, font, ppi):
    """Factor to raise the y axis by so the degree names fit above the curve."""
    if not degrees or not st.get("scale_names"):
        return 1.0
    fm = QFontMetricsF(font)
    plot_w = st["width"] * ppi * 0.85
    span = max(st["xmax"] - st["xmin"], 1e-9)
    items = [((r - st["xmin"]) / span * plot_w, fm.horizontalAdvance(_scale_text(n)) + 6)
             for r, n in degrees]
    rows = [k for k in layout_name_rows(items, gap=4.0, max_rows=SCALE_NAME_ROWS)
            if k is not None]
    used = (max(rows) + 1) if rows else 1
    frac = (used * fm.height() + 6) / (st["height"] * ppi * 0.75)
    return 1.0 / (1.0 - min(frac, 0.55))


def _add_scale_overlay(fig, pi, st, degrees, pt, font, marks):
    """Faint guide lines at *degrees*, and (unless hidden) their names in rows along the
    top of the plot, each in the first row where it clears the others and *marks* (marker
    boxes are looked up at layout time). Returns the placer, which returns the boxes used."""
    for ratio, _ in degrees:
        line = pg.InfiniteLine(pos=ratio, angle=90, movable=False,
                               pen=pg.mkPen(SCALE_GUIDE, width=0.6 * pt, style=Qt.DashLine))
        line.setZValue(-5)
        pi.addItem(line, ignoreBounds=True)
    fig._scale_shown, fig._scale_rects = [], []
    if not st.get("scale_names"):
        return None
    texts = []
    for ratio, name in degrees:
        t = pg.TextItem(_scale_text(name), color="#333333", anchor=(0.5, 0.0),
                        fill=pg.mkBrush(255, 255, 255, 235))
        t.setFont(font)
        t.setZValue(30)
        pi.addItem(t, ignoreBounds=True)
        texts.append((t, ratio))
    vb = pi.vb

    def place():
        view = vb.sceneBoundingRect()
        top = vb.viewRange()[1][1]
        blocks = [(b.left(), b.top(), b.right(), b.bottom()) for b in marks()]
        items = []
        for t, ratio in texts:
            t.setVisible(False)
            br = t.textItem.boundingRect()
            items.append((vb.mapViewToScene(QPointF(ratio, top)).x(), br.width(), br.height()))
        spots = place_name_boxes(items, (view.left(), view.top(), view.right(), view.bottom()),
                                 blocks, SCALE_NAME_ROWS)
        boxes, shown = [], []
        for (t, ratio), (px, w, h), spot in zip(texts, items, spots):
            if spot is None:
                continue
            t.setAnchor(((px - spot[0]) / w, -(spot[1] - view.top()) / h))
            t.setPos(ratio, top)
            t.setVisible(True)
            box = QRectF(spot[0], spot[1], w, h)
            boxes.append(box)
            shown.append((ratio, box))
        fig._scale_shown, fig._scale_rects = shown, boxes
        return boxes

    return place


def _label_order(points, st):
    """*points* ((key, x, y), best first) in labelling order: those the user picked by
    clicking first, then the rest; those the user hid are left out."""
    off, on = set(st.get("label_off", ())), set(st.get("label_on", ()))
    return ([p for p in points if p[0] in on]
            + [p for p in points if p[0] not in on and p[0] not in off])


def figure_font(st, pt, scale=1.0):
    """The figure's font at *scale* times its point size, *pt* pixels to the point."""
    f = QFont(st["font"])
    f.setPixelSize(max(1, round(st["size"] * scale * pt)))
    return f


def make_figure(kind, data, st, ppi):
    """Build a white print-styled plot, st['width'] x st['height'] inches at *ppi*.

    All sizes are given in points and converted here, because pyqtgraph pens are
    cosmetic: scaling a finished render up would thicken the text but not the lines.
    """
    pt = ppi / 72.0
    fam = st["font"]
    black = "#000000"
    font = partial(figure_font, st, pt)
    css = {"color": black, "font-size": f"{max(1, round(st['size'] * pt))}px",
           "font-family": fam}
    axis_pen = pg.mkPen(black, width=st["axis"] * pt)
    tick_len = round(3.5 * pt) * (-1 if st["ticks_in"] else 1)

    def style_axis(ax, values=True):
        ax.setPen(axis_pen)
        ax.setTextPen(pg.mkPen(black))
        ax.setTickFont(font())
        ax.setStyle(tickLength=tick_len, tickTextOffset=round(2.5 * pt),
                    showValues=values, maxTickLevel=1)
        _pad_axis_label(ax, round(3 * pt))

    def skip_origin_tick(ax, ends=False):
        """Drop the tick where this axis meets another (the origin, plus the far end with
        a box frame): two ticks at one corner draw a cross."""
        tick_values = ax.tickValues

        def without_corners(lo, hi, size):
            eps = abs(hi - lo) * 1e-6
            corners = (min(lo, hi), max(lo, hi)) if ends else (min(lo, hi),)
            return [(s, [v for v in vals if all(abs(v - c) > eps for c in corners)])
                    for s, vals in tick_values(lo, hi, size)]
        ax.tickValues = without_corners

    # Ratio axes (not the curve's dissonance axis) label at most three decimals.
    ratio_axes = {} if kind == "waveform" else {"bottom": RatioAxis("bottom")}
    if kind == "heatmap":
        ratio_axes["left"] = RatioAxis("left")
    w = pg.PlotWidget(background="w", axisItems=ratio_axes)
    w.setFixedSize(round(st["width"] * ppi), round(st["height"] * ppi))
    w.setAntialiasing(True)
    w._keep = []
    pi = w.getPlotItem()
    pi.hideButtons()
    pi.setMenuEnabled(False)
    pi.setMouseEnabled(False, False)
    m = round(5 * pt)
    pi.layout.setContentsMargins(m, m, m, m)

    hide_axes = st.get("hide_axes", False)
    waveform_axes_hidden = kind == "waveform" and hide_axes
    if hide_axes:
        pi.layout.setContentsMargins(0, 0, 0, 0)
    for name in ("left", "bottom", "top", "right"):
        if hide_axes:
            pi.hideAxis(name)
            continue
        if name in ("top", "right"):
            if not st["frame"]:
                pi.hideAxis(name)
                continue
            pi.showAxis(name)
        ax = pi.getAxis(name)
        style_axis(ax, values=name in ("left", "bottom"))
        skip_origin_tick(ax, ends=st["frame"])
        ax.setGrid(int(0.2 * 255) if st["grid"] and name in ("left", "bottom") else False)

    if not hide_axes:
        for name, key in (("bottom", "xlabel"), ("left", "ylabel")):
            if st[key].strip():
                pi.setLabel(name, st[key], **css)
            else:
                pi.getAxis(name).showLabel(False)
    if st["title"].strip() and not waveform_axes_hidden:
        tpx = max(1, round(st["size"] * 1.15 * pt))
        pi.setTitle(f"<span style='font-family:{fam}'>{st['title']}</span>",
                    color=black, size=f"{tpx}px")
        # pyqtgraph pins the title row at 30 px regardless of font size.
        pi.titleLabel.setMaximumHeight(tpx * 1.8)
        pi.layout.setRowFixedHeight(0, tpx * 1.8)

    if kind == "waveform":
        samples = np.asarray(data["samples"], dtype=float)
        if samples.ndim != 1 or samples.size < 2 or not np.isfinite(samples).all():
            raise ValueError("Waveform export requires at least two finite samples")
        cycles = float(st["cycles"])
        if not np.isfinite(cycles) or cycles <= 0:
            raise ValueError("Waveform cycles must be positive and finite")
        x = np.linspace(0.0, cycles, samples.size)
        if not waveform_axes_hidden:
            guide = pg.InfiniteLine(
                pos=0.0, angle=0, movable=False,
                pen=pg.mkPen("#888888", width=0.6 * pt, style=Qt.DashLine))
            pi.addItem(guide)
        pi.plot(x, samples, pen=pg.mkPen(black, width=st["line"] * pt))
        limit = data.get("amplitude_limit")
        limit = float(np.max(np.abs(samples))) if limit is None else float(limit)
        limit = limit if np.isfinite(limit) and limit > 0 else 1.0
        limit *= 1.05
        pi.setYRange(-limit, limit, padding=0)
        pi.setXRange(0.0, cycles, padding=0)
        return w

    if kind == "curve":
        r, d = data["ratios_2d"], data["diss_2d"]
        x0, x1 = st["xmin"], st["xmax"]
        vis = (r >= x0) & (r <= x1)
        top = st["ymax"] if st["ymax"] > 0 else (
            float(d[vis].max()) * 1.05 if vis.any() else 1.0)
        degrees = _scale_degrees(st, x0, x1)
        if st.get("ymax_auto", st["ymax"] <= 0):
            top *= _scale_headroom(st, degrees, font(0.75), ppi)
        extra = dict(fillLevel=0.0, brush=pg.mkBrush(0, 0, 0, 30)) if st["fill"] else {}
        pi.plot(r, d, pen=pg.mkPen(black, width=st["line"] * pt), **extra)

        mx, my = data["minima_x"], data["minima_y"]
        keep = (mx >= x0) & (mx <= x1)
        mx, my = mx[keep], my[keep]
        dots = None
        if st["markers"] and len(mx):
            brush = pg.mkBrush("#d55e00")
            scatter = pg.ScatterPlotItem(x=mx, y=my, size=4.5 * pt,
                                         pen=pg.mkPen(black, width=0.5 * pt), brush=brush)
            pi.addItem(scatter)
            dots = (scatter, mx, my, 4.5 * pt, brush)
        place_scale = None
        if degrees:
            radius = dots[3] / 2 if dots is not None else 0.0

            def marker_boxes():
                if dots is None:
                    return []
                vb = pi.vb
                out = []
                for x, y in zip(dots[1], dots[2]):
                    q = vb.mapViewToScene(QPointF(float(x), float(y)))
                    out.append(QRectF(q.x() - radius, q.y() - radius, 2 * radius, 2 * radius))
                return out

            place_scale = _add_scale_overlay(w, pi, st, degrees, pt, font(0.75), marker_boxes)
            if place_scale is not None and st["labels"] == "None":
                w._place_labels = place_scale
                pi.vb.sigResized.connect(lambda *_: place_scale())
                pi.vb.sigRangeChanged.connect(lambda *_: place_scale())
        if st["labels"] != "None":
            # Most consonant first, so if a label can't fit it's a less important one.
            points = [(round(float(mx[k]), 4), float(mx[k]), float(my[k]))
                      for k in np.argsort(my)]
            w._label_points = points
            labels = []
            for _, x, y in _label_order(points, st):
                t = pg.TextItem(_figure_label(x, st["labels"]), color=black,
                                fill=pg.mkBrush(255, 255, 255, 220))
                t.setFont(font(0.8))
                t.setPos(x, y)
                pi.addItem(t, ignoreBounds=True)
                # Below the dip first; above it when it's near the floor.
                below = [(0.5, -0.15), (0.5, -1.1)]
                above = [(0.5, 1.2), (0.5, 2.2)]
                labels.append((t, x, y, (above + below if y < 0.15 * top else below + above)
                               + [(-0.12, 0.5), (1.12, 0.5)]))
            _place_labels_apart(w, pi, labels, dots, pt, fixed=place_scale)
        pi.setXRange(x0, x1, padding=0)
        pi.setYRange(0, top, padding=0)
        return w

    x, y, z = data["x_3d"], data["y_3d"], data["z_3d"]
    # A sweep's frames share one colour range, so colours mean the same in each.
    levels = data.get("levels")
    lo, hi = levels if levels is not None else (float(z.min()), float(z.max()))
    cmap = pg.colormap.get(st["cmap"])
    img = SmoothImageItem()
    img.setImage(z, autoLevels=False)
    img.setLevels((lo, hi))
    img.setColorMap(cmap)
    img.setRect(QRectF(x[0], y[0], x[-1] - x[0], y[-1] - y[0]))
    pi.addItem(img)
    if st["contours"]:
        smooth = pg.gaussianFilter(z, (1.6, 1.6))
        for frac in np.linspace(0.12, 0.9, 7):
            iso = pg.IsocurveItem(data=smooth, level=lo + (hi - lo) * frac,
                                  pen=pg.mkPen(255, 255, 255, 110, width=0.4 * pt))
            iso.setParentItem(img)
            iso.setZValue(5)
            w._keep.append(iso)

    tx, ty = data["tri_vis"][0], data["tri_vis"][1]
    dots = None
    if st["markers"] and len(tx):
        brush = pg.mkBrush("#ffffff")
        scatter = pg.ScatterPlotItem(x=tx, y=ty, size=5 * pt,
                                     pen=pg.mkPen(black, width=0.5 * pt), brush=brush)
        pi.addItem(scatter)
        # Unlabelled triads fade rather than go hollow: a bare ring vanishes on dark colours.
        dots = (scatter, tx, ty, 5 * pt, brush, pg.mkBrush(255, 255, 255, 90))
    if st["labels"] != "None":
        points = [((round(float(bx), 4), round(float(cy), 4)), float(bx), float(cy))
                  for bx, cy in zip(tx, ty)]     # already best first
        w._label_points = points
        labels = []
        for _, bx, cy in _label_order(points, st):
            t = pg.TextItem(triad_figure_label(bx, cy, st["labels"]), color=black,
                            fill=pg.mkBrush(255, 255, 255, 210))
            t.setFont(font(0.75))
            t.setPos(bx, cy)
            pi.addItem(t, ignoreBounds=True)
            labels.append((t, float(bx), float(cy),
                           [(-0.08, 1.08), (1.08, 1.08), (-0.08, -0.08), (1.08, -0.08),
                            (0.5, 1.6), (0.5, -0.6)]))
        _place_labels_apart(w, pi, labels, dots, pt, leader="#ffffff")

    if not hide_axes:
        bar = pg.ColorBarItem(colorMap=cmap, values=(lo, hi), interactive=False,
                              width=max(4, round(9 * pt)))
        bar.setImageItem(img, insert_in=pi)
        for name in ("left", "top", "bottom"):
            bar.getAxis(name).setPen(axis_pen)
        style_axis(bar.axis)
        # Same design as the surface figure's bar: about five round values, ticks pointing out.
        bar.axis.setStyle(tickLength=round(3.5 * pt), maxTickLevel=0)
        bar.axis.setTicks([[(v, f"{v:g}") for v in nice_ticks(lo, hi, 5)], []])
        bar.axis.setWidth(None)
        # Room above the plot for the label of a tick at the very top of the bar, which
        # pyqtgraph must also be allowed to draw past the end of the axis.
        half = QFontMetricsF(font()).height() / 2
        pi.layout.setContentsMargins(m, m + half, m, m)
        if st["cbar"].strip():
            bar.axis.setLabel(st["cbar"], **css)
        w._keep.append(bar)

    pi.setAspectLocked(st["square"])
    pi.setXRange(x[0], x[-1], padding=0)
    pi.setYRange(y[0], y[-1], padding=0)
    return w


@contextmanager
def _laid_out(kind, data, st, ppi):
    """The figure built offscreen and laid out, ready to render."""
    fig = make_figure(kind, data, st, ppi)
    fig.setAttribute(Qt.WA_DontShowOnScreen, True)
    fig.show()
    # Axes only grow to fit their tick text after a first paint, so paint twice.
    for _ in range(2):
        QApplication.processEvents()
        fig.grab()
    QApplication.processEvents()
    place = getattr(fig, "_place_labels", None)
    if place is not None:
        place()
    try:
        yield fig
    finally:
        fig.close()
        fig.deleteLater()


def render_figure(kind, data, st, path):
    """Rebuild the figure natively at output resolution and write it to *path*."""
    fmt = st["fmt"]
    # Vector output is resolution-free; 96 keeps 1 px = 1/96 in so points stay exact.
    ppi = float(st["dpi"]) if fmt == "png" else SCREEN_DPI
    with _laid_out(kind, data, st, ppi) as fig:
        src = fig.viewport().rect()
        rect = QRectF(0, 0, src.width(), src.height())

        def paint(p):
            p.fillRect(rect, QColor("#ffffff"))
            fig.render(p, rect, src)

        write_device(path, fmt, src.width(), src.height(), ppi, st, paint)


def figure_image(kind, data, st, ppi):
    """The figure as a raster image at *ppi*, e.g. one frame of an animation."""
    with _laid_out(kind, data, st, ppi) as fig:
        src = fig.viewport().rect()
        return paint_image(src.width(), src.height(),
                           lambda p: fig.render(p, QRectF(0, 0, src.width(), src.height()), src))


def _paint(device, paint, smooth=True):
    """Run *paint(painter)* on *device* with antialiasing and, if *smooth*, smooth
    image scaling."""
    p = QPainter(device)
    try:
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        if smooth:
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        paint(p)
    finally:
        p.end()


def paint_image(w, h, paint, smooth=True):
    """A white w x h px image with *paint(painter)* run on it (see _paint)."""
    image = QImage(w, h, QImage.Format_ARGB32)
    image.fill(QColor("#ffffff"))
    _paint(image, paint, smooth)
    return image


def write_device(path, fmt, w, h, ppi, st, paint):
    """Run *paint(painter)* on a w x h px canvas at *ppi* and save it as *fmt*."""
    if fmt == "png":
        image = paint_image(w, h, paint)
        # DPI metadata only after painting: pyqtgraph axes lay out against the device DPI.
        dpm = round(ppi / 0.0254)
        image.setDotsPerMeterX(dpm)
        image.setDotsPerMeterY(dpm)
        if not image.save(str(path)):
            raise RuntimeError("Qt could not write the PNG")
    elif fmt == "svg":
        gen = QSvgGenerator()
        gen.setFileName(str(path))
        gen.setSize(QSize(w, h))
        gen.setViewBox(QRectF(0, 0, w, h))
        gen.setResolution(int(ppi))
        gen.setTitle("Dissonance Studio figure")
        _paint(gen, paint)
    elif fmt == "pdf":
        writer = QPdfWriter(str(path))
        writer.setResolution(int(ppi))
        writer.setPageSize(QPageSize(QSizeF(st["width"], st["height"]),
                                     QPageSize.Unit.Inch))
        writer.setPageMargins(QMarginsF(0, 0, 0, 0))
        _paint(writer, paint)
    else:
        raise RuntimeError(f"unknown figure format {fmt!r}")


def _invalidate(layout):
    """Drop cached size hints of a layout and all its nested layouts."""
    layout.invalidate()
    for i in range(layout.count()):
        sub = layout.itemAt(i).layout()
        if sub is not None:
            _invalidate(sub)


class _SideForm:
    """The figure editor's settings column: a card per section, each a grid of left-aligned
    labels beside their controls. addRow() takes QFormLayout's arguments; finish() gives
    every card (and any grid passed to align()) one label width, so the fields line up."""

    SPACING = 10

    def __init__(self, column):
        self._column = column
        self._grid = None
        self._row = 0
        self._labels = []
        self._grids = []

    def section(self, title):
        card = Card(title)
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(self.SPACING)
        grid.setVerticalSpacing(8)
        grid.setColumnStretch(1, 1)
        card.body.addLayout(grid)
        self._column.addWidget(card)
        self._grid, self._row = grid, 0
        self._grids.append(grid)
        return card

    def addRow(self, first, second=None, top=None):
        """A label and its control, or one widget or layout across the whole row. With
        *top* (a widget at the top of a taller *second*), the label lines up with it."""
        g, r = self._grid, self._row
        self._row += 1
        if second is None:
            span = (r, 0, 1, 2)
            (g.addLayout if isinstance(first, QLayout) else g.addWidget)(first, *span)
            return
        label = QLabel(first)
        label.setObjectName("fieldLabel")
        self._labels.append(label)
        if top is not None:
            top.ensurePolished()
            label.setMinimumHeight(top.sizeHint().height())
            g.addWidget(label, r, 0, Qt.AlignLeft | Qt.AlignTop)
        else:
            g.addWidget(label, r, 0, Qt.AlignLeft | Qt.AlignVCenter)
        (g.addLayout if isinstance(second, QLayout) else g.addWidget)(second, r, 1)

    def align(self, grid):
        """Line up another label column (an embedded form's) with the cards'."""
        self._grids.append(grid)

    def finish(self):
        width = max((lbl.sizeHint().width() for lbl in self._labels), default=0)
        for grid in self._grids:
            grid.setColumnMinimumWidth(0, width)
        self._column.addStretch(1)


class WaveformFrameSource:
    def __init__(self, sweep, spectrum, cycles=3):
        self.sweep, self.spectrum = sweep, spectrum
        self.cycles = cycles
        amps = list(spectrum["amp"])
        if sweep.param == "amp":
            i = sweep.partial
            amps[i] = max(abs(amps[i]), abs(sweep.start), abs(sweep.end))
        self.amplitude_limit = sum(abs(amp) for amp in amps)

    def set_cycles(self, cycles):
        self.cycles = int(cycles)

    def frame(self, _kind, t):
        freqs = list(self.spectrum["freq"])
        amps = list(self.spectrum["amp"])
        value = self.sweep.value_at(t)
        if self.sweep.param == "amp":
            amps[self.sweep.partial] = value
        else:
            freqs[self.sweep.partial] = value
        return {
            "samples": WaveformPreview.samples_for(
                freqs, amps, normalize=False, cycles=self.cycles),
            "amplitude_limit": self.amplitude_limit,
        }


class WaveformSweepSetup:
    params = ("amp", "freq")

    def __init__(self, spectrum, voice):
        self.fixed_voice = voice
        self.spectra = [None, None, None]
        self.spectra[voice] = {
            "freq": list(spectrum["freq"]),
            "amp": list(spectrum["amp"]),
        }

    def problem(self, sweep):
        if sweep.voice != self.fixed_voice:
            return f"Waveform sweep must target voice {'ABC'[self.fixed_voice]}"
        if sweep.param not in self.params:
            return "Waveform sweeps can change amplitude or pitch"
        spectrum = self.spectra[self.fixed_voice]
        if not 0 <= sweep.partial < len(spectrum["freq"]):
            return f"Voice {'ABC'[self.fixed_voice]} has no valid partials"
        return None

    def source(self, sweep, _shared):
        problem = self.problem(sweep)
        if problem:
            raise ValueError(problem)
        return WaveformFrameSource(sweep, self.spectra[self.fixed_voice])


class FigureEditor(QDialog):
    """Live, true-size preview of a paper figure with editable text and style.

    With *sweep_setup* (a SweepSetup: snapshotted voices and settings) the editor has its
    own sweep, starting from *sweep* and *shared*, which it can save as a GIF or MP4.
    The frame slider starts at *at* seconds and selects a frame for the preview and Save….
    Editing it never touches the live voices or sweep. *sweep_problem* says why there is
    no setup; the animation controls then stay disabled with that reason shown.
    """

    def __init__(self, kind, data, state, parent=None, at=0.0, scales=None,
                 scale_state=None, sweep_setup=None, sweep=None, shared=False,
                 sweep_problem=None):
        super().__init__(parent)
        self.kind, self.data = kind, data
        self.state = dict(state)
        self._scales, self._scale_state = scales, scale_state or {}
        self.saved_path = None
        self._setup = sweep_setup
        self._has_anim = sweep_setup is not None or bool(sweep_problem)
        self._start_sweep = sweep
        self._shared = bool(shared)
        self._frame_selected = False
        self.anim = None            # the FrameSource of a valid sweep, else None
        self._anim_problem = sweep_problem
        self._t = float(at)
        self._frame = (None, None)
        self._rendering = False
        self._cancel = False
        self.setWindowTitle(f"Figure editor \u2014 {kind}")
        root = QHBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(12)

        preview = QFrame()
        preview.setObjectName("card")
        left = QVBoxLayout(preview)
        left.setContentsMargins(12, 12, 12, 10)
        left.setSpacing(8)
        self.canvas = QScrollArea()
        self.canvas.setObjectName("figureCanvas")
        self.canvas.setAlignment(Qt.AlignCenter)
        # A neutral backdrop, so the white page reads as paper in either theme; its scroll
        # bars a shade darker, as the app's own would vanish into it.
        self.canvas.setStyleSheet(
            f"QScrollArea#figureCanvas {{ background: {theme.PANEL}; border-radius: 10px; }}"
            f"#figureCanvas QScrollBar::handle {{ background: {theme.BORDER}; }}"
            f"#figureCanvas QScrollBar::handle:hover {{ background: {theme.MUTED}; }}")
        left.addWidget(self.canvas, 1)
        self.msg = QLabel()
        self.msg.setObjectName("hint")
        self.msg.setWordWrap(True)
        left.addWidget(self.msg)
        root.addWidget(preview, 1)

        side = QWidget()
        side.setObjectName("plain")
        column = QVBoxLayout(side)
        column.setContentsMargins(0, 0, 6, 0)       # clear of the scroll bar
        column.setSpacing(10)
        form = _SideForm(column)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.viewport().setAutoFillBackground(False)
        right = QVBoxLayout()
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(10)
        right.addWidget(scroll, 1)
        root.addLayout(right, 0)

        self._widgets = {}
        self._side = side
        self._build_form(form, form.section)
        form.finish()
        scroll.setWidget(side)
        self._scroller = SmoothScroller(scroll)

        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        save = Button("Save\u2026", "ph.floppy-disk", kind="primary")
        save.clicked.connect(self._save)
        buttons.addWidget(save)
        if self._has_anim:
            self.btn_anim = Button("Save animation\u2026", "ph.film-strip")
            self.btn_anim.reserveTexts("Save animation\u2026", "Cancel")
            self.btn_anim.clicked.connect(self._save_animation)
            self.btn_anim.setEnabled(self._anim_ready())
            buttons.addWidget(self.btn_anim)
        buttons.addStretch(1)
        close = Button("Close", kind="ghost")
        close.clicked.connect(self.accept)
        buttons.addWidget(close)
        right.addLayout(buttons)
        self._buttons = (save, close)
        self._side_scroll, self._button_row = scroll, buttons
        self._fit_side()

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(120)
        self._timer.timeout.connect(self._rebuild)
        self._rebuild()
        self._preview_card, self._preview_layout, self._right = preview, left, right

    def _fit_window(self):
        """Fit the actual-size preview and the first two cards, within the screen."""
        if getattr(self, "_window_fitted", False):
            return
        self._window_fitted = True
        paper = self.canvas.widget()
        if paper is None:
            return
        pad = 16
        root, left = self.layout(), self._preview_layout
        margins, inset = root.contentsMargins(), left.contentsMargins()
        frame = 2 * (self._preview_card.frameWidth() + self.canvas.frameWidth())
        footer = self.msg.heightForWidth(paper.width() + 2 * pad)
        if footer < 0:
            footer = self.msg.sizeHint().height()
        preview_w = paper.width() + 2 * pad + inset.left() + inset.right() + frame
        preview_h = (paper.height() + 2 * pad + inset.top() + inset.bottom() + frame
                     + left.spacing() + footer)
        available = self.screen().availableGeometry()
        self.resize(
            min(preview_w + root.spacing() + self._side_scroll.width()
                + margins.left() + margins.right(), available.width() - 60),
            min(max(preview_h, self._initial_sidebar_height()) + margins.top() + margins.bottom(),
                available.height() - 60))

    def _initial_sidebar_height(self):
        scroll, column = self._side_scroll, self._side.layout()
        margins = column.contentsMargins()
        frame = 2 * scroll.frameWidth()
        # Reserve the scrollbar before measuring the cards' wrapped hints.
        width = (scroll.width() - frame - scroll.verticalScrollBar().sizeHint().width()
                 - margins.left() - margins.right())
        cards_height = 0
        for card in self._opening_cards:
            height = card.heightForWidth(width)
            cards_height += height if height >= 0 else card.sizeHint().height()
        viewport_height = margins.top() + cards_height + column.spacing() + margins.bottom()
        return (max(scroll.minimumSizeHint().height(), viewport_height + frame)
                + self._right.spacing() + self._button_row.sizeHint().height())

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Return, Qt.Key_Enter) and not event.modifiers():
            save = self._buttons[0]
            if save.isEnabled():
                save.click()
            event.accept()
            return
        super().keyPressEvent(event)

    def _fit_side(self):
        """Make the sidebar wide enough for every card beside the scroll bar, and for the
        buttons, so nothing is clipped or squeezed. Measured once styled, as the style
        sheet's fonts and padding change the sizes."""
        side, scroll = self._side, self._side_scroll
        for w in [side, scroll.verticalScrollBar()] + side.findChildren(QWidget):
            w.ensurePolished()
        if hasattr(self, "sweep_form"):
            # Segmented rows would squeeze below their labels, and the endpoints below
            # their piano buttons.
            self.sweep_form.param.setMinimumWidth(self.sweep_form.param.sizeHint().width())
            lay = self.sweep_form.layout()
            _invalidate(lay)
            self.sweep_form.setMinimumWidth(max(self.sweep_form.fields_width(),
                                                lay.minimumSize().width()))
        # Size hints were cached before the labels and forms were widened.
        for w in side.findChildren(QWidget) + [side]:
            if w.layout() is not None:
                _invalidate(w.layout())
        scroll.setFixedWidth(max(340, side.minimumSizeHint().width()
                                 + scroll.verticalScrollBar().sizeHint().width(),
                                 self._button_row.sizeHint().width()))

    def showEvent(self, ev):
        self._fit_side()
        self._align_spin_text()
        self._fit_window()
        super().showEvent(ev)

    def _align_spin_text(self):
        """Start the number fields' text where the text fields' starts: a spin box's inner
        edit adds its own inset on some platform styles."""
        if getattr(self, "_spin_aligned", False):
            return
        edits = [w for w in self._widgets.values() if type(w) is QLineEdit]
        spins = [w for w in self._widgets.values() if isinstance(w, QDoubleSpinBox)]
        if not edits or not spins:
            return
        self._spin_aligned = True

        def text_x(edit, host):
            pos = edit.cursorPosition()
            edit.setCursorPosition(0)
            x = edit.mapTo(host, QPoint(0, 0)).x() + edit.cursorRect().x()
            edit.setCursorPosition(pos)
            return x

        ref = edits[0]
        for s in spins:
            delta = text_x(s.lineEdit(), s) - text_x(ref, ref)
            if delta:
                # 9px: the fields' left padding in theme.QSS.
                s.setStyleSheet(f"QDoubleSpinBox {{ padding-left: {max(0, 9 - delta)}px; }}")

    def _build_form(self, form, section):
        curve = self.kind == "curve"
        waveform = self.kind == "waveform"
        line_plot = curve or waveform
        text_card = section("TEXT")
        form.addRow("Title", self._line("title"))
        form.addRow("X axis", self._line("xlabel"))
        form.addRow("Y axis", self._line("ylabel"))
        if not line_plot:
            form.addRow("Colour bar", self._line("cbar"))
        self._rich_text_tip(form)

        self._opening_cards = (text_card, section("STYLE"))
        form.addRow("Font", self._combo("font", FIG_FONTS))
        form.addRow("Font size (pt)", self._num("size", 5, 24, 0.5, 1))
        if line_plot:
            form.addRow("Line (pt)", self._num("line", 0.1, 6, 0.1, 2))
        form.addRow("Axes (pt)", self._num("axis", 0.1, 4, 0.1, 2))
        if self.kind == "heatmap":
            form.addRow("Colour map", self._combo("cmap", FIG_CMAPS))
        form.addRow("Ticks", self._combo("ticks_in", [("Inside", True), ("Outside", False)]))
        form.addRow(self._check("frame", "Box frame (top and right axes)"))
        form.addRow(self._check("grid", "Grid lines"))
        if curve:
            form.addRow(self._check("fill", "Shade under curve"))
            form.addRow(self._check("hide_axes", "Hide axes and labels"))
            form.addRow(self._check("markers", "Mark minima"))
            form.addRow("Minima labels", self._combo(
                "labels", [(m, m) for m in FIG_LABEL_MODES]))
        elif not waveform:
            form.addRow(self._check("contours", "Contour lines"))
            form.addRow(self._check("square", "Equal axis scaling"))
            form.addRow(self._check("hide_axes", "Hide axes and labels"))
            form.addRow(self._check("markers", "Mark best triads"))
            form.addRow("Triad labels", self._combo(
                "labels", [(m, m) for m in FIG_LABEL_MODES]))
        else:
            form.addRow(self._check("hide_axes", "Hide axes and labels"))
            section("RANGE")
            form.addRow("Cycles", self._num("cycles", 1, 20, 1, 0))

        if curve:
            self._scale_rows(form, section)
            section("RANGE")
            top = float(self.data["ratios_2d"][-1])
            form.addRow("X from", self._num("xmin", 0.5, top, 0.05, 3))
            form.addRow("X to", self._num("xmax", 0.5, top, 0.05, 3))
            form.addRow("Y max (0 = auto)", self._num("ymax", 0, 2, 0.05, 3))

        self._output_rows(form, section, "PNG resolution (dpi)")
        if self._has_anim:
            self._animation_rows(form, section)

    def _scale_rows(self, form, section):
        """Scale overlay for the figure only: it starts from the scale chosen in the app but
        changing it here leaves the app's alone."""
        section("SCALE OVERLAY")
        store = self._scales if self._scales is not None else ScaleStore(parent=self)
        self.scale_controls = ScaleControls(store, width=290, name_parent=self)
        # Fill the card like the fields above rather than keeping the popover's width.
        for w in (self.scale_controls.combo, self.scale_controls.note):
            w.setMinimumWidth(0)
            w.setMaximumWidth(QWIDGET_MAX)
        self.scale_controls.set_state(self._scale_state)
        self._scale_chosen(self.scale_controls.scale(), keep_display=True)
        self.scale_controls.scaleChanged.connect(self._scale_chosen)
        self.scale_controls.failed.connect(self.msg.setText)
        form.addRow("Scale", self.scale_controls, top=self.scale_controls.combo)
        form.addRow(self._check("scale_overlay", "Show scale lines"))
        form.addRow(self._check("scale_names", "Show scale degree names"))

    def _scale_chosen(self, scale, keep_display=False):
        self.state["scale_degrees"] = list(scale.degrees) if scale else []
        if keep_display:
            return
        if scale:
            self.state["scale_overlay"] = True
            self._widgets["scale_overlay"].setChecked(True)
        self._timer.start()

    def _rich_text_tip(self, form):
        tip = QLabel("Rich text works: <i>…</i>, <sub>…</sub>, <sup>…</sup>")
        tip.setObjectName("hint")
        tip.setTextFormat(Qt.PlainText)
        tip.setWordWrap(True)
        form.addRow(tip)

    def _output_rows(self, form, section, dpi_label):
        section("OUTPUT")
        form.addRow("Width (in)", self._num("width", 1, 14, 0.1, 2))
        form.addRow("Height (in)", self._num("height", 1, 14, 0.1, 2))
        form.addRow("Format", self._combo("fmt", [(f[0], f[1]) for f in FIG_FORMATS]))
        form.addRow(dpi_label, self._num("dpi", 72, 1200, 50, 0))
        sizes = QLabel("Single column \u2248 3.5 in, double column \u2248 7 in")
        sizes.setObjectName("hint")
        sizes.setWordWrap(True)
        form.addRow(sizes)

    def _animation_rows(self, form, section):
        section("ANIMATION")
        self.anim_info = QLabel()
        self.anim_info.setObjectName("hint")
        self.anim_info.setTextFormat(Qt.RichText)
        self.anim_info.setWordWrap(True)
        if self._setup is None:
            form.addRow(self.anim_info)
            self._update_anim_info()
            return
        options = {}
        if isinstance(self._setup, WaveformSweepSetup):
            options.update(params=self._setup.params, fixed_voice=self._setup.fixed_voice)
        self.sweep_form = SweepForm(field_width=80, **options)
        self.sweep_form.partial.setSizeAdjustPolicy(
            DropDownCombo.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.sweep_form.partial.setMinimumContentsLength(12)
        self.sweep_form.note.setWordWrap(True)
        self.sweep_form.setSpectra(self._setup.spectra)
        if not isinstance(self._setup, WaveformSweepSetup):
            self.sweep_form.setFundamental(self._setup.ref)
        start = self._start_sweep
        if start is not None:
            self.sweep_form.setSweep(start)
        form.addRow(self.sweep_form)
        form.align(self.sweep_form.layout().itemAt(0).layout())
        self.chk_shared = QCheckBox("Shared scale")
        self.chk_shared.setToolTip(SHARED_SCALE_TIP)
        self.chk_shared.setChecked(self._shared)
        form.addRow(self.chk_shared)
        loop = self._check("anim_bounce", "Loop")
        loop.setToolTip("Play the sweep forwards and then backwards for a smooth loop")
        form.addRow(loop)
        self.frame_slider = Scrubber()
        self.frame_slider.setToolTip("Select a sweep frame for the preview and Save\u2026")
        self.frame_slider.sliderPressed.connect(self._on_frame)
        self.frame_slider.valueChanged.connect(self._on_frame)
        self.frame_label = QLabel()
        self.frame_label.setObjectName("hint")
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(self.frame_slider, 1)
        row.addWidget(self.frame_label, 0)
        form.addRow("Frame", row)
        form.addRow("Format", self._combo("anim_fmt", [(f[0], f[1]) for f in ANIM_FORMATS]))
        form.addRow("Frame rate", self._combo("anim_fps", [(f"{v} fps", v) for v in ANIM_FPS]))
        form.addRow("Resolution (dpi)", self._num("anim_dpi", 50, 600, 25, 0))
        form.addRow("Caption", self._line("anim_caption"))
        tip = QLabel("{value} and {time} change in every frame; clear it for none")
        tip.setObjectName("hint")
        tip.setTextFormat(Qt.PlainText)
        tip.setWordWrap(True)
        form.addRow(tip)
        form.addRow(self.anim_info)
        self._sweep_changed(initial=True)
        self.sweep_form.changed.connect(self._sweep_changed)
        self.chk_shared.toggled.connect(lambda _: self._sweep_changed())

    # ── control factories ─────────────────────────────────────────────────

    def _set(self, key, value):
        self.state[key] = value
        if self.kind == "waveform" and key == "cycles":
            if "freq" in self.data and "amp" in self.data:
                self.data["samples"] = WaveformPreview.samples_for(
                    self.data["freq"], self.data["amp"], normalize=False, cycles=value)
            if isinstance(self.anim, WaveformFrameSource):
                self.anim.set_cycles(value)
            self._frame = (None, None)
        self._timer.start()

    def _line(self, key):
        e = QLineEdit(self.state[key])
        e.setCursorPosition(0)          # long labels show their start
        e.textChanged.connect(lambda v: self._set(key, v))
        self._widgets[key] = e
        return e

    def _num(self, key, lo, hi, step, decimals):
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setDecimals(decimals)
        s.setSingleStep(step)
        s.setButtonSymbols(QDoubleSpinBox.NoButtons)
        s.setFixedHeight(self._field_height())      # rows as tall as the text fields'
        s.setValue(float(self.state[key]))
        s.valueChanged.connect(lambda v: self._set(key, v))
        self._widgets[key] = s
        return s

    def _field_height(self):
        if not hasattr(self, "_field_h"):
            self._field_h = line_edit_height()
        return self._field_h

    def _check(self, key, text):
        c = QCheckBox(text)
        c.setChecked(bool(self.state[key]))
        c.toggled.connect(lambda v: self._set(key, v))
        self._widgets[key] = c
        return c

    def _combo(self, key, items):
        c = NoWheelCombo()
        for label, value in items:
            c.addItem(label, value)
        c.setCurrentIndex(max(0, c.findData(self.state[key])))
        c.currentIndexChanged.connect(lambda _: self._set(key, c.currentData()))
        self._widgets[key] = c
        return c

    # ── preview / save ────────────────────────────────────────────────────

    def _valid(self):
        if self.kind == "curve" and self.state["xmin"] >= self.state["xmax"]:
            self.msg.setText("X from must be less than X to")
            return False
        return True

    def _showing_frame(self):
        return self.anim is not None and self._frame_selected

    def _preview_data(self):
        """What the preview and Save… show: the chosen sweep frame, or the live analysis."""
        if not self._showing_frame():
            return self.data
        if self._frame[0] != self._t:
            self._frame = (self._t, self.anim.frame(self.kind, self._t))
        return self._frame[1]

    def _render_state(self, frames=None):
        """The style to draw with; for sweep frames (*frames*, by default when the preview
        shows one) the curve's auto y axis fits every frame."""
        st = dict(self.state)
        frames = self._showing_frame() if frames is None else frames
        if frames and self.anim is not None and self.kind == "curve" and st["ymax"] <= 0:
            st["ymax"] = self.anim.curve_top(st["xmin"], st["xmax"]) * 1.05
            st["ymax_auto"] = True
        return st

    def _rebuild(self):
        if not self._valid():
            return
        fig = make_figure(self.kind, self._preview_data(), self._render_state(), SCREEN_DPI)
        fig.scene().sigMouseClicked.connect(lambda ev, f=fig: self._toggle_label(f, ev))

        def swap():
            old = self.canvas.takeWidget()
            if old is not None:
                old.deleteLater()
            self.canvas.setWidget(fig)

        self._swap_preview(swap)
        self._show_size()

    def _swap_preview(self, change):
        """Apply *change* to the preview, dissolving into it, except while a frame is
        being scrubbed or the animation renders, where it should follow at once."""
        scrubbing = hasattr(self, "frame_slider") and self.frame_slider.isSliderDown()
        if scrubbing or self._rendering:
            change()
        else:
            crossfade(self.canvas, change, 160)

    def _toggle_label(self, fig, ev):
        """Clicking a marker in the preview hides its label, or shows it in preference
        to the others."""
        points = getattr(fig, "_label_points", None)
        if ev.button() != Qt.LeftButton or not points:
            return
        vb = fig.getPlotItem().vb
        pos = ev.scenePos()

        def dist(p):
            q = vb.mapViewToScene(QPointF(p[1], p[2]))
            return ((q.x() - pos.x()) ** 2 + (q.y() - pos.y()) ** 2) ** 0.5

        best = min(points, key=dist)
        if dist(best) > 10:
            return
        key = best[0]
        off = [k for k in self.state.get("label_off", []) if k != key]
        on = [k for k in self.state.get("label_on", []) if k != key]
        (off if (best[1], best[2]) in getattr(fig, "_label_shown", ()) else on).append(key)
        self.state["label_off"], self.state["label_on"] = off, on
        self._timer.start()

    def _show_size(self):
        tip = (" \u00b7 click a marker to show or hide its label"
               if self.kind in ("curve", "heatmap") and self.state["labels"] != "None" else "")
        self.msg.setText(f"Actual size preview \u00b7 {self.state['width']:g} \u00d7 "
                         f"{self.state['height']:g} in{tip}")
        if self._has_anim:
            self._update_anim_info()

    def _save(self):
        if not self._valid():
            return
        stem = f"dissonance_{self.kind}"
        if self.kind == "waveform":
            voice = str(self.data.get("voice", "A")).lower()
            stem = f"dissonance_waveform_voice_{voice}"
        path = self._save_path("Save figure", stem, self.state["fmt"],
                               FIG_FORMATS)
        if not path:
            return
        try:
            self._write(path)
        except Exception as exc:
            self.msg.setText(f"Save failed: {exc}")
            return
        self.saved_path = path
        self.msg.setText(f"Saved {Path(path).name}")

    def _save_path(self, title, stem, fmt, formats):
        """Ask where to save a *fmt* file (one of *formats*), adding the extension if it
        was left out; None if cancelled."""
        filt = next(f[2] for f in formats if f[1] == fmt)
        path, _ = QFileDialog.getSaveFileName(self, title, f"{stem}.{fmt}", filt)
        if not path:
            return None
        if not path.lower().endswith("." + fmt):
            path += "." + fmt
        return path

    def _write(self, path):
        render_figure(self.kind, self._preview_data(), self._render_state(), path)

    # ── animation ─────────────────────────────────────────────────────────

    def _sweep_changed(self, initial=False):
        """Rebuild the frames for the sweep now set up here (dropping any cached frame), or
        disable the animation, saying why, while the settings are invalid."""
        old = self.anim.sweep if self.anim is not None else self._start_sweep
        sweep = self.sweep_form.sweep()
        problem = self.sweep_form.error() if sweep is None else self._setup.problem(sweep)
        if initial and old is not None and self._setup.problem(old):
            # The form can't show the app's sweep as it is: say so rather than quietly
            # animate a different partial.
            sweep, problem = None, (f"the app's sweep doesn't fit these voices "
                                    f"({self._setup.problem(old)}); pick a partial here")
        if sweep is not None and problem is None:
            if not initial and old is not None:
                # Keep the frame at the same point of the sweep.
                f = self._t / old.duration if old.duration > 0 else 0.0
                self._t = min(max(f, 0.0), 1.0) * sweep.duration
            self._t = min(max(self._t, 0.0), sweep.duration)
            self.anim = self._setup.source(sweep, self.chk_shared.isChecked())
            if isinstance(self.anim, WaveformFrameSource):
                self.anim.set_cycles(self.state["cycles"])
            # A caption still at the old sweep's default follows the new sweep.
            if old is not None and self.state.get("anim_caption") == self._sweep_caption(old):
                caption = self._widgets["anim_caption"]
                caption.setText(self._sweep_caption(sweep))
                caption.setCursorPosition(0)
        else:
            self.anim = None
        self._anim_problem = problem
        self._frame = (None, None)
        self.frame_slider.setEnabled(self.anim is not None)
        if self.anim is not None:
            d = self.anim.sweep.duration
            self.frame_slider.setFraction(self._t / d if d > 0 else 0.0)
        self._update_frame_label()
        self._update_anim_info()
        if not initial:
            self._timer.start()

    def _sweep_caption(self, sweep):
        if isinstance(self._setup, WaveformSweepSetup):
            return (f"Partial {sweep.partial + 1} {PARAM_NAMES[sweep.param]} "
                    "= {value}")
        return sweep.caption()

    def _on_frame(self, *_):
        if self.anim is None:
            return
        self._t = self.frame_slider.fraction() * self.anim.sweep.duration
        self._frame_selected = True
        self._update_frame_label()
        self._timer.start()

    def _update_frame_label(self):
        if self.anim is None:
            self.frame_label.setText("\u2014")
            return
        sw = self.anim.sweep
        self.frame_label.setText(f"{self._t:.2f} s \u00b7 {sw.format_value(sw.value_at(self._t))}")

    def _fps(self):
        fps = int(self.state["anim_fps"])
        return min(fps, GIF_MAX_FPS) if self.state["anim_fmt"] == "gif" else fps

    def _frame_count(self):
        """(frames the animation would have, None), or (None, why it can't be counted)."""
        try:
            return self.anim.sweep.frame_count(self._fps(), self.state["anim_bounce"]), None
        except ValueError as exc:
            return None, str(exc)

    def _anim_ready(self):
        return self.anim is not None and self._frame_count()[1] is None

    def _update_anim_info(self):
        btn = getattr(self, "btn_anim", None)
        if btn is not None and not self._rendering:
            btn.setEnabled(self._anim_ready())
        n, problem = (None, None) if self.anim is None else self._frame_count()
        if self.anim is None or problem:
            self.anim_info.setText(f"<span style='color:{theme.RED}'>Animation unavailable: "
                                   f"{problem or self._anim_problem or 'no sweep set up'}"
                                   "</span>"
                                   + ("<br>The preview shows the current analysis."
                                      if self.anim is None and self._setup is not None
                                      else ""))
            return
        st, fps = self.state, self._fps()
        w, h = round(st["width"] * st["anim_dpi"]), round(st["height"] * st["anim_dpi"])
        text = f"{w} \u00d7 {h} px \u00b7 {n} frames at {fps} fps \u00b7 {n / fps:.1f} s"
        if fps < int(st["anim_fps"]):
            text += f"  (GIF plays at most {GIF_MAX_FPS} fps)"
        # A GIF holds every frame in memory until it's written.
        if st["anim_fmt"] == "gif" and n * w * h > 300e6:
            text += " \u00b7 long for a GIF: MP4 suits this better"
        self.anim_info.setText(text)

    def _palette_colors(self, st):
        """Colours a GIF's palette must keep: the whole colour map, for heatmaps and surfaces."""
        if self.kind in ("curve", "waveform"):
            return None
        return pg.colormap.get(st["cmap"]).map(np.linspace(0, 1, 256), mode="byte")[:, :3]

    def _frame_image(self, data, st, ppi, text):
        """One animation frame, with its caption below."""
        cap = caption_height(st, ppi, text)
        image = figure_image(self.kind, data, dict(st, height=st["height"] - cap / ppi), ppi)
        return add_caption(image, st, ppi, text, cap)

    def _prepare_frames(self):
        """Hook run before the frames are drawn (the surface fixes its layout here)."""

    def _finish_frames(self):
        """Hook run after the frames are drawn."""

    def _set_rendering(self, on):
        self._rendering, self._cancel = on, False
        self._side.setEnabled(not on)
        for b in self._buttons:
            b.setEnabled(not on)
        self.btn_anim.setText("Cancel" if on else "Save animation\u2026")
        self.btn_anim.setEnabled(on or self._anim_ready())

    def _save_animation(self):
        if self._rendering:
            self._cancel = True
            return
        if not self._valid():
            return
        n, problem = (None, self._anim_problem) if self.anim is None else self._frame_count()
        if problem or n is None:
            self.msg.setText(f"Animation unavailable: {problem}")
            return
        st = self._render_state(frames=True)
        fmt = st["anim_fmt"]
        path = self._save_path("Save animation", f"dissonance_{self.kind}_sweep", fmt,
                               ANIM_FORMATS)
        if not path:
            return
        sweep, fps, ppi = self.anim.sweep, self._fps(), float(st["anim_dpi"])
        times = sweep.iter_times(fps, st["anim_bounce"])
        writer = None
        self._set_rendering(True)
        try:
            # The dialog already asked about replacing it; the video encoder won't.
            Path(path).unlink(missing_ok=True)
            self._prepare_frames()
            for k, t in enumerate(times):
                if self._cancel:
                    break
                text = caption_text(st["anim_caption"], sweep, sweep.value_at(t), k / fps)
                image = self._frame_image(self.anim.frame(self.kind, t), st, ppi, text)
                if writer is None:
                    writer = make_writer(fmt, path, fps, image.width(), image.height(),
                                         self._palette_colors(st))
                writer.add(image)
                self.msg.setText(f"Rendering frame {k + 1} of {n}\u2026")
                QApplication.processEvents()
            if self._cancel:
                if writer is not None:
                    writer.abort()
                self.msg.setText("Animation cancelled")
                return
            writer.finish()
        except Exception as exc:
            if writer is not None:
                writer.abort()
            self.msg.setText(f"Save failed: {exc}")
            return
        finally:
            self._set_rendering(False)
            self._finish_frames()
        self.saved_path = path
        self.msg.setText(f"Saved {Path(path).name} \u00b7 {n} frames")

    def reject(self):
        # Closing mid-render cancels it first.
        if self._rendering:
            self._cancel = True
            return
        super().reject()


def safe_filename(text):
    keep = [ch if (ch.isalnum() or ch in "._-") else "_" for ch in text]
    return "".join(keep).strip("_") or "export"


def reveal_in_folder(path):
    """Open the folder holding *path* (selecting the file on Windows)."""
    path = Path(path).resolve()
    if sys.platform == "win32":
        subprocess.Popen(["explorer", "/select,", str(path)])
    else:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.parent)))
