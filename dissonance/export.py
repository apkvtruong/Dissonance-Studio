"""Publication figure export: rendering and the figure editor."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

from PySide6.QtCore import QMarginsF, QRectF, QSize, QSizeF, QTimer, QUrl, Qt
from PySide6.QtGui import (QColor, QDesktopServices, QFont, QFontMetricsF, QImage, QPageSize,
                           QPainter,
                           QPdfWriter)
from PySide6.QtSvg import QSvgGenerator
from PySide6.QtWidgets import (QApplication, QCheckBox, QDialog, QDoubleSpinBox,
                               QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
                               QPushButton, QScrollArea, QVBoxLayout, QWidget)

import pyqtgraph as pg

from .music import ratio_to_interval_name
from .plots import SmoothImageItem
from .widgets import DropDownCombo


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
)
FIGURE_DEFAULTS = {
    "curve": dict(title="", xlabel="Frequency Ratio",
                  ylabel="Sensory Dissonance (Normalized)", cbar="",
                  labels="Ratio", width=6.0, height=3.5),
    "heatmap": dict(title="", xlabel="Voice B Ratio  (B / A)",
                    ylabel="Voice C Ratio  (C / A)",
                    cbar="Sensory Dissonance (Normalized)",
                    labels="None", width=4.8, height=4.0),
}


def nice_ticks(lo, hi, target=5):
    """Round values across [lo, hi], about *target* of them (shared by colour bars)."""
    span = max(hi - lo, 1e-12)
    mag = 10 ** np.floor(np.log10(span / target))
    for m in (1, 2, 2.5, 5, 10):
        step = m * mag
        if span / step <= target + 1:
            break
    start = np.ceil(lo / step - 1e-9) * step
    return [round(v, 6) for v in np.arange(start, hi + step * 1e-6, step)]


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


def make_figure(kind, data, st, ppi):
    """Build a white print-styled plot, st['width'] x st['height'] inches at *ppi*.

    All sizes are given in points and converted here, because pyqtgraph pens are
    cosmetic: scaling a finished render up would thicken the text but not the lines.
    """
    pt = ppi / 72.0
    fam = st["font"]
    black = "#000000"

    def font(scale=1.0):
        f = QFont(fam)
        f.setPixelSize(max(1, round(st["size"] * scale * pt)))
        return f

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

    w = pg.PlotWidget(background="w")
    w.setFixedSize(round(st["width"] * ppi), round(st["height"] * ppi))
    w.setAntialiasing(True)
    w._keep = []
    pi = w.getPlotItem()
    pi.hideButtons()
    pi.setMenuEnabled(False)
    pi.setMouseEnabled(False, False)
    m = round(5 * pt)
    pi.layout.setContentsMargins(m, m, m, m)

    for name in ("left", "bottom", "top", "right"):
        if name in ("top", "right"):
            if not st["frame"]:
                pi.hideAxis(name)
                continue
            pi.showAxis(name)
        ax = pi.getAxis(name)
        style_axis(ax, values=name in ("left", "bottom"))
        skip_origin_tick(ax, ends=st["frame"])
        ax.setGrid(int(0.2 * 255) if st["grid"] and name in ("left", "bottom") else False)

    for name, key in (("bottom", "xlabel"), ("left", "ylabel")):
        if st[key].strip():
            pi.setLabel(name, st[key], **css)
        else:
            pi.getAxis(name).showLabel(False)
    if st["title"].strip():
        tpx = max(1, round(st["size"] * 1.15 * pt))
        pi.setTitle(f"<span style='font-family:{fam}'>{st['title']}</span>",
                    color=black, size=f"{tpx}px")
        # pyqtgraph pins the title row at 30 px regardless of font size.
        pi.titleLabel.setMaximumHeight(tpx * 1.8)
        pi.layout.setRowFixedHeight(0, tpx * 1.8)

    if kind == "curve":
        r, d = data["ratios_2d"], data["diss_2d"]
        x0, x1 = st["xmin"], st["xmax"]
        vis = (r >= x0) & (r <= x1)
        top = st["ymax"] if st["ymax"] > 0 else (
            float(d[vis].max()) * 1.05 if vis.any() else 1.0)
        extra = dict(fillLevel=0.0, brush=pg.mkBrush(0, 0, 0, 30)) if st["fill"] else {}
        pi.plot(r, d, pen=pg.mkPen(black, width=st["line"] * pt), **extra)

        mx, my = data["minima_x"], data["minima_y"]
        keep = (mx >= x0) & (mx <= x1)
        mx, my = mx[keep], my[keep]
        if st["markers"] and len(mx):
            pi.addItem(pg.ScatterPlotItem(x=mx, y=my, size=4.5 * pt,
                                          pen=pg.mkPen(black, width=0.5 * pt),
                                          brush=pg.mkBrush("#d55e00")))
        if st["labels"] != "None":
            for x, y in zip(mx, my):
                # Labels under a minimum near zero would fall off the axis.
                low = y < 0.15 * top
                t = pg.TextItem(_figure_label(x, st["labels"]), color=black,
                                anchor=(0.5, 1.2) if low else (0.5, -0.15),
                                fill=pg.mkBrush(255, 255, 255, 220) if low else None)
                t.setFont(font(0.8))
                t.setPos(x, y)
                pi.addItem(t, ignoreBounds=True)
        pi.setXRange(x0, x1, padding=0)
        pi.setYRange(0, top, padding=0)
        return w

    x, y, z = data["x_3d"], data["y_3d"], data["z_3d"]
    lo, hi = float(z.min()), float(z.max())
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
    if st["markers"] and len(tx):
        pi.addItem(pg.ScatterPlotItem(x=tx, y=ty, size=5 * pt,
                                      pen=pg.mkPen(black, width=0.5 * pt),
                                      brush=pg.mkBrush("#ffffff")))
    if st["labels"] != "None":
        for bx, cy in zip(tx, ty):
            t = pg.TextItem(triad_figure_label(bx, cy, st["labels"]), color=black,
                            anchor=(-0.08, 1.08), fill=pg.mkBrush(255, 255, 255, 210))
            t.setFont(font(0.75))
            t.setPos(bx, cy)
            pi.addItem(t, ignoreBounds=True)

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
    bar.axis.setStyle(hideOverlappingLabels=int(half) + 2)
    pi.layout.setContentsMargins(m, m + half, m, m)
    if st["cbar"].strip():
        bar.axis.setLabel(st["cbar"], **css)
    w._keep.append(bar)

    pi.setAspectLocked(st["square"])
    pi.setXRange(x[0], x[-1], padding=0)
    pi.setYRange(y[0], y[-1], padding=0)
    return w


def render_figure(kind, data, st, path):
    """Rebuild the figure natively at output resolution and write it to *path*."""
    fmt = st["fmt"]
    # Vector output is resolution-free; 96 keeps 1 px = 1/96 in so points stay exact.
    ppi = float(st["dpi"]) if fmt == "png" else SCREEN_DPI
    fig = make_figure(kind, data, st, ppi)
    fig.setAttribute(Qt.WA_DontShowOnScreen, True)
    fig.show()
    # Axes only grow to fit their tick text after a first paint, so paint twice.
    for _ in range(2):
        QApplication.processEvents()
        fig.grab()
    QApplication.processEvents()
    try:
        src = fig.viewport().rect()
        rect = QRectF(0, 0, src.width(), src.height())

        def paint(p):
            p.fillRect(rect, QColor("#ffffff"))
            fig.render(p, rect, src)

        write_device(path, fmt, src.width(), src.height(), ppi, st, paint)
    finally:
        fig.close()
        fig.deleteLater()


def write_device(path, fmt, w, h, ppi, st, paint):
    """Run *paint(painter)* on a w x h px canvas at *ppi* and save it as *fmt*."""
    def run(device):
        p = QPainter(device)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            paint(p)
        finally:
            p.end()

    if fmt == "png":
        image = QImage(w, h, QImage.Format_ARGB32)
        image.fill(QColor("#ffffff"))
        run(image)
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
        run(gen)
    elif fmt == "pdf":
        writer = QPdfWriter(str(path))
        writer.setResolution(int(ppi))
        writer.setPageSize(QPageSize(QSizeF(st["width"], st["height"]),
                                     QPageSize.Unit.Inch))
        writer.setPageMargins(QMarginsF(0, 0, 0, 0))
        run(writer)
    else:
        raise RuntimeError(f"unknown figure format {fmt!r}")


class FigureEditor(QDialog):
    """Live, true-size preview of a paper figure with editable text and style."""

    def __init__(self, kind, data, state, parent=None):
        super().__init__(parent)
        self.kind, self.data = kind, data
        self.state = dict(state)
        self.saved_path = None
        self.setWindowTitle(f"Figure editor \u2014 {kind}")
        avail = self.screen().availableGeometry()
        self.resize(min(1200, avail.width() - 60), min(760, avail.height() - 60))

        root = QHBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(12)

        left = QVBoxLayout()
        left.setSpacing(6)
        self.canvas = QScrollArea()
        self.canvas.setAlignment(Qt.AlignCenter)
        self.canvas.setStyleSheet("QScrollArea { background: #8a8a8a; border-radius: 8px; }")
        left.addWidget(self.canvas, 1)
        self.msg = QLabel()
        self.msg.setObjectName("hint")
        left.addWidget(self.msg)
        root.addLayout(left, 1)

        side = QWidget()
        form = QFormLayout(side)
        form.setContentsMargins(0, 0, 6, 0)
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(5)
        form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(side)
        scroll.setFixedWidth(330)
        right = QVBoxLayout()
        right.setSpacing(8)
        right.addWidget(scroll, 1)
        root.addLayout(right, 0)

        def section(text):
            lbl = QLabel(text)
            lbl.setObjectName("cardTitle")
            lbl.setContentsMargins(0, 8, 0, 0)
            form.addRow(lbl)

        self._widgets = {}
        self._build_form(form, section)

        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        save = QPushButton("Save\u2026")
        save.setObjectName("primary")
        save.setCursor(Qt.PointingHandCursor)
        save.clicked.connect(self._save)
        close = QPushButton("Close")
        close.setCursor(Qt.PointingHandCursor)
        close.clicked.connect(self.accept)
        buttons.addWidget(save, 1)
        buttons.addWidget(close, 0)
        right.addLayout(buttons)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(120)
        self._timer.timeout.connect(self._rebuild)
        self._rebuild()

    def _build_form(self, form, section):
        curve = self.kind == "curve"
        section("TEXT")
        form.addRow("Title", self._line("title"))
        form.addRow("X axis", self._line("xlabel"))
        form.addRow("Y axis", self._line("ylabel"))
        if not curve:
            form.addRow("Colour bar", self._line("cbar"))
        self._rich_text_tip(form)

        section("STYLE")
        form.addRow("Font", self._combo("font", FIG_FONTS))
        form.addRow("Font size (pt)", self._num("size", 5, 24, 0.5, 1))
        if curve:
            form.addRow("Line (pt)", self._num("line", 0.1, 6, 0.1, 2))
        form.addRow("Axes (pt)", self._num("axis", 0.1, 4, 0.1, 2))
        form.addRow("Ticks", self._combo("ticks_in", [("Inside", True), ("Outside", False)]))
        form.addRow(self._check("frame", "Box frame (top and right axes)"))
        form.addRow(self._check("grid", "Grid lines"))
        if curve:
            form.addRow(self._check("fill", "Shade under curve"))
            form.addRow(self._check("markers", "Mark minima"))
            form.addRow("Minima labels", self._combo(
                "labels", [(m, m) for m in FIG_LABEL_MODES]))
        else:
            form.addRow("Colour map", self._combo("cmap", FIG_CMAPS))
            form.addRow(self._check("contours", "Contour lines"))
            form.addRow(self._check("square", "Equal axis scaling"))
            form.addRow(self._check("markers", "Mark best triads"))
            form.addRow("Triad labels", self._combo(
                "labels", [(m, m) for m in FIG_LABEL_MODES]))

        if curve:
            section("RANGE")
            top = float(self.data["ratios_2d"][-1])
            form.addRow("X from", self._num("xmin", 0.5, top, 0.05, 3))
            form.addRow("X to", self._num("xmax", 0.5, top, 0.05, 3))
            form.addRow("Y max (0 = auto)", self._num("ymax", 0, 2, 0.05, 3))

        self._output_rows(form, section, "PNG resolution (dpi)")

    def _rich_text_tip(self, form):
        tip = QLabel("Rich text works: <i>…</i>, <sub>…</sub>, <sup>…</sup>")
        tip.setObjectName("hint")
        tip.setTextFormat(Qt.PlainText)
        form.addRow(tip)

    def _output_rows(self, form, section, dpi_label):
        section("OUTPUT")
        form.addRow("Width (in)", self._num("width", 1, 14, 0.1, 2))
        form.addRow("Height (in)", self._num("height", 1, 14, 0.1, 2))
        form.addRow("Format", self._combo("fmt", [(f[0], f[1]) for f in FIG_FORMATS]))
        form.addRow(dpi_label, self._num("dpi", 72, 1200, 50, 0))
        sizes = QLabel("Single column \u2248 3.5 in, double column \u2248 7 in")
        sizes.setObjectName("hint")
        form.addRow(sizes)

    # ── control factories ─────────────────────────────────────────────────

    def _set(self, key, value):
        self.state[key] = value
        self._timer.start()

    def _line(self, key):
        e = QLineEdit(self.state[key])
        e.textChanged.connect(lambda v: self._set(key, v))
        return e

    def _num(self, key, lo, hi, step, decimals):
        s = QDoubleSpinBox()
        s.setRange(lo, hi)
        s.setDecimals(decimals)
        s.setSingleStep(step)
        s.setButtonSymbols(QDoubleSpinBox.NoButtons)
        s.setValue(float(self.state[key]))
        s.valueChanged.connect(lambda v: self._set(key, v))
        self._widgets[key] = s
        return s

    def _check(self, key, text):
        c = QCheckBox(text)
        c.setChecked(bool(self.state[key]))
        c.toggled.connect(lambda v: self._set(key, v))
        return c

    def _combo(self, key, items):
        c = DropDownCombo()
        for label, value in items:
            c.addItem(label, value)
        c.setCurrentIndex(max(0, c.findData(self.state[key])))
        c.currentIndexChanged.connect(lambda _: self._set(key, c.currentData()))
        return c

    # ── preview / save ────────────────────────────────────────────────────

    def _valid(self):
        if self.kind == "curve" and self.state["xmin"] >= self.state["xmax"]:
            self.msg.setText("X from must be less than X to")
            return False
        return True

    def _rebuild(self):
        if not self._valid():
            return
        fig = make_figure(self.kind, self.data, self.state, SCREEN_DPI)
        old = self.canvas.takeWidget()
        if old is not None:
            old.deleteLater()
        self.canvas.setWidget(fig)
        self.msg.setText(f"Actual size preview \u00b7 {self.state['width']:g} \u00d7 "
                         f"{self.state['height']:g} in")

    def _save(self):
        if not self._valid():
            return
        fmt = self.state["fmt"]
        filt = next(f[2] for f in FIG_FORMATS if f[1] == fmt)
        path, _ = QFileDialog.getSaveFileName(
            self, "Save figure", f"dissonance_{self.kind}.{fmt}", filt)
        if not path:
            return
        if not path.lower().endswith("." + fmt):
            path += "." + fmt
        try:
            self._write(path)
        except Exception as exc:
            self.msg.setText(f"Save failed: {exc}")
            return
        self.saved_path = path
        self.msg.setText(f"Saved {Path(path).name}")

    def _write(self, path):
        render_figure(self.kind, self.data, self.state, path)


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
