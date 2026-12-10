"""Window that takes a voice's partials from a recording: range, spectrum and peak picks."""

from __future__ import annotations

import math

import numpy as np

from PySide6.QtCore import QRectF, QSize, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QFontMetricsF, QPainter
from PySide6.QtWidgets import (QAbstractSpinBox, QCheckBox, QDialog, QDoubleSpinBox,
                               QFrame, QHBoxLayout, QLabel, QScrollArea,
                               QSizePolicy, QSpinBox, QVBoxLayout, QWidget)

import pyqtgraph as pg

from . import recording as R
from . import theme
from .audio import SAMPLE_RATE, synthesize_multi
from .music import format_hz, format_ratio, note_text
from .theme import mono_font, with_alpha
from .widgets import Button, Card, line_edit_height, NoWheelCombo, rounded


_AXIS_W = 56        # px of each plot's left axis


def _style_plot(plot, bottom_label):
    plot.setBackground(theme.MANTLE)
    pi = plot.getPlotItem()
    pi.setMenuEnabled(False)
    pi.hideButtons()
    pi.setLabel('bottom', bottom_label, color=theme.SUBTEXT, size='9pt')
    for name in ('bottom', 'left'):
        ax = pi.getAxis(name)
        ax.setPen(pg.mkPen(theme.BORDER))
        ax.setTextPen(pg.mkPen(theme.SUBTEXT))
        ax.setStyle(maxTickLevel=theme.TICK_LEVEL)
    # The same left axis width in both plots, so their time and frequency axes line up.
    pi.getAxis('left').setWidth(_AXIS_W)
    return pi


class _PeakTable(QWidget):
    """The chosen partials, one row each; clicking a row makes it the reference (1)."""

    referenceChosen = Signal(int)

    COLUMNS = (("Hz", "20000.0"), ("Note", "C#10 +50\u00a2"), ("Ratio", "12.345"),
               ("Amp", "0.000"))
    PAD = 8

    def __init__(self, color, parent=None):
        super().__init__(parent)
        self.color = QColor(color)
        self.rows = []              # (hz text, note, ratio text, amp text, is reference)
        self._hover = -1
        self.setMouseTracking(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip("Click a partial to make it the reference (ratio 1)")
        fm = QFontMetricsF(mono_font(9))
        self._row_h = math.ceil(fm.height()) + 8
        self._widths = [math.ceil(fm.horizontalAdvance(sample)) + 2 * self.PAD
                        for _, sample in self.COLUMNS]
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def setRows(self, rows):
        self.rows = list(rows)
        self._hover = -1
        self.updateGeometry()
        self.update()

    def sizeHint(self):
        return QSize(sum(self._widths), self._row_h * (1 + max(1, len(self.rows))) + 4)

    def minimumSizeHint(self):
        return self.sizeHint()

    def _row_at(self, y):
        i = int(y // self._row_h) - 1
        return i if 0 <= i < len(self.rows) else -1

    def mouseMoveEvent(self, ev):
        i = self._row_at(ev.position().y())
        if i != self._hover:
            self._hover = i
            self.update()

    def leaveEvent(self, ev):
        self._hover = -1
        self.update()
        super().leaveEvent(ev)

    def mousePressEvent(self, ev):
        i = self._row_at(ev.position().y())
        if ev.button() == Qt.LeftButton and i >= 0:
            self.referenceChosen.emit(i)

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        h = self._row_h
        extra = max(0, self.width() - sum(self._widths))
        widths = list(self._widths)
        widths[1] += extra                      # the note column takes the spare room
        xs = np.cumsum([0] + widths[:-1])
        p.setFont(mono_font(8))
        p.setPen(QColor(theme.MUTED))
        for (title, _), x, w in zip(self.COLUMNS, xs, widths):
            p.drawText(QRectF(x + self.PAD, 0, w - 2 * self.PAD, h),
                       Qt.AlignVCenter | Qt.AlignLeft, title)
        p.setPen(QColor(theme.LINE))
        p.drawLine(0, h - 1, self.width(), h - 1)
        if not self.rows:
            p.setFont(self.font())
            p.setPen(QColor(theme.MUTED))
            p.drawText(QRectF(self.PAD, h, self.width() - self.PAD, h),
                       Qt.AlignVCenter | Qt.AlignLeft, "No peaks selected")
            return
        for i, row in enumerate(self.rows):
            top = h * (i + 1) + 2
            box = QRectF(0, top, self.width(), h - 2)
            if row[4]:
                p.fillPath(rounded(box, 6), with_alpha(self.color, 0.16))
            elif i == self._hover:
                p.fillPath(rounded(box, 6), QColor(theme.SURFACE))
            for k, (text, x, w) in enumerate(zip(row[:4], xs, widths)):
                bold = row[4] and k == 2
                p.setFont(mono_font(9, bold))
                p.setPen(QColor(theme.TEXT if k != 1 else theme.SUBTEXT))
                p.drawText(QRectF(x + self.PAD, top, w - 2 * self.PAD, h - 2),
                           Qt.AlignVCenter | Qt.AlignLeft, text)


class _SpectrumPlot(pg.PlotWidget):
    """Spectrum in dB on a log-frequency axis with clickable peak markers."""

    peakClicked = Signal(int, bool)         # index, right button
    thresholdMoved = Signal(float)

    TICKS = (20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000)
    HIT_PX = 12

    def __init__(self, color, parent=None):
        super().__init__(parent)
        self.color = QColor(color)
        pi = _style_plot(self, "Frequency (Hz)")
        pi.setLabel('left', 'Level (dB)', color=theme.SUBTEXT, size='9pt')
        pi.setMouseEnabled(x=True, y=False)
        pi.showGrid(x=True, y=True, alpha=theme.GRID_ALPHA)
        pi.getAxis('bottom').setTicks([
            [(math.log10(f), f"{f // 1000}k" if f >= 1000 else str(f)) for f in self.TICKS],
            [(math.log10(m * d), "") for d in (10, 100, 1000) for m in range(2, 10)
             if m not in (2, 5)]])
        self._curve = pi.plot([], [], pen=pg.mkPen(with_alpha(theme.SUBTEXT, 0.9), width=1.1),
                              fillLevel=-400, brush=with_alpha(theme.SUBTEXT, 0.08))
        self._threshold = pg.InfiniteLine(angle=0, movable=True,
                                          pen=pg.mkPen(with_alpha(theme.YELLOW, 0.75), width=1,
                                                       style=Qt.DashLine),
                                          hoverPen=pg.mkPen(theme.YELLOW, width=2))
        self._threshold.setToolTip("Peak threshold: drag to change it")
        self._threshold.sigPositionChangeFinished.connect(
            lambda line: self.thresholdMoved.emit(float(line.value())))
        pi.addItem(self._threshold, ignoreBounds=True)
        self._dots = pg.ScatterPlotItem()
        self._dots.setZValue(10)
        pi.addItem(self._dots)
        self._labels = []
        self._shown = []
        self._xy = np.zeros((0, 2))
        self.scene().sigMouseClicked.connect(self._on_click)
        vb = pi.getViewBox()
        vb.sigRangeChanged.connect(lambda *_: self._place_labels())
        vb.sigResized.connect(lambda *_: self._place_labels())

    def setThreshold(self, db):
        self._threshold.setValue(db)
        self._threshold.setBounds((-120, -3))
        bottom = min(db, -40) - 15
        step = 10 if bottom > -80 else 20
        self.getPlotItem().getAxis('left').setTicks(
            [[(v, str(v)) for v in range(0, int(bottom) - 1, -step)], []])
        self.getPlotItem().setYRange(bottom, 14, padding=0)

    def setSpectrum(self, freqs, levels, nyquist, view=None):
        """*levels* are dB; *view* (lo Hz, hi Hz) resets the visible frequencies."""
        x = np.log10(np.maximum(freqs, 1e-9))
        self._curve.setData(x, np.maximum(levels, -400))
        self.getPlotItem().getViewBox().setLimits(xMin=math.log10(R.MIN_HZ),
                                                  xMax=math.log10(nyquist))
        if view is not None:
            lo, hi = (math.log10(max(R.MIN_HZ, view[0])), math.log10(min(nyquist, view[1])))
            self.getPlotItem().setXRange(lo, hi, padding=0)

    def setPeaks(self, peaks, selected, reference, ratios):
        """*peaks* (Peak), *selected* indices, *reference* index or None, ratio by index."""
        xs = np.array([math.log10(p.freq) for p in peaks])
        ys = np.array([p.level for p in peaks])
        self._xy = np.column_stack([xs, ys]) if peaks else np.zeros((0, 2))
        sizes, brushes, pens = [], [], []
        for i in range(len(peaks)):
            if i == reference:
                sizes.append(13)
                brushes.append(pg.mkBrush(self.color))
                pens.append(pg.mkPen(theme.TEXT, width=1.6))
            elif i in selected:
                sizes.append(10)
                brushes.append(pg.mkBrush(self.color))
                pens.append(pg.mkPen(theme.MANTLE, width=1.2))
            else:
                sizes.append(8)
                brushes.append(pg.mkBrush(theme.MANTLE))
                pens.append(pg.mkPen(theme.MUTED, width=1.2))
        self._dots.setData(x=xs, y=ys, size=sizes, brush=brushes, pen=pens)
        pi = self.getPlotItem()
        chosen = sorted(selected)
        while len(self._labels) < len(chosen):
            label = pg.TextItem(anchor=(0.5, 1.0))
            label.setFont(mono_font(8))
            label.setZValue(11)
            pi.addItem(label, ignoreBounds=True)
            self._labels.append(label)
        self._shown = []
        for label, i in zip(self._labels, chosen):
            label.setText(format_ratio(ratios[i]),
                          color=theme.TEXT if i == reference else theme.SUBTEXT)
            label.setPos(xs[i], ys[i])
            label.setVisible(True)
            self._shown.append((label, i))
        for label in self._labels[len(chosen):]:
            label.setVisible(False)
        self._place_labels()

    def _place_labels(self):
        """Raise labels that would overlap their left neighbour, a row at a time."""
        if not self._shown or self.getPlotItem() is None:
            return
        fm = QFontMetricsF(mono_font(8))
        rows = []                   # right edge (px) of the last label in each row
        for label, i in self._shown:
            x = self.peak_scene_pos(i).x()
            w = fm.horizontalAdvance(label.toPlainText()) + 4
            row = next((k for k, edge in enumerate(rows) if x - w / 2 > edge), len(rows))
            if row == len(rows):
                rows.append(0.0)
            rows[row] = x + w / 2
            label.setAnchor((0.5, 1.3 + 0.85 * row))

    def peak_scene_pos(self, i):
        """Scene position of peak *i*'s marker (for tests and hit testing)."""
        vb = self.getPlotItem().getViewBox()
        return vb.mapViewToScene(pg.Point(*self._xy[i]))

    def _on_click(self, ev):
        if not len(self._xy) or ev.button() not in (Qt.LeftButton, Qt.RightButton):
            return
        pos = ev.scenePos()
        best, gap = None, self.HIT_PX
        for i in range(len(self._xy)):
            q = self.peak_scene_pos(i)
            d = math.hypot(q.x() - pos.x(), q.y() - pos.y())
            if d <= gap:
                best, gap = i, d
        if best is not None:
            ev.accept()
            self.peakClicked.emit(best, ev.button() == Qt.RightButton)


class _WaveViewBox(pg.ViewBox):
    """The waveform's view box: a right-button drag picks the times from where it was
    pressed to the pointer, instead of zooming; other drags behave as usual."""

    selectDragged = Signal(float, float, bool)      # pressed time, pointer time, finished

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._anchor = None

    def mouseDragEvent(self, ev, axis=None):
        if ev.button() != Qt.RightButton:
            super().mouseDragEvent(ev, axis)
            return
        ev.accept()
        if ev.isStart() or self._anchor is None:
            self._anchor = self.mapToView(ev.buttonDownPos()).x()
        anchor, finished = self._anchor, ev.isFinish()
        if finished:
            self._anchor = None
        self.selectDragged.emit(anchor, self.mapToView(ev.pos()).x(), finished)


class RecordingDialog(QDialog):
    """Pick a voice's partials from a recording's spectrum.

    *recording* is a recording.Recording; *engine* (an AudioEngine, optional) plays the
    range and the chosen partials, the latter plucked or with *envelope* (a custom
    audio.Envelope). After accept(), partials(), reference_hz() and
    set_fundamental() describe the result."""

    MIN_VIEW_SAMPLES = 64       # the waveform's closest zoom
    WAVE_COLUMNS = 1600         # waveform columns across the visible time

    def __init__(self, recording, letter, color, engine=None, parent=None, envelope=None):
        super().__init__(parent)
        self.rec = recording
        self.color = QColor(color)
        self.engine = engine
        self.envelope = envelope
        self.analysis = None
        self.selected = set()           # indices into analysis.peaks
        self.reference = None           # index, or None for the lowest selected
        self._manual = False            # selection edited by hand: kept across ranges
        self._view_set = False
        self._played = False            # has played something, so closing stops it
        self._sample_peak = max(float(np.max(np.abs(recording.samples))), 1e-9)
        self.setWindowTitle(f"Overtone Extraction \u2014 voice {letter}")
        self.setModal(True)

        root = QHBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(12)
        left = QVBoxLayout()
        left.setSpacing(10)
        root.addLayout(left, 1)
        left.addWidget(self._build_recording(), 0)
        left.addWidget(self._build_spectrum(), 1)
        right = QVBoxLayout()
        right.setSpacing(10)
        root.addLayout(right, 0)
        right.addWidget(self._build_partials(), 1)
        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        self.btn_apply = Button(f"Apply to voice {letter}", "ph.check", kind="primary")
        self.btn_apply.clicked.connect(self.accept)
        buttons.addWidget(self.btn_apply)
        buttons.addStretch(1)
        cancel = Button("Cancel", kind="ghost")
        cancel.clicked.connect(self.reject)
        buttons.addWidget(cancel)
        right.addLayout(buttons)

        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(140)
        self._debounce.timeout.connect(self._recompute)

        start, end = R.default_range(recording.samples, recording.rate)
        self._set_range(start, end)
        self._recompute()
        self._fit()

    # ── construction ───────────────────────────────────────────────────────

    def _spin(self, spin, width, tip):
        spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
        spin.setKeyboardTracking(False)
        spin.setFixedHeight(line_edit_height())
        spin.setFixedWidth(width)
        spin.setToolTip(tip)
        return spin

    @staticmethod
    def _label(text):
        label = QLabel(text)
        label.setObjectName("fieldLabel")
        return label

    def _build_recording(self):
        rec = self.rec
        card = Card("recording")
        info = QLabel(f"{rec.name}  \u00b7  {rec.duration:.2f} s  \u00b7  "
                      f"{rec.rate / 1000:g} kHz"
                      + (f"  \u00b7  first {R.MAX_SECONDS / 60:g} min" if rec.truncated
                         else ""))
        info.setObjectName("hint")
        info.setTextFormat(Qt.PlainText)
        card.header.insertWidget(1, info, 0, Qt.AlignVCenter)
        self.wave = pg.PlotWidget(viewBox=_WaveViewBox())
        pi = _style_plot(self.wave, "Time (s)")
        left = pi.getAxis('left')
        left.setTicks([[], []])
        left.setPen(pg.mkPen(None))
        left.setStyle(showValues=False)
        # As in the spectrum, the wheel zooms time about the pointer and a drag pans; the
        # amplitude stays put and the limits keep the view on the recording. A right-drag
        # chooses the range instead.
        pi.setMouseEnabled(x=True, y=False)
        self.wave.setToolTip("Scroll to zoom  \u00b7  drag to pan  \u00b7  "
                             "right-drag to choose the range")
        self.wave.setMinimumSize(520, 110)
        self.wave.setMaximumHeight(170)
        pad = 0.01 * rec.duration
        self._full_view = (-pad, rec.duration + pad)
        pi.getViewBox().setLimits(xMin=self._full_view[0], xMax=self._full_view[1],
                                  minXRange=self.MIN_VIEW_SAMPLES / rec.rate,
                                  maxXRange=self._full_view[1] - self._full_view[0])
        self._wave_curve = pi.plot([], [], pen=pg.mkPen(with_alpha(self.color, 0.85), width=1))
        self._wave_key = None
        pi.setXRange(*self._full_view, padding=0)
        pi.setYRange(-1.05, 1.05, padding=0)
        self._wave_timer = QTimer(self)
        self._wave_timer.setSingleShot(True)
        self._wave_timer.setInterval(30)
        self._wave_timer.timeout.connect(self._draw_wave)
        self.region = pg.LinearRegionItem(
            (0, 1), bounds=(0, rec.duration), swapMode='block',
            brush=with_alpha(theme.TEXT, 0.09), hoverBrush=with_alpha(theme.TEXT, 0.14),
            pen=pg.mkPen(theme.BLUE, width=2), hoverPen=pg.mkPen(theme.BLUE, width=3))
        self.region.setToolTip("Drag the edges or the middle to choose what to analyse")
        self.region.sigRegionChanged.connect(self._on_region_moving)
        self.region.sigRegionChangeFinished.connect(self._on_region_done)
        pi.addItem(self.region)
        card.body.addWidget(self.wave, 1)

        row = QHBoxLayout()
        row.setSpacing(8)
        self.start_spin = self._spin(QDoubleSpinBox(), 92, "Start of the range, in seconds")
        self.end_spin = self._spin(QDoubleSpinBox(), 92, "End of the range, in seconds")
        for spin in (self.start_spin, self.end_spin):
            spin.setDecimals(3)
            spin.setSingleStep(0.01)
            spin.setRange(0.0, rec.duration)
            spin.setSuffix(" s")
            spin.valueChanged.connect(self._on_spin)
        row.addWidget(self._label("Start"))
        row.addWidget(self.start_spin)
        row.addSpacing(6)
        row.addWidget(self._label("End"))
        row.addWidget(self.end_spin)
        row.addSpacing(6)
        self.btn_play = Button("Play", "ph.play-fill", kind="play",
                               tooltip="Play the chosen range")
        self.btn_play.clicked.connect(self._play_range)
        self.btn_play.setEnabled(self.engine is not None)
        row.addWidget(self.btn_play)
        row.addSpacing(4)
        self.length_label = QLabel()
        self.length_label.setObjectName("hint")
        row.addWidget(self.length_label)
        row.addStretch(1)
        self.btn_full_view = Button("Reset view", "ph.arrow-counter-clockwise",
                                    tooltip="Show the whole recording")
        self.btn_full_view.clicked.connect(self._reset_wave_view)
        row.addWidget(self.btn_full_view)
        card.body.addLayout(row)
        pi.getViewBox().sigXRangeChanged.connect(self._on_wave_view)
        pi.getViewBox().selectDragged.connect(self._on_wave_select)
        self._on_wave_view()
        self._draw_wave()
        return card

    def _build_spectrum(self):
        card = Card("spectrum")
        self.plot = _SpectrumPlot(self.color)
        self.plot.setMinimumSize(520, 220)
        self.plot.peakClicked.connect(self._on_peak_clicked)
        self.plot.thresholdMoved.connect(lambda db: self.threshold.setValue(round(db)))
        card.body.addWidget(self.plot, 1)
        hint = QLabel("Click a peak to select or deselect it  \u00b7  right-click a peak to "
                      "make it the reference  \u00b7  scroll to zoom")
        hint.setObjectName("hint")
        card.body.addWidget(hint)

        row = QHBoxLayout()
        row.setSpacing(8)
        self.threshold = self._spin(QSpinBox(), 78, "Peaks quieter than this, relative to "
                                    "the strongest, are ignored")
        self.threshold.setRange(-120, -3)
        self.threshold.setSuffix(" dB")
        self.threshold.setValue(int(R.DEFAULT_THRESHOLD_DB))
        self.threshold.valueChanged.connect(self._on_threshold)
        self.max_peaks = self._spin(QSpinBox(), 60, "How many of the strongest peaks are "
                                    "selected automatically")
        self.max_peaks.setRange(1, R.MAX_SELECTED)
        self.max_peaks.setValue(R.DEFAULT_MAX_PEAKS)
        self.max_peaks.valueChanged.connect(self._auto_select)
        row.addWidget(self._label("Threshold"))
        row.addWidget(self.threshold)
        row.addSpacing(6)
        row.addWidget(self._label("Max peaks"))
        row.addWidget(self.max_peaks)
        row.addSpacing(6)
        auto = Button("Auto-select", "ph.magic-wand",
                      tooltip="Select the strongest peaks again, up to Max peaks")
        auto.clicked.connect(self._auto_select)
        row.addWidget(auto)
        row.addStretch(1)
        card.body.addLayout(row)
        self.plot.setThreshold(self.threshold.value())
        return card

    def _build_partials(self):
        card = Card("partials")
        self.count_label = QLabel()
        self.count_label.setObjectName("hint")
        card.header.insertWidget(1, self.count_label, 0, Qt.AlignVCenter)

        ref_row = QHBoxLayout()
        ref_row.setSpacing(8)
        ref_row.addWidget(self._label("Reference"))
        self.ref_combo = NoWheelCombo()
        self.ref_combo.setToolTip("The partial whose ratio is 1; the others are relative to it")
        self.ref_combo.currentIndexChanged.connect(self._on_ref_combo)
        ref_row.addWidget(self.ref_combo, 1)
        self.ref_combo.ensurePolished()
        self.btn_hear = Button(icon="ph.play-fill", kind="play",
                               height=self.ref_combo.sizeHint().height(),
                               tooltip="Play the selected partials at the reference pitch")
        self.btn_hear.clicked.connect(self._play_partials)
        ref_row.addWidget(self.btn_hear)
        card.body.addLayout(ref_row)

        self.table = _PeakTable(self.color)
        self.table.referenceChosen.connect(self._on_table_reference)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.viewport().setAutoFillBackground(False)
        scroll.setWidget(self.table)
        card.body.addWidget(scroll, 1)

        self.msg = QLabel()
        self.msg.setObjectName("hint")
        self.msg.setWordWrap(True)
        self.msg.hide()
        card.body.addWidget(self.msg)
        self.chk_fundamental = QCheckBox()
        self.chk_fundamental.setToolTip("Also set FUNDAMENTAL Hz to the reference partial's "
                                        "frequency, so the voice sounds at the recorded pitch")
        card.body.addWidget(self.chk_fundamental)
        width = self.table.sizeHint().width() + scroll.verticalScrollBar().sizeHint().width()
        card.setFixedWidth(max(300, width + 28))
        return card

    def _fit(self):
        """Open at the size the content asks for, within the screen."""
        hint = self.minimumSizeHint()
        screen = self.screen().availableGeometry()
        self.resize(min(max(hint.width(), 900), screen.width() - 60),
                    min(max(hint.height(), 660), screen.height() - 60))

    # ── waveform view ──────────────────────────────────────────────────────

    def _wave_range(self):
        return tuple(self.wave.getPlotItem().getViewBox().viewRange()[0])

    def _on_wave_view(self, *_):
        lo, hi = self._wave_range()
        full = self._full_view[1] - self._full_view[0]
        self.btn_full_view.setEnabled(hi - lo < full * (1 - 1e-6))
        self._wave_timer.start()

    def _reset_wave_view(self):
        self.wave.getPlotItem().setXRange(*self._full_view, padding=0)

    def _draw_wave(self):
        """Draw the waveform at the visible time's resolution, a view's width either side
        included so a pan shows it before the redraw."""
        self._wave_timer.stop()
        lo, hi = self._wave_range()
        span = max(hi - lo, 1e-12)
        start, end = max(0.0, lo - span), min(self.rec.duration, hi + span)
        if (start, end) == self._wave_key:
            return
        self._wave_key = (start, end)
        t, v, connect = R.waveform_lines(self.rec.samples, self.rec.rate, start, end,
                                         round(self.WAVE_COLUMNS * (end - start) / span))
        self._wave_curve.setData(t, v / self._sample_peak, connect=connect)

    # ── range ──────────────────────────────────────────────────────────────

    def range(self):
        return tuple(float(v) for v in self.region.getRegion())

    def _set_range(self, start, end):
        start, end = R.clamp_range(start, end, self.rec.duration)
        self.region.blockSignals(True)
        self.region.setRegion((start, end))
        self.region.blockSignals(False)
        self._show_range(start, end)

    def _show_range(self, start, end):
        for spin, v in ((self.start_spin, start), (self.end_spin, end)):
            spin.blockSignals(True)
            spin.setValue(v)
            spin.blockSignals(False)
        text = f"{(end - start) * 1000:.0f} ms" if end - start < 1 else f"{end - start:.2f} s"
        if end - start > R.MAX_ANALYSIS:
            text += f"  \u00b7  analyses the first {R.MAX_ANALYSIS:g} s"
        self.length_label.setText(text)

    def _on_region_moving(self):
        start, end = self.range()
        self._show_range(start, end)
        self._debounce.start()

    def _on_region_done(self):
        start, end = self.range()
        fixed = R.clamp_range(start, end, self.rec.duration)
        if fixed != (start, end):
            self._set_range(*fixed)
        self._debounce.start(0)

    def _on_wave_select(self, anchor, pointer, finished):
        """A right-drag on the waveform: the range runs between the two times, analysed
        as a region drag is, once the drag pauses or ends."""
        self._set_range(min(anchor, pointer), max(anchor, pointer))
        if finished:
            self._debounce.start(0)
        else:
            self._debounce.start()

    def _on_spin(self):
        start, end = self.start_spin.value(), self.end_spin.value()
        if self.sender() is self.start_spin and end - start < R.MIN_SECONDS:
            old_start, old_end = self.range()
            end = start + (old_end - old_start)
        self._set_range(start, end)
        self._debounce.start(0)

    # ── analysis and selection ─────────────────────────────────────────────

    def _recompute(self):
        self._debounce.stop()
        start, end = self.range()
        old = self.analysis
        kept = [old.peaks[i].freq for i in sorted(self.selected)] if old else []
        ref_hz = old.peaks[self.reference].freq if old and self.reference is not None else None
        an = R.analyse(self.rec.samples, self.rec.rate, start, end, self.threshold.value())
        self.analysis = an
        if self._manual:
            found = (R.nearest_peak(an.peaks, f, 0.01) for f in kept)
            self.selected = {i for i in found if i is not None}
        else:
            self.selected = set(R.strongest(an.peaks, self.max_peaks.value()))
        self.reference = R.nearest_peak(an.peaks, ref_hz, 0.01) if ref_hz else None
        if self.reference not in self.selected:
            self.reference = None
        top = max((p.amp / 10 ** (p.level / 20) for p in an.peaks), default=0.0)
        top = top or max(float(an.mags.max()), 1e-12)
        nyquist = self.rec.rate / 2
        f, m = R.display_spectrum(an.freqs, an.mags, R.MIN_HZ, nyquist)
        levels = 20 * np.log10(np.maximum(m, 1e-20) / top)
        view = None
        if not self._view_set:
            chosen = [an.peaks[i].freq for i in self.selected] or [p.freq for p in an.peaks]
            view = ((min(chosen) / 2, max(chosen) * 2) if chosen else (R.MIN_HZ, nyquist))
            self._view_set = bool(chosen)
        self.plot.setSpectrum(f, levels, nyquist, view)
        self._refresh()

    def _on_threshold(self, value):
        self.plot.setThreshold(value)
        self._debounce.start(0)

    def _auto_select(self):
        self._manual = False
        if self.analysis is not None:
            self.selected = set(R.strongest(self.analysis.peaks, self.max_peaks.value()))
            if self.reference not in self.selected:
                self.reference = None
        self._refresh()

    def _full(self):
        """Whether no more peaks can be selected; if so, says so."""
        if len(self.selected) < R.MAX_SELECTED:
            return False
        self._refresh(f"A voice takes up to {R.MAX_SELECTED} partials from a recording")
        return True

    def toggle_peak(self, i):
        """Select or deselect peak *i* (as a click on its marker does)."""
        self._manual = True
        if i in self.selected:
            self.selected.discard(i)
            if self.reference == i:
                self.reference = None
        elif self._full():
            return
        else:
            self.selected.add(i)
        self._refresh()

    def set_reference(self, i):
        """Make peak *i* the partial at ratio 1, selecting it if need be."""
        if i not in self.selected:
            if self._full():
                return
            self._manual = True
            self.selected.add(i)
        self.reference = i
        self._refresh()

    def _on_peak_clicked(self, i, right):
        if right:
            self.set_reference(i)
        else:
            self.toggle_peak(i)

    def _chosen(self):
        """Selected peak indices by frequency."""
        return sorted(self.selected)

    def _reference_index(self):
        chosen = self._chosen()
        if not chosen:
            return None
        return self.reference if self.reference in self.selected else chosen[0]

    def _on_ref_combo(self, row):
        chosen = self._chosen()
        if 0 <= row < len(chosen) and chosen[row] != self._reference_index():
            self.reference = chosen[row]
            self._refresh()

    def _on_table_reference(self, row):
        chosen = self._chosen()
        if 0 <= row < len(chosen):
            self.set_reference(chosen[row])

    def _refresh(self, message=None):
        an = self.analysis
        peaks = an.peaks if an else []
        chosen = self._chosen()
        ref = self._reference_index()
        ratios, amps = self.partials()
        by_index = dict(zip(chosen, ratios))
        self.plot.setPeaks(peaks, self.selected, ref, by_index)

        self.ref_combo.blockSignals(True)
        self.ref_combo.clear()
        for i in chosen:
            self.ref_combo.addItem(f"{format_hz(peaks[i].freq)} Hz  \u00b7  "
                                   f"{note_text(peaks[i].freq)}")
        if ref is not None:
            self.ref_combo.setCurrentIndex(chosen.index(ref))
        self.ref_combo.setEnabled(bool(chosen))
        self.ref_combo.blockSignals(False)

        self.table.setRows([(f"{peaks[i].freq:.1f}", note_text(peaks[i].freq), format_ratio(r),
                             f"{a:.3f}", i == ref)
                            for i, r, a in zip(chosen, ratios, amps)])
        self.count_label.setText(f"{len(chosen)} of {len(peaks)} peaks" if peaks else "")
        hz = self.reference_hz()
        self.chk_fundamental.setText(
            f"Set the fundamental to {format_hz(hz)} Hz" if hz else "Set the fundamental")
        self.chk_fundamental.setEnabled(hz is not None)
        self.btn_apply.setEnabled(bool(chosen))
        self.btn_hear.setEnabled(bool(chosen) and self.engine is not None)
        if message is None and an is not None and not peaks:
            message = "No peaks above the threshold: lower it or choose another range"
        self.msg.setText(message or "")
        self.msg.setVisible(bool(message))

    # ── results ────────────────────────────────────────────────────────────

    def partials(self):
        """(ratios, amplitudes) of the selected peaks, as the voice will get them."""
        if self.analysis is None:
            return [], []
        chosen = self._chosen()
        if not chosen:
            return [], []
        peaks = self.analysis.peaks
        ref = self._reference_index()
        return R.to_partials([peaks[i].freq for i in chosen], [peaks[i].amp for i in chosen],
                             peaks[ref].freq)

    def reference_hz(self):
        ref = self._reference_index()
        return None if ref is None else float(self.analysis.peaks[ref].freq)

    def set_fundamental(self):
        return self.chk_fundamental.isEnabled() and self.chk_fundamental.isChecked()

    # ── sound ──────────────────────────────────────────────────────────────

    def _play_range(self):
        if self.engine is None:
            return
        start, end = self.range()
        self.engine.play(R.preview(self.rec.samples, self.rec.rate, start, end, SAMPLE_RATE,
                                   0.7 / self._sample_peak))
        self._played = True

    def _play_partials(self):
        ratios, amps = self.partials()
        hz = self.reference_hz()
        if self.engine is None or not ratios or hz is None:
            return
        self.engine.play(synthesize_multi([({"freq": ratios, "amp": amps}, 1.0)], hz,
                                          style="Pluck" if self.envelope is None
                                          else self.envelope))
        self._played = True

    def done(self, result):
        if self._played:
            self.engine.stop()
        self._debounce.stop()
        self._wave_timer.stop()
        super().done(result)
        # pyqtgraph's own teardown: unregisters the view boxes and empties the scenes,
        # so nothing refers to them once the window is deleted.
        for plot in (self.plot, self.wave):
            plot.close()
