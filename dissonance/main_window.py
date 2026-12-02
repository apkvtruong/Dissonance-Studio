"""The main application window."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from PySide6.QtCore import QEvent, QPoint, QRect, QTimer, Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QApplication, QFileDialog, QFrame, QGridLayout, QHBoxLayout,
                               QLabel, QMainWindow, QScrollArea, QSizePolicy, QSlider,
                               QSplitter, QStackedWidget, QVBoxLayout, QWidget)

from . import theme
from .audio import AudioEngine, PLAY_STYLES, synthesize_multi, write_wav
from .chordlist import chord_ratios, ChordListPage, ChordListStore
from .export import (FIGURE_COMMON, FIGURE_DEFAULTS, FigureEditor, reveal_in_folder,
                     safe_filename)
from .model import MAX_GRID
from .music import (describe_freq, format_hz, note_text, parse_ratio, parse_ratios,
                    RATIO_HELP, ratio_to_cents, ratio_to_interval_name)
from .piano import NoteButton, PianoPopup
from .plots import ColorBarStrip, CurveView, HeatmapView, OvertoneView
from .presets import PresetStore
from .results import DetailPanel, ResultList
from .spectrum import PresetPopover, SpectrumCard
from .surface import HAS_GL, SurfaceView
from .surface_export import (SURFACE_CAMERA_KEYS, SURFACE_DEFAULTS, SurfaceEditor,
                             SurfaceRenderer)
from .theme import (apply_app_theme, DARK_PALETTE, icon_pixmap, is_dark, PAPER_PALETTE,
                    style_title_bar, VOICE_COLORS)
from .widgets import (ActivityBar, Button, Card, Cover, crossfade, Field, LevelMeter,
                      Segmented, SmoothScroller, Toast, Toggle)
from .worker import ComputeWorker


class MainWindow(QMainWindow):

    VIEW_NAMES = ("curve", "surface", "heatmap", "chords")
    # Below this window width only one side panel (settings or results) shows at a time.
    NARROW_BELOW = 1060
    VIEW_TITLES = (
        ("Dissonance curve", "voice A fixed \u00b7 voice B swept"),
        ("Dissonance surface", "voice A fixed \u00b7 voices B and C swept"),
        ("Triad map", "voice A fixed \u00b7 B across \u00b7 C up"),
        ("Chord lists", "named chords for listening tests \u00b7 saved automatically"),
    )
    VIEW_HINTS = (
        "click to hear  \u00b7  drag to glide  \u00b7  shift-drag to pan  \u00b7  scroll to zoom",
        "drag to rotate  \u00b7  scroll to zoom  \u00b7  click the surface to hear the triad",
        "dark = consonant  \u00b7  click to hear  \u00b7  drag to glide  \u00b7  shift-drag to pan",
        "Sustain and Pluck play a chord  \u00b7  drag a chord by its grip to move it  \u00b7  "
        "double-click to edit it",
    )

    def __init__(self, chord_lists=False):
        """*chord_lists* adds the Chords tab (the testing build only)."""
        super().__init__()
        self.setWindowTitle("Dissonance Studio")
        self.resize(1680, 980)
        self.has_chords = chord_lists
        self.setMinimumSize(*((760, 400) if chord_lists else (700, 360)))

        self.ref_freq = 261.63
        self.max_interval = 2.3
        self.step_3d = 0.005

        self.data = None            # last complete analysis
        self.curve = None           # newest curve stage; can be ahead of self.data
        self._partial = {}
        self._gen = 0               # newest request
        self._stage_gen = 0         # job whose stages are arriving
        self._shown_gen = 0         # newest job fully on screen
        self._job_reset = False
        self._busy = False
        self._ready = False
        self._view3d = None
        self._contours = None       # heatmap contours belonging to the data on screen
        self._dirty = set()         # 3D views that are hidden and behind on data
        self._dragging = False
        self._last_sound = None
        self._overtone_ref = self.ref_freq   # fundamental of the voices in the overtone view
        self._piano_target = "main"         # which fundamental the piano popup is setting
        self._glide = None
        self._shown_overtones = []
        self._fig_state = {}
        self._surface_renderer = None
        self._dot_role = "BLUE"
        self._status_kind = "info"
        self._muted_volume = None

        self.engine = AudioEngine(self)
        self.worker = ComputeWorker(self)
        self.presets = PresetStore(parent=self)
        self.chord_store = ChordListStore(parent=self) if chord_lists else None
        self._debounce = self._timer(200, self._submit)
        self._slow = self._timer(160, self._show_busy)
        self._surface_wait = self._timer(120, self._show_surface_early)
        self._glide_tick = self._timer(33, self._glide_ui)
        self._warm_note = self._timer(1500, self._note_compiling)

        self._build_ui()

        self.engine.activityChanged.connect(self._on_audio_activity)
        self.engine.level.connect(self.meter.setLevel)
        self.engine.failed.connect(lambda m: self._notify(m, "error"))
        self.worker.ready.connect(self._on_ready)
        self.worker.stage.connect(self._on_stage)
        self.worker.progress.connect(self._on_progress)
        self.worker.failed.connect(self._on_failed)

        self._status("Preparing the dissonance engine\u2026", "YELLOW", "busy")
        self._warm_note.start()
        self.worker.start()
        self.analyse()

    def _timer(self, ms, slot):
        t = QTimer(self)
        t.setSingleShot(True)
        t.setInterval(ms)
        t.timeout.connect(slot)
        return t

    # ── construction ───────────────────────────────────────────────────────

    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(12, 6, 12, 8)
        outer.setSpacing(10)
        outer.addWidget(self._build_topbar())

        self.body = QWidget()
        self.body.setObjectName("plain")
        body = QHBoxLayout(self.body)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(12)
        self.sidebar = self._build_sidebar()
        self.splitter = QSplitter(Qt.Horizontal)
        self.splitter.setHandleWidth(12)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.addWidget(self.sidebar)
        self.splitter.addWidget(self._build_plot_area())
        # Scrolls only when the window is too short for the lists and the inspector.
        self.results_panel = QScrollArea()
        self.results_panel.setWidgetResizable(True)
        self.results_panel.setFrameShape(QFrame.NoFrame)
        self.results_panel.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.results_panel.viewport().setAutoFillBackground(False)
        self.results_panel.setWidget(self._build_results())
        self.results_panel.setMinimumWidth(250)
        self.splitter.addWidget(self.results_panel)
        for i, stretch in enumerate((0, 1, 0)):
            self.splitter.setStretchFactor(i, stretch)
        self.splitter.setSizes([356, 1060, 360])
        body.addWidget(self.splitter, 1)
        outer.addWidget(self.body, 1)
        outer.addLayout(self._build_statusbar())
        self._narrow = False            # one side panel at a time
        self._show_results = False      # which one, when narrow

        self.toast = Toast(root)

        self.piano = PianoPopup(self)
        self.piano.noteChosen.connect(self._on_piano_note)
        self.piano.playRequested.connect(self._on_piano_play)
        self.piano.openChanged.connect(
            lambda on: (self.btn_note if self._piano_target == "main"
                        else self.chords_page.btn_note).setOpen(on))
        self.preset_pop = PresetPopover(self)
        self.preset_pop.saveRequested.connect(self._save_preset)
        self._preset_card = None

        QShortcut(QKeySequence("Ctrl+Z"), self, lambda: self._history_step(-1))
        QShortcut(QKeySequence("Ctrl+Y"), self, lambda: self._history_step(1))
        QShortcut(QKeySequence("Ctrl+Shift+Z"), self, lambda: self._history_step(1))
        QShortcut(QKeySequence(Qt.Key_Escape), self, self.engine.stop)
        QShortcut(QKeySequence(Qt.Key_Space), self, self._replay)
        self._switch_tab(0, animate=False)

    def _build_topbar(self):
        bar = QWidget()
        bar.setFixedHeight(48)
        grid = QGridLayout(bar)
        grid.setContentsMargins(2, 0, 0, 0)
        grid.setHorizontalSpacing(12)

        left = QHBoxLayout()
        left.setSpacing(10)
        self.logo = QLabel()
        self.logo.setFixedSize(30, 30)
        self.logo.setAlignment(Qt.AlignCenter)
        left.addWidget(self.logo)
        self.title_box = QWidget()
        titles = QVBoxLayout(self.title_box)
        titles.setContentsMargins(0, 0, 0, 0)
        titles.setSpacing(0)
        title = QLabel("Dissonance Studio")
        title.setObjectName("appTitle")
        sub = QLabel("Plomp\u2013Levelt \u00b7 Sethares sensory dissonance")
        sub.setObjectName("appSub")
        titles.addWidget(title)
        titles.addWidget(sub)
        left.addWidget(self.title_box)
        left.addStretch(1)

        names = ["Curve", "Surface", "Heatmap", "Chords"]
        icons = ["ph.chart-line", "ph.cube", "ph.grid-four", "ph.playlist"]
        n = 4 if self.has_chords else 3
        self.tabs = Segmented(names[:n], icons=icons[:n], height=36, stretch=False)
        self.tabs.changed.connect(self._switch_tab)

        right = QHBoxLayout()
        right.setSpacing(8)
        right.addStretch(1)
        self.btn_mute = Button(icon="ph.speaker-high-fill", kind="ghost", tooltip="Mute")
        self.btn_mute.clicked.connect(self._toggle_mute)
        right.addWidget(self.btn_mute)
        self.volume = QSlider(Qt.Horizontal)
        self.volume.setRange(0, 100)
        self.volume.setValue(100)
        self.volume.setFixedWidth(96)
        self.volume.setToolTip("Volume")
        self.volume.valueChanged.connect(self._on_volume)
        right.addWidget(self.volume)
        self.meter = LevelMeter()
        right.addWidget(self.meter)
        self.btn_stop = Button(icon="ph.stop-fill", kind="danger", tooltip="Stop audio  (Esc)")
        self.btn_stop.clicked.connect(self.engine.stop)
        right.addWidget(self.btn_stop)
        right.addSpacing(2)
        right.addWidget(self._vsep())
        right.addSpacing(2)
        self.btn_theme = Button(icon="ph.sun", kind="ghost", tooltip="Switch to the light theme")
        self.btn_theme.clicked.connect(self._toggle_theme)
        right.addWidget(self.btn_theme)
        self._top_right = right

        grid.addLayout(left, 0, 0, Qt.AlignLeft | Qt.AlignVCenter)
        grid.addWidget(self.tabs, 0, 1, Qt.AlignCenter)
        grid.addLayout(right, 0, 2, Qt.AlignRight | Qt.AlignVCenter)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(2, 1)
        self._on_volume(self.volume.value())
        self._refresh_chrome_icons()
        return bar

    @staticmethod
    def _vsep():
        line = QFrame()
        line.setObjectName("vsep")
        line.setFixedSize(1, 22)
        return line

    def _build_sidebar(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMaximumWidth(560)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.viewport().setAutoFillBackground(False)

        inner = QWidget()
        inner.setObjectName("plain")
        col = QVBoxLayout(inner)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(10)

        voices = Card("voices")
        self.voice_seg = Segmented(["A", "B", "C"])
        voices.body.addWidget(self.voice_seg)
        self.voice_stack = QStackedWidget()
        self.card_a = SpectrumCard("A", store=self.presets)
        self.card_b = SpectrumCard("B", copy_sources=[("A", self.card_a)], store=self.presets)
        self.card_c = SpectrumCard("C", copy_sources=[("A", self.card_a),
                                                      ("B", self.card_b)], store=self.presets)
        for card in self._cards():
            card.playRequested.connect(self._play_card)
            card.saveRequested.connect(self._open_preset_popover)
            card.deleteRequested.connect(self._delete_preset)
            card.sourceChanged.connect(self._label_voice_tabs)
            card.spectrumChanged.connect(self._on_inputs_changed)
            card.dragging.connect(self._on_dragging)
            self.voice_stack.addWidget(card)
        self.voice_seg.changed.connect(lambda i: crossfade(
            self.voice_stack, lambda: self.voice_stack.setCurrentIndex(i), 170))
        voices.body.addWidget(self.voice_stack)
        col.addWidget(voices, 1)
        self._label_voice_tabs()

        settings = Card("analysis")
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(8)
        self.f_ref = Field("FUNDAMENTAL Hz", "261.63")
        self.f_max = Field("MAX RATIO", "2.3")
        self.f_step = Field("3D STEP", "0.005")
        self.f_ref.edit.ensurePolished()
        self.btn_note = NoteButton(height=self.f_ref.edit.sizeHint().height(),
                                   tooltip="Pick the fundamental on a piano keyboard")
        self.btn_note.clicked.connect(self._open_piano)
        grid.addWidget(self.f_ref, 0, 0)
        grid.addWidget(self.btn_note, 0, 1, Qt.AlignBottom)
        grid.addWidget(self.f_max, 1, 0)
        grid.addWidget(self.f_step, 1, 1)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        for field in (self.f_ref, self.f_max, self.f_step):
            field.edit.textChanged.connect(self._on_settings_changed)
        self.f_ref.edit.textChanged.connect(self._update_note_button)
        self._update_note_button()
        settings.body.addLayout(grid)
        self.settings_error = QLabel()
        self.settings_error.setObjectName("errorText")
        self.settings_error.setWordWrap(True)
        self.settings_error.hide()
        settings.body.addWidget(self.settings_error)
        col.addWidget(settings)

        manual = Card("playback")
        style_row = QHBoxLayout()
        style_row.setSpacing(10)
        self.style_seg = Segmented(list(PLAY_STYLES), height=30)
        self.style_seg.setToolTip("How clicked sounds are played: held or plucked\n"
                                  "(glides on the plots are always held)")
        style_row.addWidget(self.style_seg, 1)
        self.arpeggio = Toggle("Arpeggio",
                               tooltip="Bring the voices in one after another, then together")
        style_row.addWidget(self.arpeggio, 0)
        manual.body.addLayout(style_row)
        self.f_note = Field("Note A", "1.0", inline=True)
        self.f_interval = Field("A + B", "1.5", inline=True)
        self.f_triad = Field("Triad B, C", "1.25, 1.5", inline=True)
        rows = ((self.f_note, self._play_manual_note, "Play voice A on its own at this ratio"),
                (self.f_interval, self._play_manual_interval, "Play A with B at this ratio"),
                (self.f_triad, self._play_manual_triad, "Play A, B and C at these ratios"))
        for field, slot, tip in rows:
            field.edit.setToolTip(f"Type {RATIO_HELP}")
            row = QHBoxLayout()
            row.setSpacing(6)
            row.addWidget(field, 1)
            btn = Button(icon="ph.play-fill", kind="play", tooltip=tip)
            btn.clicked.connect(slot)
            row.addWidget(btn, 0)
            manual.body.addLayout(row)
        row = QHBoxLayout()
        row.setSpacing(6)
        # Each style keeps its own save length, starting at the length a click plays.
        self._style_lengths = [f"{spec[2]:g}" for spec in PLAY_STYLES.values()]
        self._style_index = 0
        self.style_seg.changed.connect(self._on_style_changed)
        self.f_duration = Field("Length (s)", self._style_lengths[0], inline=True)
        row.addWidget(self.f_duration, 1)
        btn_wav = Button("Save WAV\u2026", "ph.download-simple",
                         tooltip="Write the last sound you played to a 24-bit WAV "
                                 "file of this length")
        btn_wav.clicked.connect(self._export_wav)
        row.addWidget(btn_wav, 0)
        manual.body.addLayout(row)
        col.addWidget(manual)

        # No trailing stretch: spare height goes to the spectrum editor, so the cards
        # reach the bottom like the plot and results columns.
        scroll.setWidget(inner)
        self._sidebar_scroller = SmoothScroller(scroll)
        return scroll

    def _build_plot_area(self):
        wrap = QWidget()
        col = QVBoxLayout(wrap)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(10)

        card = QFrame()
        card.setObjectName("card")
        inner = QVBoxLayout(card)
        inner.setContentsMargins(14, 10, 12, 12)
        inner.setSpacing(6)
        head = QHBoxLayout()
        head.setSpacing(8)
        self.view_title = QLabel()
        self.view_title.setObjectName("viewTitle")
        self.view_sub = QLabel()
        self.view_sub.setObjectName("hint")
        head.addWidget(self.view_title)
        head.addWidget(self.view_sub)
        head.addStretch(1)
        self.shade_seg = Segmented(["Flat", "Shaded"], height=32, stretch=False)
        self.shade_seg.setToolTip("Surface shading: flat colour or shaded")
        self.shade_seg.changed.connect(lambda i: self.surface_view.setLit(i == 1))
        head.addWidget(self.shade_seg)
        self.btn_export = Button("Save figure\u2026", "ph.image",
                                 tooltip="Open the figure editor for a publication-ready export")
        self.btn_export.clicked.connect(self._export_figure)
        head.addWidget(self.btn_export)
        self.btn_reset_view = Button("Reset view", "ph.arrow-counter-clockwise",
                                     tooltip="Reset the view")
        self.btn_reset_view.clicked.connect(self._reset_view)
        head.addWidget(self.btn_reset_view)
        for b in (self.btn_export, self.btn_reset_view):
            b.setProperty("shrinkable", True)
            b.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        for label in (self.view_title, self.view_sub):
            label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
            label.setMinimumWidth(1)
        self.btn_panel = Button(icon="ph.list-numbers", kind="ghost",
                                tooltip="Show the results and inspector")
        self.btn_panel.clicked.connect(self._toggle_side_panel)
        self.btn_panel.hide()
        head.addWidget(self.btn_panel)
        self._plot_head = head
        self.plot_card = card
        card.installEventFilter(self)
        inner.addLayout(head)
        self.activity = ActivityBar()
        inner.addWidget(self.activity)

        self.stack = QStackedWidget()
        self.curve_view = CurveView()
        self.surface_view = SurfaceView()
        self.heatmap_view = HeatmapView()
        self.stack.addWidget(self.curve_view)
        # The surface and the heatmap each sit beside an identical colour-bar strip.
        pages = []
        for view in (self.surface_view, self.heatmap_view):
            page = QWidget()
            page.setObjectName("plain")
            row = QHBoxLayout(page)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(0)
            row.addWidget(view, 1)
            bar = ColorBarStrip()
            row.addWidget(bar, 0)
            self.stack.addWidget(page)
            pages.append(bar)
        self.surface_bar, self.heatmap_bar = pages
        self.surface_bar.setVisible(HAS_GL)
        self.chords_page = None
        if self.has_chords:
            self.chords_page = ChordListPage(
                self.chord_store, self.presets,
                voices=lambda: [card.get_spectrum() for card in self._cards()],
                fundamental=lambda: self.f_ref.text())
            self.chords_page.playRequested.connect(self._play_chord)
            self.chords_page.pianoRequested.connect(
                lambda rect, freq: self._popup_piano("chords", rect, freq))
            self.chords_page.message.connect(self._status)
            self.chords_page.notify.connect(self._notify)
            self.stack.addWidget(self.chords_page)
        inner.addWidget(self.stack, 1)
        col.addWidget(card, 1)

        ot = Card("overtones", margins=(14, 9, 12, 6))
        self.overtone_legend = QLabel()
        self.overtone_legend.setObjectName("hint")
        ot.header.insertWidget(1, self.overtone_legend)
        self.overtone_info = QLabel()
        self.overtone_info.setObjectName("hint")
        ot.header.addWidget(self.overtone_info)
        self.overtone_view = OvertoneView()
        self.overtone_view.setFixedHeight(92)
        ot.body.addWidget(self.overtone_view)
        # The legend may be clipped in a narrow window rather than widen it.
        for label in (self.overtone_legend, self.overtone_info):
            label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
            label.setMinimumWidth(1)
        self.overtone_info.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        col.addWidget(ot, 0)
        self.overtone_card = ot
        self.plot_wrap = wrap
        wrap.installEventFilter(self)

        cv, hv = self.curve_view, self.heatmap_view
        cv.picked.connect(self._play_interval_ratio)
        cv.scrubStarted.connect(lambda r: self._glide_begin("interval", r))
        cv.scrubMoved.connect(lambda r: self._glide_move(r))
        cv.scrubEnded.connect(self._glide_end)
        hv.picked.connect(self._play_triad_ratio)
        hv.scrubStarted.connect(lambda b, c: self._glide_begin("triad", b, c))
        hv.scrubMoved.connect(lambda b, c: self._glide_move(b, c))
        hv.scrubEnded.connect(self._glide_end)
        self.surface_view.picked.connect(self._play_triad_ratio)
        return wrap

    def _build_results(self):
        wrap = QWidget()
        col = QVBoxLayout(wrap)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(10)

        self.res_tabs = Segmented(["Intervals", "Triads"], height=36)
        col.addWidget(self.res_tabs, 0)

        card = QFrame()
        card.setObjectName("card")
        inner = QVBoxLayout(card)
        inner.setContentsMargins(8, 10, 8, 8)
        inner.setSpacing(8)
        self.res_stack = QStackedWidget()

        intervals_page = QWidget()
        intervals_page.setObjectName("plain")
        ip = QVBoxLayout(intervals_page)
        ip.setContentsMargins(0, 0, 0, 0)
        ip.setSpacing(8)
        self.sort_seg = Segmented(["Most consonant", "By ratio"], height=30)
        self.sort_seg.changed.connect(lambda _: self._fill_intervals())
        sort_row = QHBoxLayout()
        sort_row.setContentsMargins(4, 0, 4, 0)
        sort_row.addWidget(self.sort_seg, 1)
        ip.addLayout(sort_row)
        self.list_intervals = ResultList()
        self.list_intervals.activatedRow.connect(self._play_interval_ratio)
        self.list_intervals.hoveredRow.connect(self.curve_view.setHighlight)
        ip.addWidget(self.list_intervals, 1)

        triads_page = QWidget()
        triads_page.setObjectName("plain")
        tp = QVBoxLayout(triads_page)
        tp.setContentsMargins(0, 0, 0, 0)
        tp.setSpacing(8)
        self.triad_seg = Segmented(["Within octave", "All voicings"], height=30)
        self.triad_seg.changed.connect(lambda _: self._refresh_triads())
        triad_row = QHBoxLayout()
        triad_row.setContentsMargins(4, 0, 4, 0)
        triad_row.addWidget(self.triad_seg, 1)
        tp.addLayout(triad_row)
        self.list_triads = ResultList()
        self.list_triads.activatedRow.connect(lambda p: self._play_triad_ratio(p[0], p[1]))
        self.list_triads.hoveredRow.connect(self._highlight_triad)
        tp.addWidget(self.list_triads, 1)

        self.res_stack.addWidget(intervals_page)
        self.res_stack.addWidget(triads_page)
        self.res_tabs.changed.connect(lambda i: crossfade(
            self.res_stack, lambda: self.res_stack.setCurrentIndex(i), 180))
        inner.addWidget(self.res_stack)
        col.addWidget(card, 1)

        self.detail = DetailPanel()
        self.detail.replay.connect(self._replay)
        col.addWidget(self.detail, 0)

        self.curve_view.hoveredMinimum.connect(self.list_intervals.setLinked)
        self.heatmap_view.hoveredTriad.connect(self.list_triads.setLinked)
        self.surface_view.hoveredTriad.connect(self.list_triads.setLinked)
        card.setMinimumHeight(200)
        wrap.setObjectName("plain")
        wrap.setMinimumWidth(240)
        return wrap

    def _build_statusbar(self):
        row = QHBoxLayout()
        row.setContentsMargins(4, 0, 4, 0)
        row.setSpacing(10)
        self.status_dot = QLabel()
        self.status_dot.setFixedSize(8, 8)
        self.status_label = QLabel()
        self.status_label.setObjectName("statusText")
        self.status_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.status_label.setMinimumWidth(1)
        self.view_hint = QLabel()
        self.view_hint.setObjectName("hint")
        row.addWidget(self.status_dot, 0, Qt.AlignVCenter)
        row.addWidget(self.status_label, 1)
        row.addWidget(self.view_hint, 0)
        return row

    # ── helpers ────────────────────────────────────────────────────────────

    def _cards(self):
        return (self.card_a, self.card_b, self.card_c)

    def _set_dot(self, role):
        self._dot_role = role
        self.status_dot.setStyleSheet(f"background: {getattr(theme, role)}; border-radius: 4px;")

    def _status(self, text, role="BLUE", kind="info"):
        self.status_label.setText(text)
        self._set_dot(role)
        self._status_kind = kind

    def _notify(self, text, kind="ok", action=None):
        self.toast.show_message(text, kind, action)

    def _refresh_chrome_icons(self):
        dpr = max(self.devicePixelRatioF(), QApplication.primaryScreen().devicePixelRatio())
        pm = icon_pixmap("ph.waves", theme.BLUE, 26, dpr)
        if pm is not None:
            self.logo.setPixmap(pm)
        dark = is_dark()
        self.btn_theme.setIconName("ph.sun" if dark else "ph.moon")
        self.btn_theme.setToolTip("Switch to the light theme" if dark else
                                  "Switch to the dark theme")

    def _label_voice_tabs(self):
        if not hasattr(self, "voice_seg"):
            return
        for i, card in enumerate(self._cards()):
            text = card.letter
            if card.is_linked():
                text += f" = {card.source_name()}"
            self.voice_seg.setLabel(i, text)
            self.voice_seg.setColor(i, card.color)

    def _switch_tab(self, index, animate=True):
        self._ensure_view(index)
        if self.stack.currentIndex() != index:
            if animate:
                crossfade(self.stack, lambda: self.stack.setCurrentIndex(index), 200)
            else:
                self.stack.setCurrentIndex(index)
        if self.tabs.currentIndex() != index:
            self.tabs.setCurrentIndex(index, animate=animate)
        self.shade_seg.setVisible(index == 1 and HAS_GL)
        self.btn_export.setVisible(index < 3)
        self.btn_reset_view.setVisible(index < 3)
        title, sub = self.VIEW_TITLES[index]
        self.view_title.setText(title)
        self.view_sub.setText(sub)
        self.view_hint.setText(self.VIEW_HINTS[index])
        self.curve_view.hideCrosshair()
        self.heatmap_view.hideCrosshair()
        self._fit_plot_header()

    # ── responsive layout ──────────────────────────────────────────────────

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_layout()

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Resize:
            if obj is getattr(self, "plot_card", None):
                self._fit_plot_header()
            elif obj is getattr(self, "plot_wrap", None):
                self._fit_overtones()
        return super().eventFilter(obj, event)

    def _fit_layout(self):
        """Fit the panels and the top bar to the window, dropping extras as it narrows."""
        root = self.centralWidget()
        if root is None or not hasattr(self, "splitter"):
            return
        w = root.width() - 24
        # Never narrower than the cards inside, so their right edges aren't cut off.
        bar = self.sidebar.verticalScrollBar().sizeHint().width()
        self.sidebar.setMinimumWidth(self.sidebar.widget().minimumSizeHint().width() + bar)
        narrow = w < self.NARROW_BELOW
        if narrow != self._narrow:
            self._narrow = narrow
            self.btn_panel.setVisible(narrow)
            self._apply_side_panels()
        # The tabs stay centred, so both sides need room for the wider of the two.
        right = self._top_right.sizeHint().width()
        full_left = 40 + self.title_box.sizeHint().width()
        for show_title, compact in ((True, False), (False, False), (False, True)):
            left = full_left if show_title else 30
            if self.tabs.widthFor(compact) + 2 * max(left, right) + 28 <= w:
                break
        self.title_box.setVisible(show_title)
        self.tabs.setCompact(compact)
        self.view_hint.setVisible(w >= 1100)

    def _fit_plot_header(self):
        if not hasattr(self, "plot_card"):
            return
        avail = self.plot_card.width() - 26
        buttons = (self.btn_export, self.btn_reset_view)
        stages = ((True, True, False), (True, False, False), (True, False, True),
                  (False, False, True))
        for title, sub, compact in stages:
            self.view_title.setVisible(title)
            self.view_sub.setVisible(sub)
            for b in buttons:
                b.setCompact(compact)
            self._plot_head.invalidate()
            if self._plot_head.sizeHint().width() <= avail:
                break

    def _fit_overtones(self):
        """Give a short plot area to the plot itself; the overtones come back with room."""
        h = self.plot_wrap.height()
        if not self.overtone_card.isHidden() and h < 430:
            self.overtone_card.hide()
        elif self.overtone_card.isHidden() and h > 470:
            self.overtone_card.show()

    def _apply_side_panels(self):
        results = self._narrow and self._show_results
        self.sidebar.setVisible(not results)
        self.results_panel.setVisible(not self._narrow or results)
        self.btn_panel.setIconName("ph.sliders-horizontal" if results else "ph.list-numbers")
        self.btn_panel.setToolTip("Show the voices and settings" if results
                                  else "Show the results and inspector")

    def _toggle_side_panel(self):
        self._show_results = not self._show_results
        crossfade(self.body, self._apply_side_panels, 200)

    def _view_xmax(self):
        """Upper ratio currently shown on the curve."""
        return self.curve["max_interval"] if self.curve is not None else self.max_interval

    def _reset_view(self):
        i = self.stack.currentIndex()
        if i == 0 and self.curve is not None:
            self.curve_view.setViewRatioRange(self._view_xmax(), animate=True)
        elif i == 1:
            self.surface_view.resetView(animate=True)
        elif i == 2:
            self.heatmap_view.resetRange(animate=True)

    def _settings_values(self):
        """Parse the analysis fields, flagging each bad one; returns (values, problems)."""
        values, problems = {}, []
        for key, field, test, message in (
                ("ref", self.f_ref, lambda v: v > 0, "Fundamental must be above 0 Hz"),
                ("max", self.f_max, lambda v: v > 1.0, "Max ratio must be above 1"),
                ("step", self.f_step, lambda v: v > 0, "3D step must be above 0")):
            try:
                v = float(field.text())
                ok = math.isfinite(v) and test(v)
            except ValueError:
                ok, message = False, "Settings must be numbers"
            field.setInvalid(not ok, message)
            if ok:
                values[key] = v
            else:
                problems.append(message)
        if not problems:
            n = math.ceil((values["max"] - 1.0) / values["step"] - 1e-9)
            if n > MAX_GRID:
                problems.append(f"3D grid would be {n:,} \u00d7 {n:,} points (limit {MAX_GRID:,}) "
                                f"\u2014 raise 3D STEP or lower MAX RATIO")
            elif n < 3:
                problems.append("MAX RATIO is too close to 1 for this 3D STEP")
            for field in (self.f_max, self.f_step):
                field.setInvalid(bool(problems), problems[0] if problems else None)
        self.settings_error.setText(problems[0] if problems else "")
        self.settings_error.setVisible(bool(problems))
        return values, problems

    def _read_settings(self):
        values, problems = self._settings_values()
        if problems:
            self._status(problems[0], "RED", "input-error")
            return False
        self.ref_freq, self.max_interval, self.step_3d = values["ref"], values["max"], values["step"]
        return True

    # ── computation ────────────────────────────────────────────────────────

    def analyse(self):
        """Recompute everything now and reset the views."""
        self._debounce.stop()
        self._submit(reset=True)

    def _on_inputs_changed(self):
        self._debounce.start(0 if self._dragging else 200)

    def _on_settings_changed(self):
        _, problems = self._settings_values()
        if not problems:
            self._debounce.start(350)

    def _on_dragging(self, active):
        self._dragging = active
        # Drag-time jobs skip the heatmap contours; one more pass draws them.
        if not active:
            self._debounce.start(0)

    def _submit(self, reset=False):
        if not self._read_settings():
            return
        spectra = []
        for card in self._cards():
            spec, err = card.parsed()
            if spec is None:
                self._status(f"Voice {card.letter}: {err}", "RED", "input-error")
                return
            spectra.append(spec)
        self._job_reset = (self._job_reset or reset or self.curve is None
                           or self.curve["max_interval"] != self.max_interval)
        self._gen = self.worker.submit(dict(spectra=tuple(spectra), ref=self.ref_freq,
                                            max_interval=self.max_interval,
                                            step_3d=self.step_3d,
                                            contours=not self._dragging),
                                       preempt=not self._dragging)
        self._busy = True
        if not self._slow.isActive():
            self._slow.start()

    def _show_busy(self):
        if self._busy and self._ready and not self._dragging:
            self.activity.start()
            self._status("Computing dissonance space\u2026", "YELLOW", "busy")

    def _note_compiling(self):
        if not self._ready:
            self.activity.start()
            self._status("Compiling the dissonance engine \u2014 first launch only, "
                         "cached afterwards\u2026", "YELLOW", "busy")

    def _on_ready(self):
        self._ready = True
        self._warm_note.stop()

    def _on_progress(self, gen, fraction):
        if gen == self._gen:
            self.activity.setProgress(fraction)

    def _on_stage(self, gen, name, payload):
        if name == "contours":
            if gen == self._shown_gen:
                self._contours = payload["contours"]
                if self.stack.currentIndex() == 2 and 2 not in self._dirty:
                    self.heatmap_view.setContours(self._contours)
            return
        if gen <= self._shown_gen:
            return
        if gen != self._stage_gen:
            self._stage_gen = gen
            self._partial = {}
        self._partial.update(payload)
        if name == "curve":
            first = self.curve is None
            self.curve = payload
            if self.chords_page is not None:
                self.chords_page.setAnalysisRange(self.max_interval, self.step_3d)
            self.curve_view.setData(payload["ratios_2d"], payload["diss_2d"],
                                    payload["minima_x"], payload["minima_y"],
                                    payload["max_interval"], reset_view=self._job_reset,
                                    animate=not first and not self._dragging)
            self._fill_intervals()
        elif name == "surface":
            self._surface_wait.start()
        else:
            self._surface_wait.stop()
            self._shown_gen = gen
            self.data = dict(self._partial)
            self._contours = None
            if self._surface_renderer is not None:
                self._surface_renderer.close()
                self._surface_renderer = None
            if gen == self._gen:
                self._finish_job()
            self._refresh_triads(animate=not self._dragging)

    def _finish_job(self):
        self._busy = False
        self._job_reset = False
        self._slow.stop()
        self.activity.finish()
        if self._status_kind in ("busy", "input-error", "analysis-error"):
            self._status("Ready \u2014 click any plot or list entry to hear it", "GREEN")

    def _show_surface_early(self):
        """Slow triad search (no Numba): show the surface before its markers arrive."""
        p = self._partial
        if "x_3d" in p and "tri_x" not in p:
            empty = np.array([])
            self._view3d = (p["x_3d"], p["y_3d"], p["z_3d"], empty, empty, empty)
            self._contours = None
            self._dirty = {1, 2}
            self._ensure_view(self.stack.currentIndex())
            self._set_bar_levels(p["z_3d"])

    def _set_bar_levels(self, z):
        for bar in (self.surface_bar, self.heatmap_bar):
            bar.setLevels(float(z.min()), float(z.max()))

    def _on_failed(self, gen, message):
        if gen != self._gen:
            return
        self._busy = False
        self._slow.stop()
        self.activity.finish()
        self._status(f"Computation failed: {message}", "RED", "analysis-error")
        self._notify(f"Computation failed: {message}", "error")

    def _fill_intervals(self):
        if self.curve is None:
            return
        xmax = self._view_xmax()
        pairs = [(x, y) for x, y in zip(self.curve["minima_x"], self.curve["minima_y"])
                 if x <= xmax]
        if self.sort_seg.currentIndex() == 0:
            pairs.sort(key=lambda p: p[1])
        else:
            pairs.sort(key=lambda p: p[0])
        rows = [(f"{x:.4f}",
                 f"{ratio_to_cents(x):.0f}\u00a2  \u00b7  {ratio_to_interval_name(x)}",
                 float(y), float(x))
                for x, y in pairs]
        self.list_intervals.setRows(rows, "No consonant minima found")

    def _visible_triads(self, limit=10):
        """Best triads for display, optionally restricted to within one octave."""
        bx = self.data["tri_x"]
        cy = self.data["tri_y"]
        dz = self.data["tri_z"]
        if self.triad_seg.currentIndex() == 0:
            # 20-cent guard: anything nearer than this just reads as an octave.
            octave = 2.0 * 2 ** (-20 / 1200)
            keep = (bx < octave) & (cy < octave)
            bx, cy, dz = bx[keep], cy[keep], dz[keep]
        order = np.argsort(dz)[:limit]
        return bx[order], cy[order], dz[order]

    def _refresh_triads(self, animate=False):
        if self.data is None:
            return
        tx, ty, tz = self._visible_triads()
        d = self.data
        self._view3d = (d["x_3d"], d["y_3d"], d["z_3d"], tx, ty, tz)
        self._dirty = {1, 2}
        self._ensure_view(self.stack.currentIndex(), animate=animate)
        self._set_bar_levels(d["z_3d"])
        rows = [(f"1.000 : {bx:.3f} : {cy:.3f}",
                 f"{ratio_to_interval_name(bx)}  \u00b7  {ratio_to_interval_name(cy)}",
                 float(dz), (float(bx), float(cy)))
                for bx, cy, dz in zip(tx, ty, tz)]
        self.list_triads.setRows(rows, "No consonant triads found")

    def _ensure_view(self, index, animate=False):
        """Bring a 3D view up to date; hidden ones wait until they're shown."""
        if index not in self._dirty or self._view3d is None:
            return
        self._dirty.discard(index)
        x, y, z, tx, ty, tz = self._view3d
        if index == 1:
            self.surface_view.setData(x, y, z, tx, ty, tz, animate=animate,
                                      coarse=self._dragging)
        elif index == 2:
            self.heatmap_view.setData(x, y, z, tx, ty, tz)
            self.heatmap_view.setContours(self._contours)

    def _highlight_triad(self, bc):
        self.heatmap_view.setHighlight(bc)
        self.surface_view.setHighlight(bc)

    # ── playback ───────────────────────────────────────────────────────────

    def _sound(self, voices, label, letters="ABC", marker=None, ref=None):
        """Play *voices*, show their overtones, and remember them for WAV export.

        *ref* is their fundamental; by default the one in the sidebar.
        """
        ref = self.ref_freq if ref is None else ref
        self._last_sound = (voices, label, letters, marker, ref)
        self._overtone_ref = ref
        self._shown_overtones = [(letters[i], spec, ratio)
                                 for i, (spec, ratio) in enumerate(voices)]
        matches = self._show_overtones(animate=True)
        if self.engine.play(synthesize_multi(voices, ref, **self._play_style())):
            self._set_sounding(marker)
        return matches

    def _play_chord(self, chord, style=None):
        """Play a chord from the chord lists; *style* also becomes the playback style."""
        if style is not None:
            index = list(PLAY_STYLES).index(style)
            if index != self.style_seg.currentIndex():
                self.style_seg.setCurrentIndex(index)
                self._on_style_changed(index)
        ratios = chord_ratios(chord)
        voices = list(zip(chord["spectra"], ratios))
        ref = chord["ref"]
        matches = self._sound(voices, f"chord_{chord['name']}", marker=("chord", chord.get("_id")),
                              ref=ref)
        rel = [r / ratios[0] for r in ratios]
        d = chord.get("_diss")
        if len(rel) == 1:
            self.detail.show_note(ratios[0])
        elif len(rel) == 2:
            self.detail.show_interval(rel[1], d, matches)
        else:
            self.detail.show_triad(rel[1], rel[2], d, matches)
        played = list(PLAY_STYLES)[self.style_seg.currentIndex()]
        self._status(f"\u201c{chord['name']}\u201d \u00b7 {played} \u00b7 "
                     f"{note_text(ref)} ({format_hz(ref)} Hz)", "GREEN")

    def _on_style_changed(self, index):
        if index == self._style_index:
            return
        self._style_lengths[self._style_index] = self.f_duration.text()
        self._style_index = index
        self.f_duration.edit.setText(self._style_lengths[index])

    def _play_style(self):
        return dict(style=list(PLAY_STYLES)[self.style_seg.currentIndex()],
                    arpeggio=self.arpeggio.isChecked())

    def _show_overtones(self, animate=False):
        shown = self._shown_overtones
        if not shown:
            return 0
        matches = self.overtone_view.setVoices(shown, self._overtone_ref, animate=animate)
        dots = "  ".join(f"<span style='color:{VOICE_COLORS[l]}'>\u25cf</span> "
                         f"{l} {ratio:.3f}" for l, _, ratio in shown)
        key = (f"  \u00b7  <span style='color:{theme.TEXT}'>\u25ef</span> shared"
               if len(shown) > 1 else "")
        self.overtone_legend.setText(dots + key)
        self.overtone_info.setText(
            f"{matches} shared partials" if len(shown) > 1 else "single voice")
        return matches

    def _set_sounding(self, marker):
        kind = marker[0] if marker else None
        self.curve_view.setPlaying(marker[1] if kind == "interval" else None)
        bc = (marker[1], marker[2]) if kind == "triad" else None
        self.heatmap_view.setPlaying(bc)
        self.surface_view.setPlaying(bc)
        if self.chords_page is not None:
            self.chords_page.setPlaying(marker[1] if kind == "chord" else None)

    def _on_audio_activity(self, active):
        if not active and self._glide is None:
            self._set_sounding(None)

    def _play_card(self, card, label=None, message=None):
        """Play one voice alone at the fundamental; *label* names it for WAV export."""
        if not self._read_settings():
            return
        spec, err = card.parsed()
        if spec is None:
            self._status(f"Voice {card.letter}: {err}", "RED", "input-error")
            return
        self._status(message or f"Playing voice {card.letter} alone", "GREEN")
        self._sound([(spec, 1.0)], label or f"voice_{card.letter}", letters=card.letter)
        self.detail.show_voice(card.letter, card.combo.currentText())

    def _diss_at_ratio(self, ratio):
        if self.curve is None:
            return None
        r = self.curve["ratios_2d"]
        i = int(np.argmin(np.abs(r - ratio)))
        return float(self.curve["diss_2d"][i])

    def _diss_at_triad(self, rb, rc):
        if self.data is None:
            return None
        return self.data["diss_at"](rb, rc)

    def _voice_specs(self, n):
        """Spectra of voices A, B (and C if *n* is 3), or None after flagging bad input."""
        if not self._read_settings():
            return None
        specs = [card.get_spectrum() for card in self._cards()[:n]]
        if any(s is None for s in specs):
            self._status("Voice A or B has invalid input" if n == 2 else
                         "One of the voices has invalid input", "RED", "input-error")
            return None
        return specs

    def _play_interval_ratio(self, ratio):
        specs = self._voice_specs(2)
        if specs is None:
            return
        spec_a, spec_b = specs
        d = self._diss_at_ratio(ratio)
        tail = f" \u00b7 diss {d:.3f}" if d is not None else ""
        self._status(f"A 1.000 + B {ratio:.4f}  ({ratio_to_interval_name(ratio)}){tail}",
                     "GREEN")
        matches = self._sound([(spec_a, 1.0), (spec_b, ratio)], f"interval_{ratio:.4f}",
                              marker=("interval", ratio))
        self.detail.show_interval(ratio, d, matches)
        self.list_intervals.selectPayload(float(ratio))

    def _play_triad_ratio(self, rb, rc):
        specs = self._voice_specs(3)
        if specs is None:
            return
        spec_a, spec_b, spec_c = specs
        d = self._diss_at_triad(rb, rc)
        tail = f" \u00b7 diss {d:.3f}" if d is not None else ""
        self._status(f"A 1.000 + B {rb:.3f} + C {rc:.3f}{tail}", "GREEN")
        matches = self._sound([(spec_a, 1.0), (spec_b, rb), (spec_c, rc)],
                              f"triad_{rb:.3f}_{rc:.3f}", marker=("triad", rb, rc))
        self.detail.show_triad(rb, rc, d, matches)
        self.list_triads.selectPayload((float(rb), float(rc)))

    def _manual_ratio(self, field, what):
        """The ratio in a manual-playback field, or None after flagging it."""
        try:
            return parse_ratio(field.text())
        except ValueError:
            self._status(f"{what} must be {RATIO_HELP}", "RED", "input-error")
            return None

    def _play_manual_interval(self):
        ratio = self._manual_ratio(self.f_interval, "Interval")
        if ratio is not None:
            self._play_interval_ratio(ratio)

    def _play_manual_note(self):
        ratio = self._manual_ratio(self.f_note, "Note")
        if ratio is None or not self._read_settings():
            return
        spec_a, err = self.card_a.parsed()
        if spec_a is None:
            self._status("Voice A has invalid input", "RED", "input-error")
            return
        self._status(f"A {ratio:.4f} alone  ({ratio_to_interval_name(ratio)})", "GREEN")
        self._sound([(spec_a, ratio)], f"note_{ratio:.4f}")
        self.detail.show_note(ratio)

    def _play_manual_triad(self):
        try:
            parts = parse_ratios(self.f_triad.text())
        except ValueError:
            self._status(f"Triad needs two ratios (B, C), each {RATIO_HELP}", "RED",
                         "input-error")
            return
        if len(parts) != 2:
            self._status("Enter exactly two ratios (B, C)", "RED", "input-error")
            return
        self._play_triad_ratio(parts[0], parts[1])

    def _replay(self):
        if self._last_sound is None:
            self._status("Nothing to replay yet \u2014 play something first", "RED",
                         "input-error")
            return
        voices, label, letters, marker, ref = self._last_sound
        self._sound(voices, label, letters, marker, ref)
        self._status(f"Replaying {label.replace('_', ' ')}", "GREEN")

    # ── fundamental (piano picker) ─────────────────────────────────────────

    def _field_freq(self):
        """The fundamental typed in the field, or None if it isn't a valid frequency."""
        try:
            f = float(self.f_ref.text())
        except ValueError:
            return None
        return f if math.isfinite(f) and f > 0 else None

    def _update_note_button(self):
        f = self._field_freq()
        self.btn_note.setText(note_text(f) if f is not None else "Piano")

    def _open_piano(self):
        top_left = self.f_ref.mapToGlobal(QPoint(0, 0))
        bottom_right = self.btn_note.mapToGlobal(QPoint(self.btn_note.width() - 1,
                                                        self.btn_note.height() - 1))
        self._popup_piano("main", QRect(top_left, bottom_right),
                          self._field_freq() or self.ref_freq)

    def _popup_piano(self, target, anchor, freq):
        """Open the piano for the sidebar ("main") or the chord editor ("chords")."""
        if self.piano.isVisible():
            self.piano.dismiss()
            return
        self._piano_target = target
        if target == "main":
            self.piano.popup(anchor, freq)
        else:
            self.piano.popup(anchor, freq, "FUNDAMENTAL  \u00b7  CHORD",
                             "Play the chord at this fundamental  (Space)")

    def _on_piano_note(self, freq):
        if self._piano_target == "chords":
            self.chords_page.setFundamental(freq)
            self.chords_page.preview()
            return
        self.f_ref.edit.setText(format_hz(freq))
        self._play_fundamental()

    def _on_piano_play(self):
        if self._piano_target == "chords":
            self.chords_page.preview()
        else:
            self._play_fundamental()

    def _play_fundamental(self):
        if not self._read_settings():
            return
        name = describe_freq(self.ref_freq)[1]
        self._play_card(self.card_a, f"fundamental_{name}",
                        f"Fundamental {note_text(self.ref_freq)} \u00b7 {self.ref_freq:.2f} Hz "
                        f"\u2014 voice A alone")

    # ── presets and undo ───────────────────────────────────────────────────

    def _current_card(self):
        return self._cards()[self.voice_stack.currentIndex()]

    def _history_step(self, step):
        card = self._current_card()
        if card.undo() if step < 0 else card.redo():
            self._status(f"{'Undid' if step < 0 else 'Redid'} a change to voice {card.letter}",
                         "BLUE")
        else:
            self._status(f"Nothing to {'undo' if step < 0 else 'redo'} for voice "
                         f"{card.letter}", "MUTED")

    def _open_preset_popover(self, card):
        if self.preset_pop.isVisible():
            self.preset_pop.dismiss()
            return
        if card.get_spectrum() is None:
            self._status(f"Voice {card.letter} has invalid input \u2014 fix it before saving",
                         "RED", "input-error")
            return
        self._preset_card = card
        current = card.user_preset_name()
        kind, _ = card._kind()
        base = card.combo.currentText() if kind == "preset" else f"Voice {card.letter}"
        suggestion = current or self._unique_preset_name(f"My {base}")
        top_left = card.combo.mapToGlobal(QPoint(0, 0))
        bottom_right = card.btn_save.mapToGlobal(QPoint(card.btn_save.width() - 1,
                                                        card.btn_save.height() - 1))
        self.preset_pop.popup(QRect(top_left, bottom_right), self.presets, card.letter,
                              current, suggestion)

    def _unique_preset_name(self, base):
        names = set(self.presets.names())
        if base not in names:
            return base
        k = 2
        while f"{base} {k}" in names:
            k += 1
        return f"{base} {k}"

    def _save_preset(self, name):
        card = self._preset_card
        spec = card.get_spectrum() if card is not None else None
        if spec is None:
            return
        try:
            self.presets.save(name, spec["freq"], spec["amp"])
        except OSError as exc:
            self._notify(f"Couldn't save the preset: {exc}", "error")
            return
        card.select_user_preset(name)
        self._label_voice_tabs()
        self._status(f"Saved voice {card.letter} as \u201c{name}\u201d", "GREEN")
        self._notify(f"Saved preset \u201c{name}\u201d \u2014 it's in every voice's menu", "ok")

    def _delete_preset(self, name):
        try:
            item = self.presets.delete(name)
        except OSError as exc:
            self._notify(f"Couldn't delete the preset: {exc}", "error")
            return
        if item is None:
            return

        def restore():
            try:
                self.presets.save(name, *item)
            except OSError as exc:
                self._notify(f"Couldn't restore the preset: {exc}", "error")

        self._status(f"Deleted preset \u201c{name}\u201d", "BLUE")
        self._notify(f"Deleted preset \u201c{name}\u201d", "info", ("Undo", restore))

    # ── glide (press and drag on the curve or heatmap) ─────────────────────

    def _glide_begin(self, kind, *ratios):
        specs = self._voice_specs(2 if kind == "interval" else 3)
        if specs is None:
            return
        letters = "ABC"[:len(specs)]
        values = [1.0, *ratios]
        if not self.engine.glide_begin(list(zip(specs, values)), self.ref_freq):
            return
        self._glide = dict(kind=kind, specs=specs, letters=letters, values=values)
        self._glide_ui()

    def _glide_move(self, *ratios):
        g = self._glide
        if g is None:
            return
        g["values"] = [1.0, *ratios]
        self.engine.glide_to(g["values"])
        if not self._glide_tick.isActive():
            self._glide_tick.start()

    def _glide_end(self):
        g = self._glide
        if g is None:
            return
        self.engine.glide_end()
        self._glide_tick.stop()
        self._glide_ui(final=True)
        voices = list(zip(g["specs"], g["values"]))
        if g["kind"] == "interval":
            r = g["values"][1]
            label, marker = f"interval_{r:.4f}", ("interval", r)
        else:
            rb, rc = g["values"][1:]
            label, marker = f"triad_{rb:.3f}_{rc:.3f}", ("triad", rb, rc)
        self._last_sound = (voices, label, g["letters"], marker, self.ref_freq)
        self._glide = None

    def _glide_ui(self, final=False):
        g = self._glide
        if g is None:
            return
        vals = g["values"]
        self._overtone_ref = self.ref_freq
        self._shown_overtones = [(g["letters"][i], spec, r)
                                 for i, (spec, r) in enumerate(zip(g["specs"], vals))]
        matches = self._show_overtones()
        verb = "Glided to" if final else "Gliding \u00b7"
        if g["kind"] == "interval":
            r = vals[1]
            d = self._diss_at_ratio(r)
            tail = f" \u00b7 diss {d:.3f}" if d is not None else ""
            self._status(f"{verb}  A 1.000 + B {r:.4f}  ({ratio_to_interval_name(r)}){tail}",
                         "GREEN")
            self._set_sounding(("interval", r))
            self.detail.show_interval(r, d, matches)
        else:
            rb, rc = vals[1], vals[2]
            d = self._diss_at_triad(rb, rc)
            tail = f" \u00b7 diss {d:.3f}" if d is not None else ""
            self._status(f"{verb}  A 1.000 + B {rb:.3f} + C {rc:.3f}{tail}", "GREEN")
            self._set_sounding(("triad", rb, rc))
            self.detail.show_triad(rb, rc, d, matches)

    # ── volume and theme ───────────────────────────────────────────────────

    def _on_volume(self, value):
        self.engine.set_volume((value / 100.0) ** 2)
        name = ("ph.speaker-x-fill" if value == 0 else
                "ph.speaker-low-fill" if value < 50 else "ph.speaker-high-fill")
        self.btn_mute.setIconName(name)
        self.btn_mute.setToolTip("Unmute" if value == 0 else "Mute")

    def _toggle_mute(self):
        if self.volume.value() > 0:
            self._muted_volume = self.volume.value()
            self.volume.setValue(0)
        else:
            self.volume.setValue(self._muted_volume or 80)

    def _toggle_theme(self):
        target = PAPER_PALETTE if is_dark() else DARK_PALETTE

        def change():
            apply_app_theme(QApplication.instance(), target)
            self._restyle()

        crossfade(self.centralWidget(), change, 360)
        style_title_bar(self)

    def _restyle(self):
        """Re-read the active palette everywhere it was baked in at build time."""
        for card in self._cards():
            card.apply_palette()
        self.curve_view.apply_palette()
        self.heatmap_view.apply_palette()
        self.surface_view.apply_palette()
        self.surface_bar.apply_palette()
        self.heatmap_bar.apply_palette()
        self.overtone_view.apply_palette()
        self._show_overtones()
        self._set_dot(self._dot_role)
        self._label_voice_tabs()
        self._refresh_chrome_icons()
        self.detail.refresh()
        if self.curve is not None:
            self._fill_intervals()
        if self.data is not None:
            self._refresh_triads()
        for w in QApplication.allWidgets():
            w.update()

    # ── export ─────────────────────────────────────────────────────────────

    def _export_figure(self):
        if self.data is None:
            self._status("Nothing to export yet \u2014 wait for the analysis to finish", "RED",
                         "input-error")
            return
        index = self.stack.currentIndex()
        kind = self.VIEW_NAMES[index]
        if kind == "surface" and not HAS_GL:
            self._status("The 3D surface is unavailable on this machine", "RED", "input-error")
            return
        st = dict(SURFACE_DEFAULTS) if kind == "surface" else {
            **FIGURE_COMMON, **FIGURE_DEFAULTS[kind]}
        st.update(self._fig_state.get(kind, {}))
        data = self.data
        if kind == "curve":
            r = data["ratios_2d"]
            (x0, x1), _ = self.curve_view.viewRange()
            st["xmin"] = round(max(float(x0), float(r[0])), 3)
            st["xmax"] = round(min(float(x1), float(r[-1])), 3)
            st["ymax"] = 0.0
        else:
            data = dict(data, tri_vis=self._visible_triads())
        if kind == "surface":
            cam = self.surface_view.cameraParams()
            st.update(azimuth=float(cam["azimuth"]), elevation=float(cam["elevation"]),
                      distance=float(cam["distance"]), shading=self.surface_view.lit)

        self.curve_view.hideCrosshair()
        if kind == "surface":
            if self._surface_renderer is None:
                QApplication.setOverrideCursor(Qt.WaitCursor)
                try:
                    self._surface_renderer = SurfaceRenderer(data)
                finally:
                    QApplication.restoreOverrideCursor()
            self._surface_renderer.data = data
            editor = SurfaceEditor(self._surface_renderer, data, st, parent=self)
        else:
            editor = FigureEditor(kind, data, st, parent=self)
        style_title_bar(editor)
        editor.exec()
        # Text and style carry over to the next figure; ranges, camera and shading follow the view.
        skip = ("xmin", "xmax", "ymax", "shading") + SURFACE_CAMERA_KEYS
        self._fig_state[kind] = {k: v for k, v in editor.state.items() if k not in skip}
        path = editor.saved_path
        editor.deleteLater()
        if path:
            self._status(f"Figure saved to {Path(path).name}", "GREEN")
            self._notify(f"Figure saved to {Path(path).name}", "ok",
                         ("Show in folder", lambda: reveal_in_folder(path)))

    def _export_wav(self):
        if self._last_sound is None:
            self._status("Play something first, then save it", "RED", "input-error")
            return
        if not self._read_settings():
            return
        try:
            seconds = float(self.f_duration.text())
        except ValueError:
            self._status("Length must be a number of seconds", "RED", "input-error")
            return
        if not 0.05 <= seconds <= 600:
            self._status("Length must be between 0.05 and 600 seconds", "RED", "input-error")
            return

        voices, label, ref = self._last_sound[0], self._last_sound[1], self._last_sound[4]
        path, _ = QFileDialog.getSaveFileName(
            self, "Save sound", safe_filename(label) + ".wav", "WAV audio (*.wav)")
        if not path:
            return
        if not path.lower().endswith(".wav"):
            path += ".wav"
        try:
            write_wav(path, synthesize_multi(voices, ref, duration=seconds,
                                             **self._play_style()))
        except Exception as exc:
            self._status(f"Could not write the file: {exc}", "RED", "input-error")
            self._notify(f"Could not write the file: {exc}", "error")
            return
        message = f"Saved {seconds:g}\u202fs to {Path(path).name}"
        self._status(message, "GREEN")
        self._notify(message, "ok", ("Show in folder", lambda: reveal_in_folder(path)))

    # ── lifecycle ──────────────────────────────────────────────────────────

    def showEvent(self, event):
        super().showEvent(event)
        style_title_bar(self)
        self._refresh_chrome_icons()
        if not getattr(self, "_piano_warm", False):
            self._piano_warm = True
            QTimer.singleShot(0, self.piano.prewarm)
            QTimer.singleShot(0, self.preset_pop.prewarm)
            errors = [self.presets.load_error]
            if self.chords_page is not None:
                QTimer.singleShot(0, self.chords_page.name_pop.prewarm)
                errors.append(self.chord_store.load_error)
            errors = [e for e in errors if e]
            for k, error in enumerate(errors):
                QTimer.singleShot(800 + 5000 * k, lambda e=error: self._notify(e, "error"))
        if HAS_GL and not getattr(self, "_gl_warm", False):
            self._gl_warm = True
            QTimer.singleShot(0, self._prewarm_gl)

    def _prewarm_gl(self):
        """Show the GL page once behind a cover: its first appearance costs ~1 s."""
        cover = Cover(self.stack)
        cover.show()
        cover.raise_()
        self.stack.setCurrentIndex(1)
        state = {"done": False}

        def done():
            if state["done"]:
                return
            state["done"] = True
            self.stack.setCurrentIndex(self.tabs.currentIndex())
            cover.deleteLater()

        self.surface_view.frameSwapped.connect(done, Qt.SingleShotConnection)
        QTimer.singleShot(3000, done)

    def closeEvent(self, event):
        self.engine.close()
        self.worker.shutdown()
        if self.worker.isRunning():  # still compiling on a first launch
            self.worker.terminate()
            self.worker.wait(1000)
        if self._surface_renderer is not None:
            self._surface_renderer.close()
        super().closeEvent(event)
