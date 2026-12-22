"""The main application window."""

from __future__ import annotations

import html
import math
import time
from pathlib import Path

import numpy as np

from PySide6.QtCore import QEvent, QTimer, Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QApplication, QDialog, QFileDialog, QFrame,
                               QGridLayout, QHBoxLayout,
                               QLabel, QMainWindow, QScrollArea, QSizePolicy, QSlider,
                               QStackedWidget, QVBoxLayout, QWidget)

from . import theme
from .animation import ANIMATION_DEFAULTS
from .audio import AudioEngine, PLAY_STYLES, synthesize_multi, write_wav
from .chordlist import chord_ratios, ChordListPage, ChordListStore
from .export import (FIGURE_COMMON, FIGURE_DEFAULTS, FigureEditor, WaveformSweepSetup,
                     reveal_in_folder, safe_filename)
from .model import best_triads, MAX_GRID
from .music import (DEFAULT_REF, describe_freq, exact_hz, format_hz, format_ratio, note_text,
                    parse_hz, parse_ratio, parse_ratios, RATIO_HELP, ratio_to_cents,
                    ratio_to_interval_name)
from .reference import fit_surface_height, Reference, relabel_for_reference
from .piano import NoteButton, PianoPopup
from .plots import ColorBarStrip, CurveView, HeatmapView, OvertoneView
from .presets import PresetStore
from .recording import FILE_FILTER, load_recording, RecordingError
from .recording_panel import RecordingDialog
from .scale import kbm_text, scala_text, ScaleStore, toggle_degree
from .scale_panel import ScalePopover
from .scale_player import ScalePlayer
from .results import DetailPanel, ResultList
from .spectrum import PresetPopover, SpectrumCard, WaveformPreview
from .surface import HAS_GL, SurfaceView
from .surface_export import (SURFACE_CAMERA_KEYS, SURFACE_DEFAULTS, SurfaceEditor,
                             SurfaceRenderer)
from .sweep import apply_value, SweepController, SweepSetup
from .sweep_panel import SweepBar, SweepPopover
from .theme import (apply_app_theme, DARK_PALETTE, icon_pixmap, is_dark, PAPER_PALETTE,
                    style_title_bar, VOICE_COLORS)
from .widgets import (ActivityBar, Button, Card, Cover, crossfade, Field, global_rect,
                      LevelMeter, Segmented, SmoothScroller, ThrottledSplitter, Toast, Toggle)
from .worker import ComputeWorker


class _FundamentalTarget:
    """The sidebar's FUNDAMENTAL Hz field as the target of a fundamental sweep: the sweep
    writes each value into it, read-only meanwhile, and puts the text back after."""

    def __init__(self, window):
        self.w = window
        self._held = None       # the field's text before the sweep

    def value(self):
        return parse_hz(self.w.f_ref.text())

    def resting(self):
        """The fundamental (Hz) outside the sweep: as it was before it, or as it is now."""
        return parse_hz(self._held if self._held is not None else self.w.f_ref.text())

    def snapshot(self):
        self._held = self.w.f_ref.text()
        return self._held

    def restore(self, text):
        w = self.w
        self._held = None
        w.f_ref.edit.setText(text)
        hz = parse_hz(text)
        if hz is not None:
            w.ref_freq = hz

    def setLocked(self, locked):
        w = self.w
        w.f_ref.edit.setReadOnly(locked)
        w.btn_note.setEnabled(not locked)
        if locked and w.piano.isVisible() and w._piano_target == "main":
            w.piano.dismiss()

    def drive(self, hz):
        """Show *hz* as the fundamental, in text that reads back as exactly *hz*: the
        analysis that follows reads it from there."""
        w = self.w
        text = exact_hz(hz)
        # Each frame skips the field's own checks and the settings debounce: the sweep
        # asks for the analysis itself.
        w.f_ref.edit.blockSignals(True)
        w.f_ref.edit.setText(text)
        w.f_ref.edit.blockSignals(False)
        w.ref_freq = float(text)
        w._update_note_button()


class MainWindow(QMainWindow):

    VIEW_NAMES = ("curve", "surface", "heatmap", "chords")
    # Below this window width only one side panel (settings or results) shows at a time.
    NARROW_BELOW = 1060
    VIEW_TITLES = (
        ("Dissonance Curve", ""),
        ("Dissonance Surface", "voice A fixed \u00b7 voices B and C swept"),
        ("Dissonance Surface Heatmap", ""),
        ("Chord List", ""),
    )
    VIEW_HINTS = (
        "click to hear  \u00b7  drag to glide  \u00b7  shift-drag to pan  \u00b7  scroll to zoom",
        "drag to rotate  \u00b7  scroll to zoom  \u00b7  click the surface to hear the triad",
        "click to hear  \u00b7  drag to glide  \u00b7  shift-drag to pan  \u00b7  scroll to zoom",
        "\u25b6 plays a chord with the current sound  \u00b7  drag a chord by its grip to move it  \u00b7  "
        "double-click to edit it",
    )

    def __init__(self, chord_lists=False):
        """*chord_lists* adds the Chords tab (the testing build only)."""
        super().__init__()
        self.setWindowTitle("Dissonance Studio")
        self.resize(1680, 980)
        self.has_chords = chord_lists
        self.setMinimumSize(*((760, 400) if chord_lists else (700, 360)))

        self.ref_freq = DEFAULT_REF
        self.max_interval = 2.3
        self.step_3d = 0.005

        self.reference = None       # pinned Reference the analysis is normalized to
        self._ref_serial = 0        # last pin's token; stage payloads carry the one they used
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
        self._dragging = False      # continuous updates under way (see _set_live)
        self._live_sources = set()
        self._last_sound = None
        self._overtone_ref = self.ref_freq   # fundamental of the voices in the overtone view
        self._piano_target = "main"         # which fundamental the piano popup is setting
        self._glide = None
        self._shown_overtones = []
        self._fig_state = {}
        self._surface_renderer = None
        self._export_renderer = None    # the renderer an open surface editor is using
        self._sweep_open = False
        self._sweep_shared = False
        self._sweep_sound = False
        self._sweep_glide = None
        self._sweep_said = None
        self._sweep_overtones_at = 0.0
        self._dot_role = "BLUE"
        self._status_kind = "info"
        self._muted_volume = None
        self._recording_dir = None      # folder of the last recording opened

        self.engine = AudioEngine(self)
        self.worker = ComputeWorker(self)
        self.presets = PresetStore(parent=self)
        self.scales = ScaleStore(parent=self)
        self.scale = None           # the scale drawn over the curve, if any
        self._scale_last = None     # the scale controls' state when last on, for Scale
        self.chord_store = ChordListStore(parent=self) if chord_lists else None
        self._debounce = self._timer(200, self._submit)
        self._slow = self._timer(160, self._show_busy)
        self._surface_wait = self._timer(120, self._show_surface_early)
        self._glide_tick = self._timer(16, self._glide_ui)
        self._glide_tick.setTimerType(Qt.PreciseTimer)
        self._warm_note = self._timer(1500, self._note_compiling)
        self._rows_timer = self._timer(125, self._flush_rows)
        self._pending_rows = {}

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
        self._submit()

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
        self.splitter = ThrottledSplitter(Qt.Horizontal)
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
        self.preset_pop.accepted.connect(self._save_preset)
        self._preset_card = None

        self._fundamental_target = _FundamentalTarget(self)
        self.sweeper = SweepController(self._cards(), self, self._fundamental_target)
        self.sweeper.moved.connect(self._on_sweep_moved)
        self.sweeper.driven.connect(lambda: self._debounce.start(0))
        self.sweeper.stateChanged.connect(self._on_sweep_state)
        self.sweeper.live.connect(lambda on: self._set_live("sweep", on))
        self.sweep_pop = SweepPopover(self)
        self.sweep_pop.setSpectra([card.get_spectrum() for card in self._cards()])
        self.sweep_pop.setFundamental(self.ref_freq)
        self.sweep_pop.setSweep(self.sweeper.sweep)
        self.sweep_pop.changed.connect(self._on_sweep_settings)
        self.sweep_pop.playRequested.connect(self._sweep_play)
        self.scale_pop = ScalePopover(self.scales, self)
        self.scale_pop.scaleChanged.connect(self._on_scale_changed)
        self.scale_pop.failed.connect(lambda msg: self._notify(msg, "error"))
        self.scale_pop.saved.connect(
            lambda name: self._status(f"Saved scale \u201c{name}\u201d", "GREEN", "info"))
        self.scale_pop.exportRequested.connect(self._export_scala)
        self.scale_player = ScalePlayer(self.engine, self._scale_sound_source, self)
        self._update_note_button()
        self.scale_player.failed.connect(lambda msg: self._notify(msg, "error"))
        self.scale_player.connectPrompt.connect(self._prompt_midi)
        self.scale_player.stopRequested.connect(self._stop_audio)
        self.scale_player.fundamentalRequested.connect(self._on_midi_fundamental)
        self.scale_player.notesChanged.connect(self.curve_view.setScalePlaying)
        self.settings_page = QScrollArea()
        self.settings_page.setWidgetResizable(True)
        self.settings_page.setFrameShape(QFrame.NoFrame)
        self.settings_page.setWidget(self.scale_player)
        self.settings_window = QDialog(self)
        self.settings_window.setWindowTitle("Settings - Dissonance Studio")
        self.settings_window.setModal(False)
        self.settings_window.setMinimumSize(640, 360)
        settings_layout = QVBoxLayout(self.settings_window)
        settings_layout.setContentsMargins(16, 12, 16, 16)
        settings_layout.addWidget(self.settings_page)
        self.settings_window.finished.connect(
            lambda _: self.btn_settings.setChecked(False))
        self.scale_player.contentSizeChanged.connect(
            lambda: QTimer.singleShot(0, self._resize_settings_window))
        self.voice_seg.changed.connect(lambda _: self.scale_player.stop_all())
        self.style_seg.changed.connect(lambda _: self.scale_player.stop_all())
        if self.scale_player.load_error:
            self._notify(self.scale_player.load_error, "error")
        bar = self.sweep_bar
        bar.playClicked.connect(self._sweep_play)
        bar.stopClicked.connect(self.sweeper.stop)
        bar.closeClicked.connect(lambda: self._show_sweep(False))
        bar.scrubStarted.connect(self._sweep_scrub_start)
        bar.scrubMoved.connect(lambda f: self.sweeper.seek(f * self.sweeper.sweep.duration))
        bar.scrubEnded.connect(self._sweep_scrub_end)
        self._update_sweep_bar()

        QShortcut(QKeySequence("Ctrl+Z"), self, lambda: self._history_step(-1))
        QShortcut(QKeySequence("Ctrl+Y"), self, lambda: self._history_step(1))
        QShortcut(QKeySequence("Ctrl+Shift+Z"), self, lambda: self._history_step(1))
        QShortcut(QKeySequence(Qt.Key_Escape), self, self._stop_audio)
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
        titles.addWidget(title)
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
        self.btn_stop.clicked.connect(self._stop_audio)
        right.addWidget(self.btn_stop)
        right.addSpacing(2)
        right.addWidget(self._vsep())
        right.addSpacing(2)
        self.btn_theme = Button(icon="ph.sun", kind="ghost", tooltip="Switch to the light theme")
        self.btn_theme.clicked.connect(self._toggle_theme)
        right.addWidget(self.btn_theme)
        self.btn_settings = Button(icon="ph.gear-six", kind="ghost",
                                   tooltip="Keyboard and MIDI settings")
        self.btn_settings.setAccessibleName("Settings")
        self.btn_settings.setCheckable(True)
        self.btn_settings.clicked.connect(self._toggle_settings)
        right.addWidget(self.btn_settings)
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
        voice_row = QHBoxLayout()
        voice_row.setSpacing(8)
        self.voice_seg = Segmented(["A", "B", "C"])
        voice_row.addWidget(self.voice_seg, 1)
        self.btn_sweep = Button("Sweep", "ph.film-strip", height=28,
                                tooltip="Sweep the voices: move a partial of voice A, B or "
                                        "C, or the fundamental under all of them, over time "
                                        "and watch (and hear) everything follow")
        self.btn_sweep.setAccessibleName("Sweep the voices")
        self.btn_sweep.clicked.connect(self._on_sweep_button)
        policy = self.btn_sweep.sizePolicy()
        policy.setRetainSizeWhenHidden(True)      # hidden on Chords; the selector stays put
        self.btn_sweep.setSizePolicy(policy)
        voice_row.addWidget(self.btn_sweep, 0, Qt.AlignVCenter)
        voices.body.addLayout(voice_row)
        self.voice_stack = QStackedWidget()
        self.card_a = SpectrumCard("A", store=self.presets)
        self.card_b = SpectrumCard("B", copy_sources=[("A", self.card_a)], store=self.presets)
        self.card_c = SpectrumCard("C", copy_sources=[("A", self.card_a),
                                                      ("B", self.card_b)], store=self.presets)
        for card in self._cards():
            card.playRequested.connect(self._play_card)
            card.saveRequested.connect(self._open_preset_popover)
            card.waveformExportRequested.connect(self._export_waveform)
            card.recordingRequested.connect(self._open_recording)
            card.deleteRequested.connect(self._delete_preset)
            card.sourceChanged.connect(self._label_voice_tabs)
            card.spectrumChanged.connect(self._on_inputs_changed)
            card.dragging.connect(self._on_dragging)
            self.voice_stack.addWidget(card)
        self.voice_seg.changed.connect(lambda i: crossfade(
            self.voice_stack, lambda: self.voice_stack.setCurrentIndex(i), 170))
        voices.body.addWidget(self.voice_stack, 1)
        col.addWidget(voices, 1)
        self._label_voice_tabs()

        settings = Card("analysis")
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(8)
        self.f_ref = Field("FUNDAMENTAL Hz", format_hz(DEFAULT_REF))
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
        self.style_seg.setToolTip("How clicked sounds are played: plucked or held")
        style_row.addWidget(self.style_seg, 1)
        self.arpeggio = Toggle("Arpeggio",
                               tooltip="Bring the voices in one after another, then together")
        style_row.addWidget(self.arpeggio, 0)
        manual.body.addLayout(style_row)
        self.f_note = Field("Note A", "1.0", inline=True)
        self.f_interval = Field("A + B", "1.5", inline=True)
        self.f_triad = Field("Triad B, C", "1.25, 1.5", inline=True)
        rows = ((self.f_note, self._play_manual_note, "Play note A"),
                (self.f_interval, self._play_manual_interval, "Play A + B"),
                (self.f_triad, self._play_manual_triad, "Play triad B, C"))
        for field, slot, name in rows:
            field.edit.setToolTip(f"Type {RATIO_HELP}")
            row = QHBoxLayout()
            row.setSpacing(6)
            row.addWidget(field, 1)
            btn = Button(icon="ph.play-fill", kind="play")
            btn.setAccessibleName(name)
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
        self.btn_pin = Button("Pin", "ph.push-pin",
                              tooltip=self.PIN_TIP)
        self.btn_pin.reserveTexts("Pin", "Unpin")
        self.btn_pin.clicked.connect(self._on_pin_clicked)
        head.addWidget(self.btn_pin)
        self.btn_scale = Button("Scale", "ph.music-notes",
                                tooltip=self.SCALE_TIP)
        self.btn_scale.setCheckable(True)
        self.btn_scale.clicked.connect(self._on_scale_button)
        self.btn_scale_menu = Button(icon="ph.caret-down", tooltip=self.SCALE_MENU_TIP)
        self.btn_scale_menu.setFixedWidth(22)
        self.btn_scale_menu.setAccessibleName("Scale settings")
        self.btn_scale_menu.setAccessibleDescription(self.SCALE_MENU_TIP)
        self.btn_scale_menu.clicked.connect(self._on_scale_menu)
        scale_row = QHBoxLayout()
        scale_row.setSpacing(self.SCALE_MENU_GAP)
        scale_row.addWidget(self.btn_scale)
        scale_row.addWidget(self.btn_scale_menu)
        head.addLayout(scale_row)
        self.btn_export = Button("Save figure\u2026", "ph.image",
                                 tooltip="Export an image of the current figure")
        self.btn_export.clicked.connect(self._export_figure)
        head.addWidget(self.btn_export)
        self.btn_reset_view = Button("Reset view", "ph.arrow-counter-clockwise")
        # No tooltip even when compact; the name keeps the icon-only form accessible.
        self.btn_reset_view.setProperty("compactTip", False)
        self.btn_reset_view.setAccessibleName("Reset view")
        self.btn_reset_view.clicked.connect(self._reset_view)
        head.addWidget(self.btn_reset_view)
        for b in (self.btn_scale, self.btn_pin, self.btn_export,
                  self.btn_reset_view):
            b.setProperty("shrinkable", True)
            b.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        for label in (self.view_title, self.view_sub):
            label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
            label.setMinimumWidth(1)
            # Same row height with or without header buttons, so titles line up across tabs.
            label.setMinimumHeight(self.btn_pin.sizeHint().height())
        self.btn_panel = Button(icon="ph.list-numbers", kind="ghost",
                                tooltip="Show the results and inspector")
        self.btn_panel.clicked.connect(self._toggle_side_panel)
        self.btn_panel.hide()
        head.addWidget(self.btn_panel)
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
        self.sweep_bar = SweepBar()
        self.sweep_bar.hide()
        inner.addWidget(self.sweep_bar)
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
        cv.scaleDegreeToggled.connect(self._toggle_scale_degree)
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
        self.status_label.setStyleSheet(f"color: {theme.RED};" if role == "RED" else "")

    def _status(self, text, role="BLUE", kind="info"):
        self.status_label.setText(text)
        self._set_dot(role)
        self._status_kind = kind

    def _notify(self, text, kind="ok", action=None):
        self.toast.show_message(text, kind, action)

    def _prompt_midi(self, text, label, connect):
        # Connect once the toast has closed, so an error can replace the prompt.
        self.toast.show_message(text, "info", (label, lambda: QTimer.singleShot(0, connect)),
                                timeout=10000)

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
        for i, card in enumerate(self._cards()):
            text = card.letter
            if card.is_linked():
                text += f" = {card.source_name()}"
            self.voice_seg.setLabel(i, text)
            self.voice_seg.setColor(i, card.color)

    def _switch_tab(self, index, animate=True):
        self._ensure_view(index, animate=animate and index == 2)
        if self.stack.currentIndex() != index:
            if animate:
                crossfade(self.stack, lambda: self.stack.setCurrentIndex(index), 200)
            else:
                self.stack.setCurrentIndex(index)
        if self.tabs.currentIndex() != index:
            self.tabs.setCurrentIndex(index, animate=animate)
        self.shade_seg.setVisible(index == 1 and HAS_GL)
        self.btn_scale.setVisible(index == 0)
        self.btn_scale_menu.setVisible(index == 0)
        self.btn_sweep.setVisible(index < 3)
        self.btn_pin.setVisible(index < 3)
        self.btn_export.setVisible(index < 3)
        self.btn_reset_view.setVisible(index < 3)
        self._update_reference_ui()
        self.sweep_bar.setVisible(self._sweep_open and index < 3)
        title, sub = self.VIEW_TITLES[index]
        self.view_title.setText(title)
        self.view_sub.setText(sub)
        self.view_hint.setText(self.VIEW_HINTS[index])
        self._fit_view_hint()
        self.curve_view.hideCrosshair()
        self.heatmap_view.hideCrosshair()
        self._fit_plot_header()

    def _fit_settings_window(self, keep_width=False):
        available = self.screen().availableGeometry()
        player = self.scale_player
        widgets = [player] + player.findChildren(QWidget)
        for widget in widgets:
            widget.ensurePolished()
        # Activating a layout never reaches the layouts of child widgets such as the cards,
        # and hidden widgets ignore layout requests, so rows changed while Settings was
        # closed would keep their old sizes. Refresh every layout, innermost first.
        for widget in reversed(widgets):
            layout = widget.layout()
            if layout is not None and not widget.isWindow():
                layout.invalidate()
                layout.activate()
        margins = self.settings_window.layout().contentsMargins()
        scroll = self.settings_page.verticalScrollBar().sizeHint().width()
        if keep_width:
            width = self.settings_window.width() - margins.left() - margins.right() - scroll
        else:
            width = max(640, player.sizeHint().width())
        width = min(width, available.width() - 40
                    - margins.left() - margins.right() - scroll)
        # Reserve the taller input card, including wrapped MIDI status and scale help,
        # even while the computer-keyboard page is selected.
        player.input_pages.setMinimumHeight(max(
            max(card.sizeHint().height(), card.layout().totalHeightForWidth(width))
            for card in (player.computer_card, player.midi_card)))
        player.layout().invalidate()
        player.layout().activate()
        height = max(player.layout().totalHeightForWidth(width), player.sizeHint().height())
        self.settings_window.resize(
            min(width + margins.left() + margins.right() + scroll,
                available.width() - 40),
            min(height + margins.top() + margins.bottom(),
                available.height() - 80))

    def _resize_settings_window(self):
        if self.settings_window.isVisible():
            self._fit_settings_window(keep_width=True)

    def _toggle_settings(self):
        opening = not self.settings_window.isVisible()
        self.btn_settings.setChecked(opening)
        if opening:
            self.scale_player.refresh_ports()
            first = not getattr(self, "_settings_positioned", False)
            if first:
                self._fit_settings_window()
                self.settings_window.move(
                    self.frameGeometry().center() - self.settings_window.rect().center())
                self._settings_positioned = True
            style_title_bar(self.settings_window)
            self.settings_window.show()
            if first:
                # Showing gives the keyboard maps their real width, which can reflow their
                # key labels, so settle the height before the first paint.
                self._fit_settings_window(keep_width=True)
            self.settings_window.raise_()
            self.settings_window.activateWindow()
            self.scale_player.setFocus()
        else:
            self.settings_window.close()
            self.curve_view.setFocus()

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
        self._fit_view_hint()

    def _fit_view_hint(self):
        self.view_hint.setVisible(bool(self.view_hint.text())
                                  and self.centralWidget().width() - 24 >= 1100)

    def _fit_plot_header(self):
        """Pick the button and title forms from measured widths and apply only the result,
        so the header never passes through trial layouts."""
        avail = self.plot_card.width() - 26
        on_plot = self.stack.currentIndex() < 3
        buttons = (self.btn_scale, self.btn_pin, self.btn_export,
                   self.btn_reset_view)
        extra = self.btn_panel.sizeHint().width() if not self.btn_panel.isHidden() else None
        # The settings arrow sits beside Scale as one header item and never compacts.
        arrow = self.SCALE_MENU_GAP + self.btn_scale_menu.minimumWidth()

        def need(compact, shade, title, sub):
            widths = [extra] if extra else []
            if on_plot:
                widths += [b.widthFor(compact) + (arrow if b is self.btn_scale else 0)
                           for b in buttons]
                if shade:
                    widths.append(self.shade_seg.sizeHint().width())
            widths += [self.view_title.sizeHint().width()] * title
            widths += [self.view_sub.sizeHint().width()] * (sub and bool(self.view_sub.text()))
            return sum(widths) + 8 * len(widths)

        # Buttons: sized for the widest header (shading toggle included, title dropped), so
        # they keep one size on every view. The title only ever takes what is left over.
        compact = need(False, HAS_GL, False, False) > avail
        shade = HAS_GL and on_plot and self.stack.currentIndex() == 1
        for show_title, show_sub in ((True, True), (True, False), (False, False)):
            if need(compact, shade, show_title, show_sub) <= avail:
                break
        self.view_title.setVisible(show_title)
        self.view_sub.setVisible(show_sub and bool(self.view_sub.text()))
        if on_plot:
            for b in buttons:
                b.setCompact(compact)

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

    def _on_inputs_changed(self):
        self._debounce.start(0 if self._dragging else 200)

    def _on_settings_changed(self):
        _, problems = self._settings_values()
        if not problems:
            self._debounce.start(350)

    def _on_dragging(self, active):
        # Drag-time jobs skip the heatmap contours; one more pass draws them.
        self._set_live("drag", active)

    def _set_live(self, source, on):
        """Continuous updates (a partial being dragged, a sweep playing) get lighter,
        unmorphed analysis; once the last of them ends, one full pass follows."""
        was = self._dragging
        if on:
            self._live_sources.add(source)
        else:
            self._live_sources.discard(source)
        self._dragging = bool(self._live_sources)
        if was and not self._dragging:
            self._debounce.start(0)

    def _submit(self):
        """Send the current voices and settings to the worker (analysis is always live)."""
        if not self._read_settings():
            return
        spectra = []
        for card in self._cards():
            spec, err = card.parsed()
            if spec is None:
                self._status(f"Voice {card.letter}: {err}", "RED", "input-error")
                return
            spectra.append(spec)
        # The views reset on the first result and whenever MAX RATIO changes.
        self._job_reset = (self._job_reset or self.curve is None
                           or self.curve["max_interval"] != self.max_interval)
        params = dict(spectra=tuple(spectra), ref=self.ref_freq,
                      max_interval=self.max_interval, step_3d=self.step_3d,
                      contours=not self._dragging, live=self._dragging,
                      # Live updates skip the triad space while nothing on screen shows it;
                      # the full pass after them brings it up to date.
                      curve_only=self._dragging and not self._shows_triads())
        if self.sweeper.engaged:
            params["sweep"] = self._sweep_job(spectra)
        if self.reference is not None:
            params["reference"] = self.reference.params()
        self._gen = self.worker.submit(params, preempt=not self._dragging)
        self._busy = True
        if not self._slow.isActive():
            self._slow.start()

    def _shows_triads(self):
        """Whether the surface, the heatmap or the Triads list is on screen."""
        triads_list = self.res_tabs.currentIndex() == 1 and self.results_panel.isVisible()
        return self.stack.currentIndex() in (1, 2) or triads_list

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

    def _reference_id(self):
        return self.reference.token if self.reference is not None else None

    def _on_stage(self, gen, name, payload):
        # A result made against another reference (or none) is on the wrong scale.
        if name != "contours" and payload.get("reference_id") != self._reference_id():
            return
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
            self.curve_view.setSweepCurves(payload.get("sweep_curves"))
            self._show_reference_curve(payload["max_interval"])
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
                # A surface figure editor still open keeps its renderer; it is closed
                # once that editor is done.
                if self._surface_renderer is not self._export_renderer:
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
            if self.sweeper.engaged:
                self._sweep_said = None
                self._say_sweep()
            else:
                self._status("Ready \u2014 click any plot or list entry to hear it", "GREEN")

    def _show_surface_early(self):
        """Slow triad search (no Numba): show the surface before its markers arrive."""
        p = self._partial
        if "x_3d" in p and "tri_x" not in p:
            empty = np.array([])
            self._view3d = (p["x_3d"], p["y_3d"], p["z_3d"], empty, empty, empty,
                            p.get("levels"), self.reference is not None)
            self._contours = None
            self._dirty = {1, 2}
            self._ensure_view(self.stack.currentIndex())
            self._set_bar_levels(p["z_3d"], p.get("levels"))

    def _set_bar_levels(self, z, levels=None):
        lo, hi = levels if levels is not None else (float(z.min()), float(z.max()))
        for bar in (self.surface_bar, self.heatmap_bar):
            bar.setLevels(lo, hi)

    def _on_failed(self, gen, message):
        if gen != self._gen:
            return
        self._busy = False
        self._slow.stop()
        self.activity.finish()
        self._status(f"Computation failed: {message}", "RED", "analysis-error")
        self._notify(f"Computation failed: {message}", "error")

    # ── pinned reference ───────────────────────────────────────────────────

    def pin_reference(self):
        """Hold the current curve and surface as the reference, replacing any earlier one.
        From now on the analysis is normalized to the reference's peak."""
        d = self.data
        if d is None or self._busy or d.get("reference_id") != self._reference_id():
            self._status("Wait for the analysis to finish before pinning it", "RED",
                         "input-error")
            return False
        candidate = Reference.from_data(dict(d, ref_freq=self.ref_freq), self._ref_serial + 1)
        if candidate.zero_peak:
            text = (f"Can't pin: the {candidate.zero_peak} has no dissonance (its peak is 0), "
                    f"so there is nothing to measure against")
            self._status(text, "RED", "input-error")
            self._notify(text, "error")
            return False
        self._ref_serial += 1
        self.reference = candidate
        self._reference_changed("Pinned the current analysis as the reference — the "
                                "analysis is now measured against its peak")
        return True

    def clear_reference(self):
        """Drop the pinned reference; the analysis goes back to its own peak."""
        if self.reference is None:
            return
        self.reference = None
        self._reference_changed("Reference removed — the analysis is normalized to its "
                                "own peak again")

    def _reference_changed(self, message):
        self._show_reference_curve(self._view_xmax())
        if self._view3d is not None:
            self._show_reference_surface(float(self._view3d[0][-1]))
        self._update_reference_ui()
        self._debounce.start(0)
        self._status(message, "BLUE")

    def _show_reference_curve(self, xmax):
        if self.reference is None:
            self.curve_view.setReference(None, None)
        else:
            self.curve_view.setReference(*self.reference.curve(xmax))

    def _show_reference_surface(self, xmax):
        shown = self.reference.surface(xmax) if self.reference is not None else None
        self.surface_view.setReference(*(shown if shown is not None else (None, None, None)))

    SCALE_TIP = "Turn the scale overlay and keyboard playing on or off"
    SCALE_MENU_TIP = "Scale settings: choose the scale drawn on the curve"
    SCALE_MENU_GAP = 2
    PIN_TIP = ("Pin the current curve and surface as a fixed reference to compare against. "
               "While pinned, the analysis is normalized to the reference's peak")
    UNPIN_TIP = ("Remove the pinned reference and go back to normalizing the analysis to its "
                 "own peak. To replace it, unpin and pin again")

    def _on_pin_clicked(self):
        if self.reference is None:
            self.pin_reference()
        else:
            self.clear_reference()

    def _set_pin_button(self, pinned):
        """Pin / Unpin look; written through the stored full text while the button is
        compact, so a later un-compacting shows the current state."""
        b = self.btn_pin
        text, tip = ("Unpin", self.UNPIN_TIP) if pinned else ("Pin", self.PIN_TIP)
        b.setIconName("ph.push-pin-slash" if pinned else "ph.push-pin")
        if b.property("fullText") is not None:
            b.setProperty("fullText", text)
            b.setProperty("fullTip", tip)
        else:
            b.setText(text)
        b.setToolTip(tip)
        b.updateGeometry()

    def _update_reference_ui(self):
        self._set_pin_button(self.reference is not None)
        self._fit_plot_header()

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
        rows = [(format_ratio(x, fixed=True),
                 f"{ratio_to_cents(x):.0f}\u00a2  \u00b7  {ratio_to_interval_name(x)}",
                 float(y), float(x))
                for x, y in pairs]
        self._set_rows(self.list_intervals, rows, "No consonant minima found")

    def _set_rows(self, view, rows, empty):
        """Fill a result list; live updates refresh it a few times a second, not every
        frame, as nobody reads a list that fast and each repaint costs time."""
        if self._dragging:
            self._pending_rows[view] = (rows, empty)
            if not self._rows_timer.isActive():
                self._rows_timer.start()
            return
        self._pending_rows.pop(view, None)
        view.setRows(rows, empty)

    def _flush_rows(self):
        pending, self._pending_rows = self._pending_rows, {}
        for view, (rows, empty) in pending.items():
            view.setRows(rows, empty)

    def _visible_triads(self):
        """Best triads for display, optionally restricted to within one octave."""
        d = self.data
        return best_triads(d["tri_x"], d["tri_y"], d["tri_z"],
                           self.triad_seg.currentIndex() == 0)

    def _refresh_triads(self, animate=False):
        if self.data is None:
            return
        tx, ty, tz = self._visible_triads()
        d = self.data
        self._view3d = (d["x_3d"], d["y_3d"], d["z_3d"], tx, ty, tz, d.get("levels"),
                        d.get("reference_id") is not None)
        self._dirty = {1, 2}
        self._ensure_view(self.stack.currentIndex(), animate=animate)
        self._set_bar_levels(d["z_3d"], d.get("levels"))
        rows = [(f"1.000 : {bx:.3f} : {cy:.3f}",
                 f"{ratio_to_interval_name(bx)}  \u00b7  {ratio_to_interval_name(cy)}",
                 float(dz), (float(bx), float(cy)))
                for bx, cy, dz in zip(tx, ty, tz)]
        self._set_rows(self.list_triads, rows, "No consonant triads found")

    def _ensure_view(self, index, animate=False):
        """Bring a 3D view up to date; hidden ones wait until they're shown."""
        if index not in self._dirty or self._view3d is None:
            return
        self._dirty.discard(index)
        x, y, z, tx, ty, tz, levels, vs_reference = self._view3d
        if index == 1:
            self._show_reference_surface(float(x[-1]))
            self.surface_view.setData(x, y, z, tx, ty, tz, animate=animate,
                                      coarse=self._dragging, levels=levels,
                                      vs_reference=vs_reference)
        elif index == 2:
            self.heatmap_view.setData(x, y, z, tx, ty, tz, levels=levels, animate=animate)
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
        samples = synthesize_multi(voices, ref, **self._play_style())
        self._last_sound = (voices, label, letters, marker, ref)
        self._overtone_ref = ref
        self._shown_overtones = [(letters[i], spec, ratio)
                                 for i, (spec, ratio) in enumerate(voices)]
        matches = self._show_overtones(animate=True)
        if self.engine.play(samples):
            self._set_sounding(marker)
        return matches

    def _play_chord(self, chord):
        """Play a chord from the chord lists in the current playback style."""
        ratios = chord_ratios(chord)
        voices = list(zip(chord["spectra"], ratios))
        ref = chord["ref"]
        matches = self._sound(voices, f"chord_{chord['name']}",
                              marker=("chord", chord.get("_id")), ref=ref)
        rel = [r / ratios[0] for r in ratios]
        d = chord.get("_diss")
        if len(rel) == 1:
            self.detail.show_note(ratios[0])
        elif len(rel) == 2:
            self.detail.show_interval(rel[1], d, matches)
        else:
            self.detail.show_triad(rel[1], rel[2], d, matches)
        played = self._play_style()["style"]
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
                         f"{l} {html.escape(format_ratio(ratio, fixed=True))}"
                         for l, _, ratio in shown)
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

    @staticmethod
    def _interval_text(r, d):
        """Voices A + B at ratio *r* for the status line, with their dissonance *d* if known."""
        tail = f" \u00b7 diss {d:.3f}" if d is not None else ""
        return f"A 1.000 + B {format_ratio(r, fixed=True)}  ({ratio_to_interval_name(r)}){tail}"

    @staticmethod
    def _triad_text(rb, rc, d):
        """Voices A + B + C at ratios *rb*, *rc* for the status line, with *d* if known."""
        tail = f" \u00b7 diss {d:.3f}" if d is not None else ""
        return (f"A 1.000 + B {format_ratio(rb, fixed=True)} + "
                f"C {format_ratio(rc, fixed=True)}{tail}")

    def _play_interval_ratio(self, ratio):
        specs = self._voice_specs(2)
        if specs is None:
            return
        spec_a, spec_b = specs
        d = self._diss_at_ratio(ratio)
        self._status(self._interval_text(ratio, d), "GREEN")
        matches = self._sound([(spec_a, 1.0), (spec_b, ratio)], f"interval_{ratio:.3f}",
                              marker=("interval", ratio))
        self.detail.show_interval(ratio, d, matches)
        self.list_intervals.selectPayload(float(ratio))

    def _play_triad_ratio(self, rb, rc):
        specs = self._voice_specs(3)
        if specs is None:
            return
        spec_a, spec_b, spec_c = specs
        d = self._diss_at_triad(rb, rc)
        self._status(self._triad_text(rb, rc, d), "GREEN")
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
        spec_a = self.card_a.get_spectrum()
        if spec_a is None:
            self._status("Voice A has invalid input", "RED", "input-error")
            return
        self._status(f"A {format_ratio(ratio, fixed=True)} alone  "
                     f"({ratio_to_interval_name(ratio)})", "GREEN")
        self._sound([(spec_a, ratio)], f"note_{ratio:.3f}")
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

    def _update_note_button(self):
        f = parse_hz(self.f_ref.text())
        self.btn_note.setText(note_text(f) if f is not None else "Piano")
        if f is not None and hasattr(self, "scale_player"):
            self.scale_player.set_fundamental(f)

    def _open_piano(self):
        self._popup_piano("main", global_rect(self.f_ref, self.btn_note),
                          parse_hz(self.f_ref.text()) or self.ref_freq)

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

    def _on_midi_fundamental(self, freq):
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

    def _refuse_locked(self, card):
        """True, after saying why, while a sweep keeps voice *card* from being edited."""
        if not card.is_locked():
            return False
        self._status(f"Voice {card.letter} is being swept \u2014 press \u25a0 on the sweep "
                     f"bar to stop it and edit the voice", "MUTED")
        return True

    def _history_step(self, step):
        card = self._current_card()
        if self._refuse_locked(card):
            return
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
        self.preset_pop.popup(global_rect(card.combo, card.btn_save), self.presets,
                              card.letter, current, suggestion)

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

    def _open_recording(self, card):
        """Choose an audio file, then pick partials for *card* from its spectrum."""
        if self._refuse_locked(card):
            return
        folder = self._recording_dir
        if folder is None:
            samples = Path(__file__).resolve().parent.parent / "samples"
            folder = str(samples) if samples.is_dir() else ""
        path, _ = QFileDialog.getOpenFileName(
            self, f"Overtone Extraction \u2014 voice {card.letter}", folder, FILE_FILTER)
        if not path:
            return
        self._recording_dir = str(Path(path).parent)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            rec = load_recording(path)
        except RecordingError as exc:
            self._notify(str(exc), "error")
            return
        finally:
            QApplication.restoreOverrideCursor()
        dialog = RecordingDialog(rec, card.letter, card.color, self.engine, parent=self)
        style_title_bar(dialog)
        try:
            if dialog.exec() != QDialog.Accepted:
                return
            ratios, amps = dialog.partials()
            hz = dialog.reference_hz() if dialog.set_fundamental() else None
        finally:
            dialog.deleteLater()
        if not ratios or not card.set_partials(ratios, amps):
            return
        if hz is not None:
            self.f_ref.edit.setText(format_hz(hz))
        self._label_voice_tabs()
        said = f"Voice {card.letter}: {len(ratios)} partials from {rec.name}"
        if hz is not None:
            said += f", fundamental {format_hz(hz)} Hz"
        self._status(said, "GREEN")

    # ── glide (press and drag on the curve or heatmap) ─────────────────────

    def _glide_begin(self, kind, *ratios):
        specs = self._voice_specs(2 if kind == "interval" else 3)
        if specs is None:
            return
        letters = "ABC"[:len(specs)]
        values = [1.0, *ratios]
        handle = self.engine.glide_begin(list(zip(specs, values)), self.ref_freq)
        if handle is None:
            return
        self._glide = dict(kind=kind, specs=specs, letters=letters, values=values,
                           handle=handle)
        self._glide_ui()

    def _glide_move(self, *ratios):
        g = self._glide
        if g is None:
            return
        g["values"] = [1.0, *ratios]
        self.engine.glide_to(g["values"])
        if g["kind"] == "interval":
            self.curve_view.setPlaying(float(ratios[0]))
        else:
            self.heatmap_view.setPlaying((float(ratios[0]), float(ratios[1])))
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
            label, marker = f"interval_{r:.3f}", ("interval", r)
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
            self._status(f"{verb}  {self._interval_text(r, d)}", "GREEN")
            if final or not self._glide_tick.isActive():
                self._set_sounding(("interval", r))
            self.detail.show_interval(r, d, matches)
        else:
            rb, rc = vals[1], vals[2]
            d = self._diss_at_triad(rb, rc)
            self._status(f"{verb}  {self._triad_text(rb, rc, d)}", "GREEN")
            if final or not self._glide_tick.isActive():
                self._set_sounding(("triad", rb, rc))
            self.detail.show_triad(rb, rc, d, matches)

    # ── scale overlay ──────────────────────────────────────────────────────

    def _on_scale_button(self):
        """Turn the overlay off, or back on with the last scale shown (12-TET at first, or
        when that saved scale is gone)."""
        pop = self.scale_pop
        if self.scale is not None:
            pop.set_state(dict(pop.state(), key="off"))
        else:
            pop.set_state(self._scale_last or dict(pop.state(), key="12", major=False))
            if self.scale is None:
                pop.set_state(dict(pop.state(), key="12", major=False))
        self.btn_scale.setChecked(self.scale is not None)

    def _on_scale_menu(self):
        if self.scale_pop.isVisible():
            self.scale_pop.dismiss()
        else:
            self.scale_pop.popup(global_rect(self.btn_scale).united(
                global_rect(self.btn_scale_menu)))

    def _on_scale_changed(self, scale):
        self.scale = scale
        key = self.scale_pop.state()["key"]
        self.scale_player.set_scale(
            self.scale_pop.playback_scale() if scale is not None else None,
            mode="tet" if key in ("12", "ntet") else "ratio",
            chromatic=key in ("12", "just"),
            finite=key == "custom" or key.startswith("user:"))
        self._resize_settings_window()
        if scale is not None:
            self._scale_last = self.scale_pop.state()
        self.curve_view.setScale(scale)
        self.btn_scale.setChecked(scale is not None)
        self.btn_scale.setIconName("ph.music-notes-fill" if scale is not None else "ph.music-notes")

    def _scale_sound_source(self):
        if not self._read_settings():
            return None
        card = self._current_card()
        spec, err = card.parsed()
        if spec is None:
            self._notify(f"Voice {card.letter}: {err}", "error")
            return None
        self._set_sounding(None)
        return spec, self.ref_freq, self._play_style()["style"]

    def _toggle_scale_degree(self, ratio):
        """Ctrl-click on the curve: add *ratio* to the custom scale, or remove it. The
        scale being edited starts from the one shown, or from nothing when it is off."""
        degrees = self.scale.degrees if self.scale else ()
        try:
            degrees = toggle_degree(degrees, ratio)
        except ValueError as exc:
            self._notify(str(exc), "error")
            return
        self.scale_pop.set_degrees(degrees)

    # ── sweep (a partial or the fundamental moving over time) ──────────────

    def _on_sweep_button(self):
        self._open_sweep_settings(self.btn_sweep)

    def _show_sweep(self, on):
        """Open or close the sweep bar; closing stops the sweep and restores the voice or
        the fundamental."""
        if not on:
            self.sweep_pop.dismiss()
            self.sweeper.stop()
        if on == self._sweep_open:
            return
        self._sweep_open = on
        visible = on and self.stack.currentIndex() < 3
        crossfade(self.plot_card, lambda: self.sweep_bar.setVisible(visible), 200)

    def _open_sweep_settings(self, anchor):
        if self.sweep_pop.isVisible():
            self.sweep_pop.dismiss()
            return
        self.sweep_pop.setSpectra([card.get_spectrum() for card in self._cards()])
        self.sweep_pop.setFundamental(self._fundamental_target.resting())
        self.sweep_pop.popup(global_rect(anchor))

    def _on_sweep_settings(self):
        pop, sw = self.sweep_pop, self.sweeper
        sw.setLoop(pop.loop.isChecked())
        if pop.sound.isChecked() != self._sweep_sound:
            self._sweep_sound = pop.sound.isChecked()
            self._sweep_sound_update()
        if pop.shared.isChecked() != self._sweep_shared:
            self._sweep_shared = pop.shared.isChecked()
            if sw.engaged:
                self._debounce.start(0)
        sweep = pop.sweep()
        if sweep is not None and sweep != sw.sweep:
            sw.setSweep(sweep)
        self._update_sweep_bar()

    def _sweep_play(self):
        sw = self.sweeper
        if sw.playing:
            sw.pause()
            return
        if self.sweep_pop.sweep() is None:
            self._status("The sweep settings need fixing first", "RED", "input-error")
            return
        engaging = not sw.engaged
        if not sw.play():
            s = sw.sweep
            if s.fundamental:
                self._status("Fix FUNDAMENTAL Hz to sweep it: the fundamental must be above "
                             "0 Hz", "RED", "input-error")
            else:
                self._status(f"Voice {s.letter} has no partial #{s.partial + 1}, or its "
                             f"spectrum is invalid", "RED", "input-error")
            return
        # Only a sweep that starts opens its bar; the settings menu alone never does.
        if not self._sweep_open:
            self._show_sweep(True)
        if engaging and not sw.sweep.fundamental:
            self._show_voice(sw.sweep.voice)

    def _show_voice(self, index):
        """Bring voice *index*'s card to the front of the sidebar."""
        if self.voice_stack.currentIndex() != index:
            self.voice_seg.setCurrentIndex(index)
            crossfade(self.voice_stack, lambda: self.voice_stack.setCurrentIndex(index), 170)

    def _sweep_scrub_start(self):
        self.sweeper.beginScrub()
        self._sweep_sound_update()

    def _sweep_scrub_end(self):
        self.sweeper.endScrub()
        self._sweep_sound_update()

    def _on_sweep_state(self):
        sw = self.sweeper
        self._update_sweep_bar()
        self._sweep_sound_update()
        if sw.engaged:
            self._say_sweep()
            return
        if self._sweep_said is not None:
            if sw.sweep.fundamental:
                self._status(f"Sweep stopped \u2014 the fundamental is back at "
                             f"{format_hz(self.ref_freq)} Hz", "BLUE")
            else:
                self._status(f"Sweep stopped \u2014 voice {sw.sweep.letter} is back as it was",
                             "BLUE")
        self._sweep_said = None
        self._sweep_overtones(force=True)

    def _on_sweep_moved(self):
        self._update_sweep_bar()
        if self.sweeper.engaged:
            self._say_sweep()
            self._sweep_sound_update()
            self._sweep_overtones()

    def _say_sweep(self):
        sw = self.sweeper
        s = sw.sweep
        verb = "Sweeping" if sw.playing else "Sweep paused:"
        text = (f"{verb} {s.describe()} {s.value_text(sw.value)}  \u00b7  "
                f"{sw.t:.1f} / {s.duration:.1f} s")
        if text != self._sweep_said:
            self._sweep_said = text
            self._status(text, "GREEN" if sw.playing else "BLUE")

    def _update_sweep_bar(self):
        sw = self.sweeper
        self.sweep_bar.setState(sw.playing, sw.engaged)
        self.sweep_bar.setPosition(sw.t, sw.sweep.duration)
        self.sweep_bar.setValueText(sw.sweep, sw.value if sw.engaged else None)

    def _sweep_affected(self, target):
        """Which voices a sweep of voice *target* moves: that voice and any that mirror it,
        directly or through another mirror."""
        cards = self._cards()
        out = []
        for card in cards:
            hit = False
            for _ in cards:
                if card is cards[target]:
                    hit = True
                    break
                card = card.source_card()
                if card is None:
                    break
            out.append(hit)
        return tuple(out)

    def _sweep_job(self, spectra):
        """The sweep's part of an analysis request. Its key changes with anything but the
        moving value, which tells the worker when to work out the sweep's scale again."""
        sw = self.sweeper.sweep
        affected = self._sweep_affected(sw.voice)
        still = apply_value(spectra, affected, sw, 0.0)
        # A fundamental sweep moves the fundamental itself, so it's no part of the key.
        ref = None if sw.fundamental else self.ref_freq
        key = (sw, affected, self._sweep_shared, ref, self.max_interval,
               self.step_3d, tuple((tuple(s["freq"]), tuple(s["amp"])) for s in still))
        return dict(key=key, sweep=sw, affected=affected, shared=self._sweep_shared)

    def _sweep_setup(self):
        """A snapshot of the voices and settings for a figure editor's own sweep, which
        never touches the live voices or sweep: (SweepSetup, None), or (None, why not)."""
        values, problems = self._settings_values()
        if problems:
            return None, problems[0]
        specs = [card.get_spectrum() for card in self._cards()]
        bad = [letter for letter, s in zip("ABC", specs) if s is None]
        if bad:
            return None, f"Voice {', '.join(bad)} has an invalid spectrum"
        return SweepSetup(specs, [self._sweep_affected(v) for v in range(3)], values["ref"],
                          values["max"], values["step"],
                          within_octave=self.triad_seg.currentIndex() == 0,
                          reference=self.reference), None

    def _sweep_voices(self, value=None):
        """What a sweep sounds: the last sound played from the voices, with their spectra
        as they are now, or else the swept voice (voice A for the fundamental) alone.
        *value* sets the swept partial."""
        last = self._last_sound
        if last is not None and not (last[3] and last[3][0] == "chord"):
            voices, _, letters, _, _ = last
            index = ["ABC".index(letter) for letter in letters[:len(voices)]]
            ratios = [r for _, r in voices]
        else:
            s = self.sweeper.sweep
            index, ratios = [0 if s.fundamental else s.voice], [1.0]
        cards = self._cards()
        specs = [cards[i].get_spectrum() for i in index]
        if any(s is None for s in specs):
            return None
        if value is not None:
            sw = self.sweeper.sweep
            affected = self._sweep_affected(sw.voice)
            specs = apply_value(specs, [affected[i] for i in index], sw, value)
        return list(zip(specs, ratios))

    def _sweep_sound_update(self):
        """Keep a held sound following the sweep while it plays or is scrubbed."""
        sw = self.sweeper
        if not (self._sweep_sound and sw.engaged and (sw.playing or sw.scrubbing)):
            self._release_sweep_sound()
            return
        g = self._glide
        if g is not None:
            # A glide on the plots is sounding: its notes follow the sweep too.
            cards = self._cards()
            specs = [cards["ABC".index(letter)].get_spectrum() for letter in g["letters"]]
            if all(s is not None for s in specs):
                g["specs"] = specs
                self.engine.glide_spectra(g["handle"], list(zip(specs, g["values"])))
            if sw.sweep.fundamental:
                self.engine.glide_ref(g["handle"], self.ref_freq)
            return
        voices = self._sweep_voices()
        if voices is None:
            return
        # A sound played meanwhile ends the held one; it starts again on the new notes.
        if (self._sweep_glide is not None
                and self.engine.glide_spectra(self._sweep_glide, voices)):
            if sw.sweep.fundamental:
                self.engine.glide_ref(self._sweep_glide, self.ref_freq)
            return
        s = sw.sweep
        loudest = [v for v in (self._sweep_voices(s.start), self._sweep_voices(s.end)) if v]
        self._sweep_glide = self.engine.glide_begin(voices, self.ref_freq, loudest)

    def _release_sweep_sound(self):
        if self._sweep_glide is not None:
            self.engine.glide_release(self._sweep_glide)
            self._sweep_glide = None

    def _sweep_overtones(self, force=False):
        """Keep the overtone view on the voices as the sweep moves them (or their
        fundamental), 20 times a second."""
        now = time.monotonic()
        if not force and now - self._sweep_overtones_at < 0.05:
            return
        self._sweep_overtones_at = now
        last = self._last_sound
        if not self._shown_overtones or last is None or (last[3] and last[3][0] == "chord"):
            return
        sw = self.sweeper
        if sw.sweep.fundamental:
            # Back at the last sound's own fundamental once the sweep stops.
            self._overtone_ref = self.ref_freq if sw.engaged else last[4]
        cards = self._cards()
        shown = []
        for letter, spec, ratio in self._shown_overtones:
            current = cards["ABC".index(letter)].get_spectrum()
            shown.append((letter, current if current is not None else spec, ratio))
        self._shown_overtones = shown
        self._show_overtones()

    # ── volume and theme ───────────────────────────────────────────────────

    def _stop_audio(self):
        self.scale_player.stop_all()
        # A sounding sweep would start its sound again at once, so it pauses too.
        if self._sweep_glide is not None and self.sweeper.playing:
            self.sweeper.pause()
        self.engine.stop()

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
            windows = [w for w in QApplication.topLevelWidgets() if w.updatesEnabled()]
            for window in windows:
                window.setUpdatesEnabled(False)
            try:
                with self.scale_player.keys_suspended():
                    apply_app_theme(QApplication.instance(), target)
                self._restyle()
                style_title_bar(self)
                if self.settings_window.isVisible():
                    style_title_bar(self.settings_window)
            finally:
                for window in windows:
                    window.setUpdatesEnabled(True)

        crossfade(self.centralWidget(), change, 200)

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
        self.sweep_pop.apply_palette()
        self._update_sweep_bar()
        self._show_overtones()
        self._set_dot(self._dot_role)
        self._update_reference_ui()
        self._label_voice_tabs()
        self._refresh_chrome_icons()
        self.detail.refresh()
        self._fill_intervals()
        self._refresh_triads()
        for w in QApplication.allWidgets():
            w.update()

    # ── export ─────────────────────────────────────────────────────────────

    def _export_figure(self):
        if self.data is None:
            self._status("Nothing to export yet \u2014 wait for the analysis to finish", "RED",
                         "input-error")
            return
        if self.data.get("reference_id") != self._reference_id():
            self._status("The analysis is still catching up with the pinned reference — "
                         "try again in a moment", "RED", "input-error")
            return
        index = self.stack.currentIndex()
        kind = self.VIEW_NAMES[index]
        if kind == "surface" and not HAS_GL:
            self._status("The 3D surface is unavailable on this machine", "RED", "input-error")
            return
        st = dict(SURFACE_DEFAULTS) if kind == "surface" else {
            **FIGURE_COMMON, **FIGURE_DEFAULTS[kind]}
        st.update(self._fig_state.get(kind, {}))
        st = relabel_for_reference(
            st, {"curve": ("ylabel",), "heatmap": ("cbar",), "surface": ("zlabel", "cbar")}[kind],
            self.reference is not None)
        data = self.data
        if kind == "curve":
            r = data["ratios_2d"]
            (x0, x1), _ = self.curve_view.viewRange()
            st["xmin"] = round(max(float(x0), float(r[0])), 3)
            st["xmax"] = round(min(float(x1), float(r[-1])), 3)
            st["ymax"] = 0.0
        else:
            data = dict(data, tri_vis=self._visible_triads())
            if self.reference is not None and kind == "surface":
                data = fit_surface_height(data)
        if kind == "surface":
            cam = self.surface_view.cameraParams()
            st.update(azimuth=float(cam["azimuth"]), elevation=float(cam["elevation"]),
                      distance=float(cam["distance"]), shading=self.surface_view.lit)

        if kind == "curve" and self.scale:
            st["scale_overlay"] = True      # the editor starts from the scale shown here
        self.curve_view.hideCrosshair()
        # The editor starts from the app's sweep settings and timeline position, but
        # the preview uses the current analysis until a frame is selected.
        setup, problem = self._sweep_setup()
        for key, value in ANIMATION_DEFAULTS.items():
            st.setdefault(key, value)
        sw = self.sweeper
        st["anim_caption"] = sw.sweep.caption()
        anim = dict(sweep_setup=setup, sweep_problem=problem, sweep=sw.sweep,
                    shared=self._sweep_shared,
                    at=sw.t if self._sweep_open and sw.engaged else 0.0)
        if kind == "surface":
            if self._surface_renderer is None:
                QApplication.setOverrideCursor(Qt.WaitCursor)
                try:
                    self._surface_renderer = SurfaceRenderer(data)
                finally:
                    QApplication.restoreOverrideCursor()
            self._surface_renderer.set_data(data)
            editor = SurfaceEditor(self._surface_renderer, data, st, parent=self, **anim)
            self._export_renderer = self._surface_renderer
        else:
            if kind == "curve":
                anim.update(scales=self.scales, scale_state=self.scale_pop.state())
            editor = FigureEditor(kind, data, st, parent=self, **anim)
        style_title_bar(editor)
        try:
            editor.exec()
        finally:
            leased, self._export_renderer = self._export_renderer, None
            if leased is not None and leased is not self._surface_renderer:
                leased.close()      # a newer analysis dropped it while the editor was open
        # Text and style carry over to the next figure; ranges, camera and shading follow the
        # view, and the caption and label picks follow the data.
        skip = ("xmin", "xmax", "ymax", "shading", "anim_caption", "label_off",
                "label_on", "scale_degrees") + SURFACE_CAMERA_KEYS
        self._fig_state[kind] = {k: v for k, v in editor.state.items() if k not in skip}
        self._figure_saved(editor)

    def _export_waveform(self, card):
        spectrum = card.get_spectrum()
        if spectrum is None:
            self._status(f"Fix voice {card.letter}'s spectrum before exporting its waveform",
                         "RED", "input-error")
            return
        key = f"waveform_{card.letter}"
        title = f"{card.combo.currentText()} waveform"
        st = {**FIGURE_COMMON, **FIGURE_DEFAULTS["waveform"], "title": title}
        st.update(self._fig_state.get(key, {}))
        cycles = int(st["cycles"])
        samples = WaveformPreview.samples_for(
            spectrum["freq"], spectrum["amp"], normalize=False, cycles=cycles)
        if samples is None:
            self._status(f"Voice {card.letter} has no waveform to export", "RED",
                         "input-error")
            return
        for key_name, value in ANIMATION_DEFAULTS.items():
            st.setdefault(key_name, value)
        st["anim_caption"] = "Partial 1 amplitude = {value}"
        data = {
            "samples": samples,
            "voice": card.letter,
            "freq": list(spectrum["freq"]),
            "amp": list(spectrum["amp"]),
        }
        setup = WaveformSweepSetup(spectrum, "ABC".index(card.letter))
        editor = FigureEditor("waveform", data, st, parent=self,
                              sweep_setup=setup)
        style_title_bar(editor)
        editor.exec()
        self._fig_state[key] = dict(editor.state)
        self._figure_saved(editor)

    def _figure_saved(self, editor):
        path = editor.saved_path
        editor.deleteLater()
        if path:
            what = "Animation" if Path(path).suffix.lower() in (".gif", ".mp4") else "Figure"
            self._status(f"{what} saved to {Path(path).name}", "GREEN")
            self._notify(f"{what} saved to {Path(path).name}", "ok",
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

    def _export_scala(self, scale):
        fundamental = parse_hz(self.f_ref.text())
        if fundamental is None:
            self._notify("Set a valid FUNDAMENTAL Hz to export the keyboard mapping", "error")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Scala scale and keyboard mapping",
            safe_filename(scale.name) + ".scl", "Scala scale (*.scl)")
        if not path:
            return
        if not path.lower().endswith(".scl"):
            path += ".scl"
        kbm = Path(path).with_suffix(".kbm")
        try:
            Path(path).write_text(scala_text(scale), encoding="utf-8")
            kbm.write_text(kbm_text(scale, fundamental), encoding="utf-8")
        except (OSError, ValueError) as exc:
            self._notify(f"Could not write the file: {exc}", "error")
            return
        message = f"Exported {Path(path).name} and {kbm.name}"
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
            QTimer.singleShot(0, self.sweep_pop.prewarm)
            errors = [self.presets.load_error, self.scales.load_error]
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
        self.settings_window.close()
        self.scale_player.shutdown()
        self.sweeper.release()
        self.engine.close()
        self.worker.shutdown()
        if self.worker.isRunning():  # still compiling on a first launch
            self.worker.terminate()
            self.worker.wait(1000)
        if self._surface_renderer is not None:
            self._surface_renderer.close()
        super().closeEvent(event)
