"""Computer-key and MIDI performance of the selected scale."""

from __future__ import annotations

import json
import math
import re
from contextlib import contextmanager
from fractions import Fraction

from PySide6.QtCore import QEvent, QRectF, QSettings, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPen
from PySide6.QtWidgets import (QAbstractSpinBox, QApplication, QCheckBox, QComboBox,
                               QGridLayout, QHBoxLayout, QLabel, QLineEdit,
                               QPlainTextEdit, QSizePolicy, QSpinBox, QStackedLayout, QTextEdit,
                               QVBoxLayout, QWidget)

from .midi import MidiInput
from .music import format_ratio, freq_to_midi, midi_to_freq, note_name
from .scale import Scale, equal_temperament, octave_degrees
from . import theme
from .widgets import Button, Card, LevelMeter, Segmented, Tween, crossfade


COMPUTER_KEYS = "ASDFGHJKLQWERTYUIOP"
PIANO_KEYS = dict(zip("ASDFGHJK", (0, 2, 4, 5, 7, 9, 11, 12)))
PIANO_KEYS.update(zip("WETYU", (1, 3, 6, 8, 10)))
MAJOR_KEYS = (0, 2, 4, 5, 7, 9, 11)


def performance_ratio_text(ratio):
    """Keep tuned fractions exact without rationalizing arbitrary custom pitches."""
    fraction = Fraction(ratio).limit_denominator(4096)
    if math.isclose(float(fraction), ratio, rel_tol=1e-12, abs_tol=0.0):
        return f"{fraction.numerator}/{fraction.denominator}"
    return format_ratio(ratio)


def _ascii_note_name(midi):
    return note_name(midi).replace("♯", "#")


class KeyboardMap(QWidget):
    """Selection-only keyboard: mouse actions never trigger instrument voices."""

    selected = Signal(object)

    def __init__(self, piano=False, parent=None):
        super().__init__(parent)
        self.piano = piano
        self.start = 60
        self.labels = {}
        self.pressed = set()
        self.selection = None
        self._hover_key = None
        self._hover = Tween(self, 0.0, 140, self.update)
        self.setMinimumHeight(150 if piano else 180)
        self.setMinimumWidth(360)
        self.setFocusPolicy(Qt.NoFocus)
        self.setMouseTracking(True)

    def piano_note_count(self):
        return 12 if self.width() < 1200 else 24

    def key_rects(self):
        if self.piano:
            notes = range(self.start, min(128, self.start + self.piano_note_count()))
            whites = [n for n in notes if n % 12 in (0, 2, 4, 5, 7, 9, 11)]
            width = self.width() / len(whites)
            rects = [(n, QRectF(i * width, 0, width, self.height()), False)
                     for i, n in enumerate(whites)]
            for n in notes:
                if n not in whites:
                    slot = sum(w < n for w in whites)
                    rects.append((n, QRectF((slot - .32) * width, 0, width * .64,
                                           self.height() * .58), True))
            return rects
        rows = ("QWERTYUIOP", "ASDFGHJKL", "ZX")
        width, height = self.width() / 10, self.height() / 3
        return [(key, QRectF((i + row * .25) * width, row * height,
                             width - 3, height - 3), False)
                for row, keys in enumerate(rows) for i, key in enumerate(keys)]

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        for key, rect, black in self.key_rects():
            base = (QColor(theme.PANEL if theme.is_dark() else theme.TEXT)
                    if black else self.palette().base().color())
            if key in self.pressed:
                base = self.palette().highlight().color()
            elif key == self._hover_key:
                base = theme.mix(base, self.palette().highlight().color(),
                                 self._hover.value * .15)
            painter.setBrush(base)
            painter.setPen(QPen(self.palette().highlight().color()
                                if key == self.selection else self.palette().mid().color(),
                                3 if key == self.selection else 1))
            painter.drawRoundedRect(rect.adjusted(1, 1, -1, -1), 3, 3)
            painter.setPen(QColor(theme.TEXT if theme.is_dark() else theme.SURFACE)
                           if black else self.palette().text().color())
            text_rect, font, text = self.key_text_layout(key, rect, black)
            painter.setFont(font)
            painter.drawText(text_rect, Qt.AlignCenter, text)

    def key_text_layout(self, key, rect, black):
        text_rect = rect.adjusted(2, 5, -2, -3)
        if self.piano and not black:
            black_bottom = max((r.bottom() for _, r, b in self.key_rects() if b),
                               default=rect.top())
            text_rect.setTop(max(text_rect.top(), black_bottom + 4))
        font = self._label_font()
        text = self._wrapped_key_text(key, text_rect.width(), font)
        return text_rect, font, text

    def _label_font(self):
        font = QFont(self.font())
        font.setPointSizeF(8)
        return font

    def _key_name(self, key):
        return _ascii_note_name(key) if self.piano else key

    def _wrapped_key_text(self, key, width, font):
        name = self._key_name(key)
        metrics = QFontMetricsF(font)
        lines = []
        fits = lambda s: metrics.horizontalAdvance(s) <= width
        for part in (name, self.labels.get(key, "")):
            # Break between words, then before "." or "/" (1500 | .00 | cents),
            # and only split digits when a piece still cannot fit.
            pieces = []
            for word in part.split():
                if fits(word):
                    pieces.append(word)
                    continue
                for chunk in re.split(r"(?=[./])", word):
                    while chunk and not fits(chunk):
                        cut = next((i for i in range(len(chunk), 0, -1)
                                    if fits(chunk[:i])), 1)
                        pieces.append(chunk[:cut])
                        chunk = chunk[cut:]
                    if chunk:
                        pieces.append(chunk)
            line = ""
            for piece in pieces:
                joined = (line + (" " if line and piece[0] not in "./" and line[-1] not in "./"
                                  else "") + piece) if line else piece
                if line and not fits(joined):
                    lines.append(line)
                    line = piece
                else:
                    line = joined
            lines.append(line)
        return "\n".join(lines)

    def update_text_height(self):
        """Reserve enough key height for every visible value at the current width."""
        font = self._label_font()
        metrics = QFontMetricsF(font)
        height = 150 if self.piano else 180
        for key, rect, black in self.key_rects():
            text = self._wrapped_key_text(key, rect.width() - 4, font)
            text_height = metrics.lineSpacing() * len(text.splitlines())
            if self.piano:
                needed = ((text_height + 8) / .58 if black else
                          (text_height + 7) / .42)
            else:
                needed = 3 * (text_height + 11)
            height = max(height, math.ceil(needed))
        self.setMinimumHeight(height)

    def resizeEvent(self, event):
        self.update_text_height()
        super().resizeEvent(event)

    def mousePressEvent(self, event):
        for key, rect, _ in reversed(self.key_rects()):
            if rect.contains(event.position()):
                self.selected.emit(key)
                break

    def mouseMoveEvent(self, event):
        for key, rect, _ in reversed(self.key_rects()):
            if rect.contains(event.position()):
                if key != self._hover_key:
                    self._hover_key = key
                    self._hover.set(0.0)
                    self._hover.to(1.0)
                self.setToolTip(self._key_name(key) + "\n" + self.labels.get(key, ""))
                return
        self._hover.to(0.0)
        self.setToolTip("")

    def leaveEvent(self, event):
        self._hover.to(0.0)
        super().leaveEvent(event)


def degree_ratio(degrees, index, octave=0):
    """A signed degree offset, with octave repetition and no rounding of its ratio."""
    if not degrees:
        raise ValueError("Choose a scale with at least one degree")
    shift, slot = divmod(index, len(degrees))
    return math.ldexp(degrees[slot], shift + octave)


def midi_key_step(offset, count, repeat=True, below=0):
    """Place a MIDI key *offset* semitones from the fundamental's key in a *count*-note
    layout. Up to 7 notes use the root's major-scale keys, more use every key.
    Repeating returns (note, octave): notes go upward from the root, except the last
    *below* notes, which fill the keys under the next root from the back (the last note
    just below it); keys between are silent (None). Otherwise it returns (step, 0),
    counting keys onward through the octaves."""
    octave, pc = divmod(offset, 12)
    if count <= 7:
        if pc not in MAJOR_KEYS:
            return None
        slot, per = MAJOR_KEYS.index(pc), 7
    else:
        slot, per = pc, 12
    if repeat:
        if slot < count - below:
            return (slot, octave)
        return (count - (per - slot), octave) if per - slot <= below else None
    return (octave * per + slot, 0)


def midi_classes(degrees):
    """The octave classes of *degrees* in MIDI key order, and how many of them were
    entered below 1/1. Those come last, ascending, so midi_key_step places them from
    the back; the fundamental's class stays first even if an octave below it is entered."""
    classes = octave_degrees(Scale("", tuple((d, "") for d in degrees)))
    lower = [math.frexp(d)[0] * 2 for d in degrees if math.log2(d) <= -1e-10]
    below = tuple(c for c in classes if math.log2(c) >= 1e-10
                  and any(abs(math.log2(f / c)) < 1e-10 for f in lower))
    return tuple(c for c in classes if c not in below) + below, len(below)


class ScalePlayer(QWidget):
    failed = Signal(str)
    stopRequested = Signal()
    notesChanged = Signal(object)
    fundamentalRequested = Signal(float)
    connectPrompt = Signal(str, str, object)  # toast text, action label, action
    contentSizeChanged = Signal()

    def __init__(self, engine, sound_source, parent=None, midi=None, settings=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.StrongFocus)
        self.engine = engine
        self.sound_source = sound_source
        self.midi = midi if midi is not None else MidiInput(self)
        self.settings = settings if settings is not None else QSettings(
            "DissonanceStudio", "ScalePlayer")
        self.degrees = ()
        self.degree_names = ()
        self.mode = "ratio"
        self.chromatic = False
        self.finite = False
        self.midi_root = 60
        self._root_index = 0
        self._midi_classes = ()
        self._midi_below = 0
        self._midi_repeat = True
        self.midi_octave_repeat = bool(self.settings.value("midiOctaveRepeat", True, type=bool))
        self._held = {}
        self._sounding = {}
        self._last_notes = ()
        self._selected_source = "key"
        self._selected_pc_key = "A"
        self._shutdown = False
        self.load_error = None
        self.mappings = self._load_mappings()
        self.pc_mappings = self._load_mappings("pcMappings")
        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(40)
        self._poll_timer.timeout.connect(self._poll_notes)

        col = QVBoxLayout(self)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(10)
        col.setAlignment(Qt.AlignTop)
        title = QLabel("Keyboard & MIDI")
        title_font = QFont(title.font())
        title_font.setPointSizeF(16)
        title_font.setBold(True)
        title.setFont(title_font)
        col.addWidget(title)
        self.scale_name = QLabel()
        self.scale_name.setTextFormat(Qt.PlainText)
        self.scale_name.hide()
        col.addWidget(self.scale_name)
        self.input_tabs = Segmented(["Computer keyboard", "MIDI keyboard"])
        col.addWidget(self.input_tabs)
        self.input_pages = QWidget()
        self.input_pages.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        self.input_stack = QStackedLayout(self.input_pages)
        self.input_stack.setContentsMargins(0, 0, 0, 0)
        col.addWidget(self.input_pages)
        self.computer_card = Card("Computer keyboard")
        self.midi_card = Card("MIDI keyboard")
        self.input_stack.addWidget(self.computer_card)
        self.input_stack.addWidget(self.midi_card)
        self.input_tabs.changed.connect(self._input_page_changed)
        computer = self.computer_card.body
        midi_col = self.midi_card.body
        row = QHBoxLayout()
        row.addWidget(QLabel("Keyboard pitch"))
        self.octave = QSpinBox(self)
        self.octave.setRange(-4, 4)
        self.octave.hide()
        self.octave.valueChanged.connect(lambda _: self._stop_source("key"))
        self.keyboard_pitch = QComboBox()
        for shift in range(-4, 5):
            self.keyboard_pitch.addItem(self._octave_label(shift), shift)
        self.keyboard_pitch.setCurrentIndex(4)
        self.keyboard_pitch.currentIndexChanged.connect(
            lambda _: self.octave.setValue(self.keyboard_pitch.currentData()))
        self.octave.valueChanged.connect(
            lambda value: self.keyboard_pitch.setCurrentIndex(value + 4))
        row.addWidget(self.keyboard_pitch)
        row.addStretch(1)
        computer.addLayout(row)
        self.starting_note_row = QWidget()
        row = QHBoxLayout(self.starting_note_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(QLabel("Starting note"))
        self.first_degree = QSpinBox(self)
        self.first_degree.setRange(1, 1)
        self.first_degree.hide()
        self.first_degree.valueChanged.connect(lambda _: self._stop_source("key"))
        self.starting_note = QComboBox()
        self.starting_note.currentIndexChanged.connect(
            lambda index: self.first_degree.setValue(index + 1) if index >= 0 else None)
        self.first_degree.valueChanged.connect(self._starting_note_changed)
        row.addWidget(self.starting_note, 1)
        computer.addWidget(self.starting_note_row)
        self.keyboard_range = QLabel()
        self.keyboard_range.setObjectName("hint")
        self.keyboard_range.setWordWrap(True)
        computer.addWidget(self.keyboard_range)
        self.pc_map = KeyboardMap(parent=self)
        self.pc_map.selected.connect(self._select_pc)
        computer.addWidget(self.pc_map)
        self.note = QLabel("No sounding notes")
        self.note.setObjectName("hint")
        self.note.setWordWrap(True)

        row = QHBoxLayout()
        row.addWidget(QLabel("Device"))
        self.ports = QComboBox()
        self.ports.setMinimumContentsLength(18)
        self.ports.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        row.addWidget(self.ports, 1)
        refresh = Button("Refresh", "ph.arrows-clockwise", height=30)
        refresh.clicked.connect(self.refresh_ports)
        row.addWidget(refresh)
        self.connect_button = Button("Connect", height=30)
        self.connect_button.reserveTexts("Disconnect")
        self.connect_button.clicked.connect(self._connect_midi)
        row.addWidget(self.connect_button)
        midi_col.addLayout(row)
        self.midi_status = QLabel()
        self.midi_status.setObjectName("hint")
        self.midi_status.setWordWrap(True)
        midi_col.addWidget(self.midi_status)
        row = QHBoxLayout()
        row.addWidget(QLabel("Keyboard view"))
        self.piano_octave = QSpinBox(self)
        self.piano_octave.setRange(-1, 9)
        self.piano_octave.setValue(4)
        self.piano_octave.hide()
        self.piano_octave.valueChanged.connect(self._piano_view_changed)
        self.piano_start = QComboBox()
        for octave in range(1, 9):
            self.piano_start.addItem(f"C{octave}", octave)
        self.piano_start.setCurrentIndex(self.piano_start.findData(4))
        self.piano_start.currentIndexChanged.connect(
            lambda _: self.piano_octave.setValue(self.piano_start.currentData()))
        row.addWidget(self.piano_start)
        row.addStretch()
        self.learn = Button("Choose key from MIDI", height=30)
        self.learn.setCheckable(True)
        self.learn.reserveTexts("Listening for a key…")
        self.learn.setToolTip("The next MIDI note selects a key without playing it")
        self.learn.toggled.connect(lambda on: self._stop_source("midi") if on else None)
        self.learn.toggled.connect(self._learn_changed)
        row.addWidget(self.learn)
        midi_col.addLayout(row)
        self.octave_repeat = QCheckBox("Octave repetition")
        self.octave_repeat.setChecked(self.midi_octave_repeat)
        self.octave_repeat.toggled.connect(self._octave_repeat_changed)
        midi_col.addWidget(self.octave_repeat)
        self.midi_layout = QLabel()
        self.midi_layout.setObjectName("hint")
        self.midi_layout.setWordWrap(True)
        self.midi_layout.hide()
        midi_col.addWidget(self.midi_layout)
        self.piano_map = KeyboardMap(piano=True, parent=self)
        self.piano_map.selected.connect(self._select_midi)
        midi_col.addWidget(self.piano_map)
        self.mapping_card = Card("Key assignment")
        col.addWidget(self.mapping_card)
        grid = QGridLayout()
        self.midi_note = QSpinBox(self)
        self.midi_note.setRange(0, 127)
        self.midi_note.setValue(60)
        self.midi_note.valueChanged.connect(self._show_mapping)
        self.midi_note.hide()
        self.mapping_label = QLabel()
        self.mapping_label.setObjectName("hint")
        self.mapping_card.header.addWidget(self.mapping_label)
        self.midi_name = QLabel()
        self.mapping_card.header.addWidget(self.midi_name)
        grid.addWidget(QLabel("Note"), 0, 0)
        self.degree = QSpinBox(self)
        self.degree.setRange(-512, 512)
        self.degree.hide()
        self.target = QComboBox()
        self.target.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.target.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.target.currentIndexChanged.connect(self._target_changed)
        grid.addWidget(self.target, 1, 0)
        self.target_octave = QSpinBox(self)
        self.target_octave.setRange(-64, 64)
        self.target_octave.hide()
        self.target_octave.valueChanged.connect(self._target_changed)
        self.key_pitch = QComboBox()
        self.key_pitch.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.key_pitch.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
        self.key_pitch.currentIndexChanged.connect(
            lambda _: self.target_octave.setValue(self.key_pitch.currentData())
            if self.key_pitch.currentData() is not None else None)
        grid.addWidget(QLabel("Pitch"), 0, 1)
        grid.addWidget(self.key_pitch, 1, 1)
        grid.setColumnStretch(0, 1)
        self.target_pitch_preview = QLabel()
        self.target_pitch_preview.setObjectName("hint")
        self.target_pitch_preview.setWordWrap(True)
        grid.addWidget(self.target_pitch_preview, 2, 0, 1, 2)
        self.mapping_card.body.addLayout(grid)
        row = QHBoxLayout()
        self.apply_mapping = Button("Apply mapping", kind="primary", height=30)
        self.apply_mapping.clicked.connect(self._assign_mapping)
        self.mute_key = Button("Mute", height=30)
        self.mute_key.clicked.connect(lambda: self._set_mapping(None))
        row.addWidget(self.mute_key)
        self.restore_key = Button("Reset", height=30)
        self.restore_key.setToolTip("Reset this key to its automatic note")
        self.restore_key.clicked.connect(self._reset_key)
        row.addWidget(self.restore_key)
        reset_all = Button("Reset all", kind="ghost", height=30)
        reset_all.clicked.connect(self._reset_all)
        row.addWidget(reset_all)
        row.addStretch(1)
        row.addWidget(self.apply_mapping)
        self.mapping_card.body.addLayout(row)
        col.addWidget(self.note)
        col.addStretch(1)
        self._select_pc("A")
        self._connected_changed("")
        self.midi.noteOn.connect(self._midi_on)
        self.midi.noteOff.connect(self._midi_off)
        self.midi.controlChange.connect(self._midi_control)
        self.midi.failed.connect(self.failed)
        self.midi.disconnected.connect(lambda: self._stop_source("midi"))
        self.midi.connectedChanged.connect(self._connected_changed)
        self.midi.inputsAppeared.connect(self._inputs_appeared)
        self.ports.currentIndexChanged.connect(
            lambda _: self._connected_changed(self.midi.port_name))
        for field in (self.octave, self.first_degree, self.midi_note, self.degree,
                      self.piano_octave, self.target_octave):
            field.setButtonSymbols(QAbstractSpinBox.NoButtons)
        app = QApplication.instance()
        app.installEventFilter(self)
        app.focusChanged.connect(self._focus_changed)
        self.refresh_ports()
        self.midi.watch_inputs()
        self._refresh_maps()
        self.octave.valueChanged.connect(self._refresh_maps)

    @staticmethod
    def _octave_label(shift):
        if not shift:
            return "0 Octaves"
        count = abs(shift)
        return f"{shift:+d} Octave{'s' if count != 1 else ''}"

    def _input_page_changed(self, index):
        self.input_pages.setMinimumHeight(max(
            self.input_pages.height(), self.computer_card.sizeHint().height(),
            self.midi_card.sizeHint().height()))
        def change():
            self.input_stack.setCurrentIndex(index)
            if index:
                self._select_midi(self.midi_note.value())
            else:
                self._select_pc(self._selected_pc_key)
            self.contentSizeChanged.emit()
        crossfade(self.input_pages, change)

    def _starting_note_changed(self, value):
        self.starting_note.setCurrentIndex(value - 1)
        self._refresh_maps()

    def _learn_changed(self, on):
        self.learn.setText("Listening for a key…" if on else "Choose key from MIDI")
        self.learn.kind = "primary" if on else "default"
        self.learn.update()

    def _load_mappings(self, setting="midiMappings"):
        try:
            value = self.settings.value(setting, "{}")
            if self.settings.status() != QSettings.NoError:
                raise ValueError("settings are unreadable; check permissions and format")
            data = json.loads(value)
            if not isinstance(data, dict):
                raise ValueError("expected a MIDI-note mapping")
            mappings = {}
            for key, value in data.items():
                if setting == "midiMappings":
                    note = int(key)
                    if not 0 <= note <= 127 or str(note) != key:
                        raise ValueError("MIDI note must be between 0 and 127")
                else:
                    note = key
                    if key not in COMPUTER_KEYS or len(key) != 1:
                        raise ValueError("Unknown computer key")
                if value is not None and (type(value) is not int or not -512 <= value <= 512):
                    raise ValueError("degree offset must be between -512 and 512")
                mappings[note] = value
            return mappings
        except (ValueError, TypeError) as exc:
            source = "MIDI" if setting == "midiMappings" else "computer key"
            self.load_error = f"Couldn't read {source} assignments ({exc})"
            return {}

    def _save_mappings(self):
        self.settings.setValue("midiMappings", json.dumps(self.mappings))
        self.settings.setValue("pcMappings", json.dumps(self.pc_mappings))
        self.settings.sync()
        if self.settings.status() != QSettings.NoError:
            self.failed.emit("Couldn't save key assignments; check settings permissions")

    def set_scale(self, scale, mode="ratio", chromatic=False, finite=False):
        self.stop_all()
        if mode not in ("tet", "ratio"):
            raise ValueError("Label mode must be 'tet' or 'ratio'")
        self.mode, self.chromatic = mode, bool(chromatic)
        self.finite = bool(finite)
        try:
            playback = equal_temperament(12) if scale is not None and chromatic and mode == "tet" else scale
            self.degrees = (tuple(playback.ratios) if self.finite else octave_degrees(playback)
                            ) if playback is not None else ()
            # The fundamental always has a key (computer A, the MIDI root) even when the
            # entered scale omits 1/1; the scale itself is left unchanged.
            if self.degrees and not any(abs(math.log2(d)) < 1e-10 for d in self.degrees):
                self.degrees = tuple(sorted(self.degrees + (1.0,)))
            self.degree_names = tuple(next((name for ratio, name in playback.degrees
                                           if abs(math.log2(ratio / d)) < 1e-10),
                                           "" if abs(math.log2(d)) >= 1e-10 else "Fundamental")
                                      for d in self.degrees)
            self._root_index = next((i for i, d in enumerate(self.degrees)
                                     if abs(math.log2(d)) < 1e-10), 0)
            self._midi_classes, self._midi_below = (midi_classes(self.degrees)
                                                    if self.degrees else ((), 0))
        except ValueError as exc:
            self.degrees = ()
            self._midi_classes, self._midi_below = (), 0
            self._root_index = 0
            self.failed.emit(str(exc))
        self.scale_name.setText(f"Scale: {scale.name}" if self.degrees else "")
        self.scale_name.setVisible(bool(self.degrees))
        if self.finite:
            self.octave.setValue(0)
        self.keyboard_pitch.setEnabled(bool(self.degrees))
        # The numeric fields remain the input model for shortcuts and saved mappings.
        self.first_degree.setRange(1, 121 if self.chromatic and self.degrees
                                   else max(1, len(self.degrees)))
        self.first_degree.setValue(self._root_index + 1 if self.degrees else 1)
        labels = [self._degree_label(i) for i in range(len(self.degrees))]
        self.starting_note.blockSignals(True)
        self.starting_note.clear()
        self.starting_note.addItems(labels)
        self.starting_note.blockSignals(False)
        self.starting_note_row.setVisible(not self.chromatic and (
            len(self.degrees) > len(COMPUTER_KEYS) or self._root_index > 0))
        self.starting_note.setCurrentIndex(self._root_index if self.degrees else -1)
        self.target.blockSignals(True)
        self.target.clear()
        self.target.addItems(labels)
        self.target.blockSignals(False)
        self._update_midi_layout()
        self._show_mapping()
        self._refresh_maps()

    def _update_midi_layout(self):
        """Turn repetition off only when a scale has more than 12 distinct octave classes.

        Octave endpoints such as 2/1 fold onto 1/1 and don't count as extra notes.
        """
        many = len(self._midi_classes) > 12
        if many and self.midi_octave_repeat:
            self._save_octave_repeat(False)
        self._midi_repeat = not many and self.midi_octave_repeat
        blocked = self.octave_repeat.blockSignals(True)
        self.octave_repeat.setChecked(self._midi_repeat if self.degrees
                                      else self.midi_octave_repeat)
        self.octave_repeat.blockSignals(blocked)
        self.octave_repeat.setEnabled(not many)
        self.octave_repeat.setToolTip(
            "Off: more than 12 notes continue into the next octave" if many else
            "Repeat the scale in every octave of the MIDI keyboard")
        if self.degrees:
            count = len(self._midi_entries())
            keys = "its major-scale keys" if count <= 7 else "consecutive keys"
            root = _ascii_note_name(self.midi_root)
            self.midi_layout.setText(
                f"{root} plays the fundamental; {count} notes use {keys}"
                + (", repeating every octave." if self._midi_repeat else
                   " onward without repeating.")
                + (f" Notes below 1/1 take the keys just under {root}."
                   if self._midi_repeat and self._midi_below else ""))
        self.midi_layout.setVisible(bool(self.degrees))
        self.contentSizeChanged.emit()

    def _midi_entries(self):
        """MIDI notes in key order: octave classes when repeating (those entered below
        1/1 last), else each pitch once (custom and saved scales exactly as entered,
        built-in scales one octave)."""
        return self._midi_classes if self._midi_repeat or not self.finite else self.degrees

    def _octave_repeat_changed(self, on):
        self._stop_source("midi")
        self._save_octave_repeat(on)
        self._update_midi_layout()
        self._show_mapping()

    def _save_octave_repeat(self, on):
        self.midi_octave_repeat = bool(on)
        self.settings.setValue("midiOctaveRepeat", self.midi_octave_repeat)
        self.settings.sync()
        if self.settings.status() != QSettings.NoError:
            self.failed.emit("Couldn't save octave repetition; check settings permissions")

    def refresh_ports(self):
        selected = self.midi.port_name or self.ports.currentText()
        names = self.midi.ports()
        self.ports.clear()
        self.ports.addItems(names)
        index = self.ports.findText(selected)
        if index >= 0:
            self.ports.setCurrentIndex(index)
        self._connected_changed(self.midi.port_name)

    def _connect_midi(self):
        if self.midi.port_name:
            self.midi.disconnect_port()
        elif self.ports.currentText():
            self.midi.connect_port(self.ports.currentText())
        else:
            self.failed.emit("No MIDI input found. Connect a keyboard, then click Refresh.")

    def _inputs_appeared(self, names):
        current = self.midi.port_name
        names = [name for name in names if name != current]
        if self._shutdown or not names:
            return
        name = names[0]
        text = f"MIDI keyboard \u201c{name}\u201d detected"
        if current:
            text += f". Switch from \u201c{current}\u201d?"
        self.connectPrompt.emit(text, "Switch" if current else "Connect",
                                lambda: self._connect_detected(name, current))

    def _connect_detected(self, name, current):
        """Connect a prompted input in place of *current*. A stale prompt does nothing:
        the input has gone or the connection has changed since it appeared."""
        if self._shutdown or self.midi.port_name != current:
            return False
        if name not in self.midi.ports() or self.midi.port_name != current:
            return False
        self.midi.connect_port(name)
        self.refresh_ports()
        return self.midi.port_name == name

    def _connected_changed(self, name):
        self.connect_button.setText("Disconnect" if name else "Connect")
        self.connect_button.setEnabled(bool(name or self.ports.currentText()))
        self.ports.setEnabled(not name)
        self.learn.setEnabled(bool(name))
        status = (f"Connected: {name}" if name else
                  "Choose a MIDI keyboard and connect." if self.ports.count() else "")
        self.midi_status.setText(status)
        self.midi_status.setVisible(bool(status))
        if not name:
            self.learn.setChecked(False)
        self.contentSizeChanged.emit()

    def set_fundamental(self, frequency):
        if not math.isfinite(frequency) or frequency <= 0:
            raise ValueError("Fundamental must be a positive finite frequency")
        root = round(freq_to_midi(frequency))
        if root != self.midi_root:
            self._stop_source("midi")
            self.midi_root = root
            self._update_midi_layout()
            self._show_mapping()

    def _mapping(self, note):
        """The assigned degree, else the degree index that sounds the automatic pitch."""
        if note in self.mappings:
            return self.mappings[note]
        ratio = self._auto_midi_ratio(note)
        return None if ratio is None else self._ratio_degree(ratio)

    def _midi_ratio(self, note):
        if not self.degrees:
            return None
        if note in self.mappings:
            degree = self.mappings[note]
            try:
                return None if degree is None else degree_ratio(self.degrees, degree)
            except OverflowError:
                return None
        return self._auto_midi_ratio(note)

    def _auto_midi_ratio(self, note):
        """The fundamental sits on its nearest key; see midi_key_step for the rest."""
        classes = self._midi_classes
        if not classes or not self.degrees:
            return None
        offset = note - self.midi_root
        if self._midi_repeat:
            step = midi_key_step(offset, len(classes), below=self._midi_below)
            return None if step is None else math.ldexp(classes[step[0]], step[1])
        entries = self._midi_entries()
        step = midi_key_step(offset, len(entries), repeat=False)
        index = None if step is None else (self._root_index if self.finite else 0) + step[0]
        return entries[index] if index is not None and 0 <= index < len(entries) else None

    def _ratio_degree(self, ratio):
        """The signed degree with this exact pitch, preferring the unshifted entry."""
        found = []
        for slot, d in enumerate(self.degrees):
            shift = math.log2(ratio / d)
            if abs(shift - round(shift)) < 1e-9:
                found.append((abs(round(shift)), slot + round(shift) * len(self.degrees)))
        return min(found)[1] if found else None

    def _pc_mapping(self, key):
        if key in self.pc_mappings:
            return self.pc_mappings[key]
        if self.chromatic:
            degree = PIANO_KEYS.get(key)
        else:
            degree = COMPUTER_KEYS.index(key) if key in COMPUTER_KEYS else None
        if degree is not None:
            degree += self.first_degree.value() - 1
        return (None if self.finite and degree is not None
                and not 0 <= degree < len(self.degrees) else degree)

    def _pitch_label(self, ratio):
        if self.mode != "tet":
            return performance_ratio_text(ratio)
        cents = f"{1200 * math.log2(ratio):.8f}"
        whole, decimal = cents.split(".")
        decimal = decimal.rstrip("0").ljust(2, "0")
        if whole == "-0" and not decimal.strip("0"):
            whole = "0"
        return f"{whole}.{decimal} cents"

    def _degree_label(self, degree):
        if not self.degrees:
            return "No scale"
        name = self.degree_names[degree % len(self.degrees)]
        return f"{name or 'Pitch'} · {self._pitch_label(degree_ratio(self.degrees, degree))}"

    def _ratio_label(self, ratio):
        degree = self._ratio_degree(ratio)
        name = self.degree_names[degree % len(self.degrees)] if degree is not None else ""
        return f"{name or 'Pitch'} · {self._pitch_label(ratio)}"

    def _select_pc(self, key):
        if key not in COMPUTER_KEYS:
            return
        self._selected_source = "key"
        self._selected_pc_key = key
        self.pc_map.selection = key
        self.piano_map.selection = None
        self._show_mapping()

    def _select_midi(self, note):
        self._selected_source = "midi"
        self.pc_map.selection = None
        self.piano_map.selection = note
        self.midi_note.setValue(note)
        self._show_mapping()

    def _piano_view_changed(self, octave):
        self.piano_map.start = (octave + 1) * 12
        blocked = self.piano_start.blockSignals(True)
        for index in reversed(range(self.piano_start.count())):
            if not 1 <= self.piano_start.itemData(index) <= 8:
                self.piano_start.removeItem(index)
        index = self.piano_start.findData(octave)
        if index < 0:
            self.piano_start.addItem(f"C{octave} (MIDI)", octave)
            index = self.piano_start.count() - 1
            self.piano_start.model().item(index).setEnabled(False)
        self.piano_start.setCurrentIndex(index)
        self.piano_start.blockSignals(blocked)
        self._refresh_maps()

    def _target_changed(self, *_):
        if self.degrees and self.target.currentIndex() >= 0:
            blocked = self.target_octave.blockSignals(True)
            self.target_octave.setValue(max(-4, min(4, self.target_octave.value())))
            self.target_octave.blockSignals(blocked)
            self._target_octave_range(self.target.currentIndex())
            self.degree.setValue(self.target.currentIndex()
                                 + self.target_octave.value() * len(self.degrees))
            self._update_preview()

    def _update_preview(self):
        # The Note box already shows the unshifted value; only a shifted result is news.
        shifted = bool(self.degrees) and self.target_octave.value() != 0
        self.target_pitch_preview.setText(
            f"Result: {self._degree_label(self.degree.value())}" if shifted else "")
        self.target_pitch_preview.setVisible(shifted)

    def _target_octave_range(self, slot):
        count = len(self.degrees) or 1
        lower, upper = math.ceil((-512 - slot) / count), (512 - slot) // count
        blocked = self.target_octave.blockSignals(True)
        self.target_octave.setRange(lower, upper)
        self.target_octave.blockSignals(blocked)
        self.key_pitch.blockSignals(True)
        self.key_pitch.clear()
        for shift in range(max(-4, lower), min(4, upper) + 1):
            self.key_pitch.addItem(self._octave_label(shift), shift)
        self.key_pitch.blockSignals(False)
        self._sync_key_pitch()

    def _sync_key_pitch(self):
        self.key_pitch.blockSignals(True)
        for index in reversed(range(self.key_pitch.count())):
            if not -4 <= self.key_pitch.itemData(index) <= 4:
                self.key_pitch.removeItem(index)
        shift = self.target_octave.value()
        index = self.key_pitch.findData(shift)
        if index < 0:
            self.key_pitch.addItem(f"{self._octave_label(shift)} (current; outside range)", shift)
            index = self.key_pitch.count() - 1
            self.key_pitch.model().item(index).setEnabled(False)
        self.key_pitch.setCurrentIndex(index)
        self.key_pitch.setToolTip(self.key_pitch.currentText())
        self.key_pitch.blockSignals(False)

    def _show_mapping(self):
        pc = self._selected_source == "key"
        key = self.pc_map.selection if pc else self.midi_note.value()
        degree = self._pc_mapping(key) if pc else self._mapping(key)
        ratio = None if pc else self._midi_ratio(key)
        self.midi_name.setText(f"Computer {key}" if pc else
                               f"MIDI {_ascii_note_name(key)}")
        self.target.blockSignals(True)
        self.target_octave.blockSignals(True)
        shift, slot = divmod(degree or 0, len(self.degrees) or 1)
        self.target.setCurrentIndex(slot)
        self._target_octave_range(slot)
        self.target_octave.setValue(shift)
        self._sync_key_pitch()
        self.target.blockSignals(False)
        self.target_octave.blockSignals(False)
        self.degree.setValue(degree if degree is not None else 0)
        kind = "Assigned" if key in (self.pc_mappings if pc else self.mappings) else "Default"
        self.mapping_label.setText(f"{kind}: " + (
            ("Muted" if degree is None else self._degree_label(degree)) if pc else
            "Muted" if ratio is None else self._ratio_label(ratio)))
        self._update_preview()
        for control in (self.target, self.target_octave, self.key_pitch, self.apply_mapping):
            control.setEnabled(bool(self.degrees))
        self.restore_key.setEnabled(key in (self.pc_mappings if pc else self.mappings))
        self._refresh_maps()

    def _assign_mapping(self):
        self._set_mapping(self.degree.value())

    def _set_mapping(self, value):
        self._stop_source(self._selected_source)
        if self._selected_source == "key":
            self.pc_mappings[self.pc_map.selection] = value
        else:
            self.mappings[self.midi_note.value()] = value
        self._save_mappings()
        self._show_mapping()

    def _reset_key(self):
        self._stop_source(self._selected_source)
        if self._selected_source == "key":
            self.pc_mappings.pop(self.pc_map.selection, None)
        else:
            self.mappings.pop(self.midi_note.value(), None)
        self._save_mappings()
        self._show_mapping()

    def _reset_all(self):
        self.stop_all()
        self.mappings.clear()
        self.pc_mappings.clear()
        self._save_mappings()
        self._show_mapping()

    def _note_on(self, token, degree=None, velocity=1.0, octave=0, ratio=None):
        if token in self._held or not self.degrees or self._shutdown:
            return
        self._poll_notes()
        if len(self._sounding) >= 64:
            self.failed.emit("Instrument voice limit reached (64 notes)")
            return
        source = self.sound_source()
        if source is None:
            return
        spec, ref, style = source
        try:
            if ratio is None:
                ratio = degree_ratio(self.degrees, degree, octave)
        except OverflowError:
            self.failed.emit("This scale degree is outside the playable frequency range")
            return
        handle = self.engine.note_on(spec, ratio, ref, style=style, velocity=velocity)
        if handle is not None:
            self._held[token] = handle
            self._sounding[id(handle)] = (handle, token, ratio, self._pitch_label(ratio))
            self._poll_timer.start()
            self._publish_notes()

    def _note_off(self, token, force=False):
        handle = self._held.pop(token, None)
        if handle is None:
            self._refresh_maps()
            return
        self._release(handle, force)
        self._poll_notes()

    def _release(self, handle, force):
        self.engine.note_off(handle, force=force)
        if not isinstance(getattr(handle, "done", None), bool):
            self._sounding.pop(id(handle), None)

    def _stop_source(self, source):
        self._stop_matching(lambda token: token[0] == source)

    def _stop_matching(self, match):
        for handle, token, _, _ in tuple(self._sounding.values()):
            if match(token):
                self._release(handle, True)
        for token in tuple(self._held):
            if match(token):
                self._held.pop(token)
        self._poll_notes()

    def stop_all(self):
        self._held.clear()
        self.engine.stop_notes()
        self._sounding.clear()
        self._poll_timer.stop()
        self._publish_notes()

    def _poll_notes(self):
        for key, (handle, _, _, _) in tuple(self._sounding.items()):
            if getattr(handle, "done", False) is True:
                self._sounding.pop(key)
        if not self._sounding:
            self._poll_timer.stop()
        self._publish_notes()

    @staticmethod
    def _audible(handle):
        """Whether a sounding note is still loud enough to show on the level meter;
        handles without a real audibility check count as sounding until done."""
        audible = getattr(handle, "audible", None)
        result = audible(LevelMeter.SILENT) if callable(audible) else True
        return result if isinstance(result, bool) else True

    def _publish_notes(self):
        notes = tuple((ratio, label) for handle, _, ratio, label in self._sounding.values()
                      if self._audible(handle))
        if notes != self._last_notes:
            self._last_notes = notes
            self.notesChanged.emit(notes)
        self.note.setText(" · ".join(label for _, label in notes) or "No sounding notes")
        self._refresh_maps()

    def _refresh_maps(self, *_):
        for visual in (self.pc_map, self.piano_map):
            visual.labels = {}
            for key in (range(128) if visual.piano else COMPUTER_KEYS):
                if visual.piano:
                    ratio = self._midi_ratio(key)
                    mapped = self.mappings.get(key, ratio) is not None
                    assigned = self.mappings
                else:
                    degree = self._pc_mapping(key)
                    ratio = (degree_ratio(self.degrees, degree, self.octave.value())
                             if degree is not None and self.degrees else None)
                    mapped = degree is not None
                    assigned = self.pc_mappings
                # Unused keys stay selectable, without giant "Silent" labels.
                visual.labels[key] = (self._pitch_label(ratio) if ratio is not None else
                                      "—" if mapped and not self.degrees else
                                      "Muted" if key in assigned else "")
            visual.pressed = {chr(token[1]) if token[0] == "key" else token[2]
                              for token in self._held
                              if token[0] == ("midi" if visual.piano else "key")}
            visual.update()
        self.pc_map.labels.update(Z="Lower", X="Higher")
        for visual in (self.pc_map, self.piano_map):
            visual.update_text_height()
        if self.degrees and not self.chromatic and len(self.degrees) > len(COMPUTER_KEYS):
            first = self.first_degree.value() - 1
            last = first + len(COMPUTER_KEYS) - 1
            if self.finite:
                last = min(last, len(self.degrees) - 1)
            self.keyboard_range.setText(
                f"Automatic range: "
                f"{self._degree_label(first + self.octave.value() * len(self.degrees))} → "
                f"{self._degree_label(last + self.octave.value() * len(self.degrees))}. "
                f"\n[ / ]: previous / next {len(COMPUTER_KEYS)} notes.")
            self.keyboard_range.show()
        else:
            self.keyboard_range.hide()

    def _midi_on(self, channel, note, velocity):
        if not self._input_active():
            return
        if velocity == 0:
            self._midi_off(channel, note)
            return
        if self.learn.isChecked():
            if not (self.piano_map.start <= note
                    < self.piano_map.start + self.piano_map.piano_note_count()):
                self.piano_octave.setValue(max(-1, note // 12 - 1))
            self._select_midi(note)
            self.learn.setChecked(False)
            self.note.setText("Key selected. Choose a note, then click Apply mapping.")
            return
        if not self.degrees:
            self.fundamentalRequested.emit(midi_to_freq(note))
            return
        ratio = self._midi_ratio(note)
        if ratio is not None:
            self._note_on(("midi", channel, note), velocity=velocity / 127.0, ratio=ratio)

    def _midi_off(self, channel, note):
        self._note_off(("midi", channel, note))

    def _midi_control(self, channel, control, _value):
        if control in (120, 123):
            self._stop_matching(lambda token: token[:2] == ("midi", channel))

    @staticmethod
    def _editing(widget):
        return isinstance(widget, (QLineEdit, QTextEdit, QPlainTextEdit,
                                   QAbstractSpinBox, QComboBox))

    def _focus_changed(self, _old, now):
        if self._editing(now):
            self._stop_source("key")

    def _input_active(self):
        app = QApplication.instance()
        return (not self._shutdown and app.applicationState() == Qt.ApplicationActive
                and app.activeWindow() in self._input_windows()
                and app.activePopupWidget() is None
                and app.activeModalWidget() is None)

    def _input_windows(self):
        window = self.window()
        owner = window
        while owner.parentWidget() is not None:
            owner = owner.parentWidget().window()
        return (window, owner)

    def _stop_if_inactive(self):
        if not self._input_active():
            self.stop_all()

    def _keyboard_allowed(self, event):
        app = QApplication.instance()
        return (self._input_active() and self.degrees
                and not self._editing(app.focusWidget())
                and not event.modifiers() & (Qt.ControlModifier | Qt.AltModifier
                                              | Qt.MetaModifier))

    def eventFilter(self, obj, event):
        kind = event.type()
        if kind == QEvent.ApplicationDeactivate:
            self.stop_all()
        elif kind == QEvent.WindowDeactivate and obj in self._input_windows():
            # Focus settles after deactivation; moving between Settings and its
            # owner is not leaving the instrument application.
            QTimer.singleShot(0, self._stop_if_inactive)
        elif kind in (QEvent.ShortcutOverride, QEvent.KeyPress, QEvent.KeyRelease):
            key = event.key()
            token = ("key", key)
            if kind == QEvent.KeyRelease and token in self._held:
                if not event.isAutoRepeat():
                    self._note_off(token)
                return True
            if key == Qt.Key_Escape and self._keyboard_allowed(event):
                if kind == QEvent.ShortcutOverride:
                    event.accept()
                elif kind == QEvent.KeyPress and not event.isAutoRepeat():
                    self.stop_all()
                    self.stopRequested.emit()
                return kind != QEvent.KeyRelease
            if self._keyboard_allowed(event):
                letter = chr(key) if 0 <= key < 128 else ""
                if letter in COMPUTER_KEYS and letter:
                    if kind == QEvent.ShortcutOverride:
                        event.accept()
                    elif kind == QEvent.KeyPress and not event.isAutoRepeat():
                        degree = self._pc_mapping(letter)
                        if degree is not None:
                            self._note_on(token, degree, octave=self.octave.value())
                    return True
                if key in (Qt.Key_Z, Qt.Key_X, Qt.Key_BracketLeft, Qt.Key_BracketRight):
                    if kind == QEvent.ShortcutOverride:
                        event.accept()
                    elif kind == QEvent.KeyPress and not event.isAutoRepeat():
                        if key in (Qt.Key_Z, Qt.Key_X):
                            self.octave.setValue(self.octave.value()
                                                 + (-1 if key == Qt.Key_Z else 1))
                        else:
                            self.first_degree.setValue(self.first_degree.value()
                                                        + (-1 if key == Qt.Key_BracketLeft
                                                           else 1) * (12 if self.chromatic
                                                                      else len(COMPUTER_KEYS)))
                    return True
        return super().eventFilter(obj, event)

    def showEvent(self, event):
        self.refresh_ports()
        super().showEvent(event)

    @contextmanager
    def keys_suspended(self):
        """Detach the app-wide key filter while no input can arrive, e.g. during a
        restyle that sends thousands of polish events through it."""
        app = QApplication.instance()
        if self._shutdown:
            yield
            return
        app.removeEventFilter(self)
        try:
            yield
        finally:
            if not self._shutdown:
                app.installEventFilter(self)

    def shutdown(self):
        if self._shutdown:
            return
        self._shutdown = True
        self.stop_all()
        self.midi.close()
        app = QApplication.instance()
        app.removeEventFilter(self)
        app.focusChanged.disconnect(self._focus_changed)
