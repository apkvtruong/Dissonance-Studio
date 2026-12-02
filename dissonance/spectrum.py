"""Spectrum editor, the per-voice card around it and the save-preset popover."""

from __future__ import annotations

import math

import numpy as np

from PySide6.QtCore import QPointF, QRectF, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPen
from PySide6.QtWidgets import (QComboBox, QHBoxLayout, QLabel, QLineEdit, QSizePolicy,
                               QVBoxLayout, QWidget)

from . import theme
from .presets import format_partials, parse_spectrum, PRESET_NOTES, PRESETS, PresetStore
from .theme import mono_font, VOICE_COLORS, with_alpha
from .widgets import Button, Field, Popover, PresetCombo, rounded, Tween


class PresetPopover(Popover):
    """Names the current spectrum and saves it as a preset."""

    saveRequested = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.store = None
        s = self.SHADOW
        col = QVBoxLayout(self)
        col.setContentsMargins(s + 16, s + 13, s + 16, s + 14)
        col.setSpacing(9)
        self.title = QLabel()
        self.title.setObjectName("cardTitle")
        col.addWidget(self.title)
        self.name = QLineEdit()
        self.name.setPlaceholderText("Preset name")
        self.name.setMaxLength(PresetStore.MAX_NAME + 10)
        self.name.setFixedWidth(300)
        self.name.textChanged.connect(self._validate)
        col.addWidget(self.name)
        self.note = QLabel()
        self.note.setObjectName("hint")
        self.note.setTextFormat(Qt.RichText)
        col.addWidget(self.note)
        row = QHBoxLayout()
        row.setSpacing(6)
        row.addStretch(1)
        cancel = Button("Cancel", kind="ghost", height=30)
        cancel.clicked.connect(self.dismiss)
        row.addWidget(cancel)
        self.btn_save = Button("Save", "ph.floppy-disk", kind="primary", height=30)
        self.btn_save.clicked.connect(self._save)
        row.addWidget(self.btn_save)
        col.addLayout(row)

    def popup(self, anchor, store, letter, current=None, suggestion=""):
        """*current* is the user preset now selected in the voice, if any."""
        self.store = store
        self.title.setText(f"SAVE PRESET  \u00b7  VOICE {letter}")
        self.name.setText(current or suggestion)
        self._validate()
        super().popup(anchor)
        self.name.setFocus()
        self.name.selectAll()

    def _validate(self):
        if self.store is None:
            return False
        name = self.name.text().strip()
        err = self.store.validate_name(name)
        if err and name:
            self.note.setText(f"<span style='color:{theme.RED}'>{err}</span>")
        elif name in self.store.names():
            self.note.setText(f"<span style='color:{theme.YELLOW}'>Replaces your saved "
                              f"\u201c{name}\u201d</span>")
        else:
            self.note.setText("Saved presets appear in every voice's menu")
        self.btn_save.setText("Replace" if name in self.store.names() else "Save")
        self.btn_save.setEnabled(err is None)
        return err is None

    def _save(self):
        if self._validate():
            self.saveRequested.emit(self.name.text().strip())
            self.dismiss()

    def keyPressEvent(self, ev):
        if ev.key() in (Qt.Key_Return, Qt.Key_Enter):
            self._save()
            return
        super().keyPressEvent(ev)


# ═══════════════════════════════════════════════════════════════════════════
#  Spectrum editor
# ═══════════════════════════════════════════════════════════════════════════

class SpectrumEditor(QWidget):
    """Partials as stems you can drag: sideways retunes, up and down re-weights."""

    edited = Signal(list, list)
    editStarted = Signal()
    editFinished = Signal()

    PAD = (12, 16, 14, 20)  # left, top, right, bottom
    HIT = 12

    def __init__(self, color, parent=None):
        super().__init__(parent)
        self.color = QColor(color)
        self.freqs, self.amps = [], []
        self.valid = True
        self.linked_to = None
        self._hover = -1
        self._drag = None
        self._grow = Tween(self, 1.0, 340, self.update)
        self._morph = Tween(self, 1.0, 300, self.update)
        self._from = None
        self._hot = Tween(self, 0.0, 130, self.update)
        self.setMouseTracking(True)
        self.setMinimumHeight(118)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)
        self.setToolTip("Drag a partial to retune or re-weight it\n"
                        "Shift: amplitude only  \u00b7  Ctrl: snap to a whole harmonic\n"
                        "Double-click to add a partial  \u00b7  right-click one to remove it")

    def setSpectrum(self, freqs, amps, valid=True, animate=False, morph=False):
        """*animate* grows the stems from zero; *morph* glides them from where they are."""
        if self._drag is not None:
            return
        shown = self._shown()
        self.freqs = [float(f) for f in freqs]
        self.amps = [float(a) for a in amps]
        self.valid = valid
        if self._hover >= len(self.freqs):
            self._hover = -1
        if morph and self.isVisible() and valid:
            if len(shown[0]) == len(self.freqs):
                self._from = shown
                self._morph.set(0.0)
                self._morph.to(1.0)
            else:
                animate = True
        if animate and self.isVisible():
            self._grow.set(0.0)
            self._grow.to(1.0)
        self.update()

    def _shown(self):
        """Partials as currently drawn, part-way through a morph."""
        m = self._morph.value
        if self._from is None or m >= 1.0 or len(self._from[0]) != len(self.freqs):
            return list(self.freqs), list(self.amps)
        (f0, a0), t = self._from, m
        return ([a + (b - a) * t for a, b in zip(f0, self.freqs)],
                [a + (b - a) * t for a, b in zip(a0, self.amps)])

    def _ranges(self):
        if self._drag is not None:
            return self._drag["xmax"], self._drag["ymax"]
        fmax = max(self.freqs, default=1.0)
        amax = max((abs(a) for a in self.amps), default=1.0)
        return max(fmax * 1.12, 2.4), max(amax, 1.0) * 1.15

    def _plot(self):
        left, top, right, bottom = self.PAD
        return QRectF(self.rect()).adjusted(left, top, -right, -bottom)

    def _px(self, f, a):
        pr = self._plot()
        xmax, ymax = self._ranges()
        return QPointF(pr.left() + f / xmax * pr.width(),
                       pr.bottom() - max(a, 0.0) / ymax * pr.height())

    def _val(self, pos):
        pr = self._plot()
        xmax, ymax = self._ranges()
        return ((pos.x() - pr.left()) / max(pr.width(), 1.0) * xmax,
                (pr.bottom() - pos.y()) / max(pr.height(), 1.0) * ymax)

    def _hit(self, pos):
        best, best_d = -1, float(self.HIT)
        for i, (f, a) in enumerate(zip(self.freqs, self.amps)):
            q = self._px(f, abs(a))
            d = math.hypot(q.x() - pos.x(), q.y() - pos.y())
            if d < best_d:
                best, best_d = i, d
        return best

    @staticmethod
    def _round(v):
        return float(f"{v:.4g}")

    # ── interaction ────────────────────────────────────────────────────────

    def mousePressEvent(self, ev):
        pos = ev.position()
        i = self._hit(pos)
        if ev.button() == Qt.LeftButton and i >= 0 and self.valid:
            xmax, ymax = self._ranges()
            self._drag = dict(i=i, xmax=xmax, ymax=ymax, f0=self.freqs[i], moved=False)
            self._hot.to(1.0)
            self.setCursor(Qt.ClosedHandCursor)
            return
        if ev.button() == Qt.RightButton and i >= 0 and self.valid and len(self.freqs) > 1:
            self.editStarted.emit()
            del self.freqs[i]
            del self.amps[i]
            self._hover = -1
            self.edited.emit(list(self.freqs), list(self.amps))
            self.editFinished.emit()
            self.update()
            return
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        pos = ev.position()
        d = self._drag
        if d is not None:
            if not d["moved"]:
                d["moved"] = True
                self.editStarted.emit()
            f, a = self._val(pos)
            f = float(np.clip(f, 0.01, d["xmax"]))
            a = float(np.clip(a, 0.0, d["ymax"]))
            if ev.modifiers() & Qt.ShiftModifier:
                f = d["f0"]
            elif ev.modifiers() & Qt.ControlModifier:
                f = float(max(1, round(f)))
            self.freqs[d["i"]] = self._round(f)
            self.amps[d["i"]] = self._round(a)
            self.edited.emit(list(self.freqs), list(self.amps))
            self.update()
            return
        h = self._hit(pos)
        if h != self._hover:
            self._hover = h
            self._hot.set(0.0)
            if h >= 0:
                self._hot.to(1.0)
            self.setCursor(Qt.OpenHandCursor if h >= 0 else Qt.ArrowCursor)
            self.update()

    def mouseReleaseEvent(self, ev):
        if self._drag is not None and ev.button() == Qt.LeftButton:
            moved = self._drag["moved"]
            self._drag = None
            self.setCursor(Qt.OpenHandCursor if self._hit(ev.position()) >= 0
                           else Qt.ArrowCursor)
            if moved:
                self.editFinished.emit()
            self.update()
            return
        super().mouseReleaseEvent(ev)

    def mouseDoubleClickEvent(self, ev):
        pos = ev.position()
        if (ev.button() == Qt.LeftButton and self.valid and self._hit(pos) < 0
                and self._plot().contains(pos)):
            f, a = self._val(pos)
            self.editStarted.emit()
            self.freqs.append(self._round(max(f, 0.01)))
            self.amps.append(self._round(max(a, 0.0)))
            self.edited.emit(list(self.freqs), list(self.amps))
            self.editFinished.emit()
            self.update()
            return
        super().mouseDoubleClickEvent(ev)

    def leaveEvent(self, ev):
        if self._drag is None and self._hover != -1:
            self._hover = -1
            self._hot.set(0.0)
            self.update()
        super().leaveEvent(ev)

    # ── painting ───────────────────────────────────────────────────────────

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.fillPath(rounded(r, 10), QColor(theme.SURFACE))
        p.setPen(QPen(QColor(theme.LINE), 1.0))
        p.drawPath(rounded(r, 10))

        pr = self._plot()
        xmax, _ = self._ranges()
        small = QFont(self.font())
        small.setPixelSize(9)
        p.setFont(small)
        step = 1
        while pr.width() / xmax * step < 18:
            step *= 2
        for k in range(step, int(xmax) + 1, step):
            x = pr.left() + k / xmax * pr.width()
            p.setPen(QPen(with_alpha(theme.BORDER, 0.4), 1.0, Qt.DotLine))
            p.drawLine(QPointF(x, pr.top()), QPointF(x, pr.bottom()))
            p.setPen(QColor(theme.MUTED))
            p.drawText(QRectF(x - 14, pr.bottom() + 4, 28, 12), Qt.AlignHCenter | Qt.AlignTop,
                       str(k))
        p.setPen(QPen(QColor(theme.BORDER), 1.0))
        p.drawLine(QPointF(pr.left(), pr.bottom()), QPointF(pr.right(), pr.bottom()))

        if not self.valid:
            p.setPen(QColor(theme.RED))
            p.drawText(pr, Qt.AlignCenter, "Invalid spectrum")
            return

        g = self._grow.value
        active = self._drag["i"] if self._drag is not None else self._hover
        for i, (f, a) in enumerate(zip(*self._shown())):
            top = self._px(f, abs(a) * g)
            hot = i == active
            pen = QPen(with_alpha(self.color, 0.95 if hot else 0.78), 2.6 if hot else 2.0)
            pen.setCapStyle(Qt.RoundCap)
            p.setPen(pen)
            p.drawLine(QPointF(top.x(), pr.bottom()), top)
            rad = 4.0 + (2.2 * self._hot.value if hot else 0.0)
            if hot:
                p.setPen(Qt.NoPen)
                p.setBrush(with_alpha(self.color, 0.22 * self._hot.value))
                p.drawEllipse(top, rad + 5, rad + 5)
            p.setBrush(self.color)
            p.setPen(QPen(QColor(theme.MANTLE), 1.4))
            p.drawEllipse(top, rad, rad)

        label = None
        if 0 <= active < len(self.freqs):
            label = (f"#{active + 1}   {self.freqs[active]:.4g}\u00d7   "
                     f"amp {self.amps[active]:.3g}")
        elif self.linked_to:
            label = f"same as {self.linked_to}  \u00b7  drag to detach"
        if label:
            font = mono_font(8)
            p.setFont(font)
            fm = QFontMetricsF(font)
            w = fm.horizontalAdvance(label) + 14
            box = QRectF(r.right() - w - 6, r.top() + 5, w, fm.height() + 6)
            p.fillPath(rounded(box, 6), with_alpha(theme.MANTLE, 0.92))
            p.setPen(QColor(theme.TEXT) if active >= 0 else QColor(theme.MUTED))
            p.drawText(box, Qt.AlignCenter, label)


class SpectrumCard(QWidget):
    """Editor for one voice's spectrum: source menu, draggable partials, text fields."""

    playRequested = Signal(object)
    saveRequested = Signal(object)
    deleteRequested = Signal(str)
    sourceChanged = Signal()
    spectrumChanged = Signal()
    dragging = Signal(bool)
    historyChanged = Signal()

    HISTORY = 100
    # Label, tooltip and amplitude rule (partial ratio f, rank by frequency k = 0, 1, ...).
    FILLS = (
        # n is a partial's frequency ratio; i is its place in pitch order (0 for the lowest).
        ("1/n", "Amplitude 1/n, where n is the partial's frequency ratio "
                "(a partial at 2.5\u00d7 gets 0.4) \u2014 a sawtooth-like roll-off",
         lambda f, k: 1.0 / f),
        ("1/\u221an", "Amplitude 1/\u221an, where n is the partial's frequency ratio "
                      "\u2014 a gentle 3 dB/octave roll-off",
         lambda f, k: 1.0 / math.sqrt(f)),
        ("0.88\u2071", "Amplitude 0.88\u2071, where i counts the partials from the lowest "
                      "(i = 0, 1, 2, \u2026), whatever their frequencies",
         lambda f, k: 0.88 ** k),
        ("Equal", "Every partial at full amplitude", lambda f, k: 1.0),
    )

    def __init__(self, letter, copy_sources=None, store=None, parent=None):
        super().__init__(parent)
        self.letter = letter
        self.copy_sources = copy_sources or []
        self.store = store
        self.color = VOICE_COLORS[letter]
        self._animate_next = False
        self._morph_next = False
        self._restoring = False
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(7)

        top = QHBoxLayout()
        top.setSpacing(6)
        self.combo = PresetCombo()
        self.combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.combo.setMinimumContentsLength(10)
        self.combo.deleteRequested.connect(self.deleteRequested.emit)
        self._rebuild_combo()
        top.addWidget(self.combo, 1)
        self.btn_save = Button(icon="ph.floppy-disk",
                               tooltip="Save this spectrum as a preset, or manage your presets")
        self.btn_save.clicked.connect(lambda: self.saveRequested.emit(self))
        top.addWidget(self.btn_save, 0)
        play_btn = Button(icon="ph.play-fill", kind="play", tooltip=f"Play voice {letter} alone")
        play_btn.clicked.connect(lambda: self.playRequested.emit(self))
        top.addWidget(play_btn, 0)
        lay.addLayout(top)

        self.editor = SpectrumEditor(self.color)
        lay.addWidget(self.editor, 1)

        tools = QHBoxLayout()
        tools.setSpacing(4)
        for label, tip, rule in self.FILLS:
            chip = Button(label, kind="ghost", height=26, tooltip=f"{tip}  (keeps the partials)")
            chip.clicked.connect(lambda _=False, r=rule: self.fill_amplitudes(r))
            tools.addWidget(chip)
        tools.addStretch(1)
        self.btn_undo = Button(icon="ph.arrow-counter-clockwise", kind="ghost", height=26,
                               tooltip=f"Undo the last change to voice {letter}  (Ctrl+Z)")
        self.btn_redo = Button(icon="ph.arrow-clockwise", kind="ghost", height=26,
                               tooltip="Redo  (Ctrl+Y)")
        self.btn_undo.clicked.connect(self.undo)
        self.btn_redo.clicked.connect(self.redo)
        tools.addWidget(self.btn_undo)
        tools.addWidget(self.btn_redo)
        lay.addLayout(tools)

        _, freqs, amps = PRESETS[0]
        self.freq_field = Field("Partials", format_partials(freqs), inline=True)
        self.amp_field = Field("Amplitudes", format_partials(amps), inline=True)
        lay.addWidget(self.freq_field)
        lay.addWidget(self.amp_field)
        self.error = QLabel()
        self.error.setObjectName("errorText")
        self.error.setWordWrap(True)
        self.error.hide()
        lay.addWidget(self.error)

        self._typing = QTimer(self)
        self._typing.setSingleShot(True)
        self._typing.setInterval(700)
        self._typing.timeout.connect(self._commit)

        self.freq_field.edit.textChanged.connect(self._on_text_changed)
        self.amp_field.edit.textChanged.connect(self._on_text_changed)
        # textEdited fires only for typing, not for text mirrored from the source.
        self.freq_field.edit.textEdited.connect(self._detach)
        self.amp_field.edit.textEdited.connect(self._detach)
        for edit in (self.freq_field.edit, self.amp_field.edit):
            edit.textEdited.connect(self._on_typed)
            edit.editingFinished.connect(self._commit)
        for _, card in self.copy_sources:
            card.freq_field.edit.textChanged.connect(self._sync_from_source)
            card.amp_field.edit.textChanged.connect(self._sync_from_source)
        self.editor.editStarted.connect(self._on_edit_started)
        self.editor.edited.connect(self._on_edited)
        self.editor.editFinished.connect(self._on_edit_finished)
        if store is not None:
            store.changed.connect(self._on_store_changed)

        if not self.copy_sources:
            self._select_by_text()
        self._on_combo()
        self.combo.currentIndexChanged.connect(self._on_combo)
        self._history = [self._state()]
        self._hpos = 0
        self._update_history_buttons()

    # ── source menu ────────────────────────────────────────────────────────

    def _rebuild_combo(self):
        """Links, built-in presets, the user's presets, then Custom; keeps the selection."""
        current = self.combo.currentData()
        self.combo.blockSignals(True)
        self.combo.clear()
        for i, (name, _) in enumerate(self.copy_sources):
            self.combo.addItem(f"Same as {name}", f"link:{i}")
            self.combo.setItemData(self.combo.count() - 1,
                                   f"Mirror voice {name}; editing switches to Custom",
                                   Qt.ToolTipRole)
        for i, (name, _, _) in enumerate(PRESETS):
            self.combo.addItem(name, f"preset:{i}")
            self.combo.setItemData(self.combo.count() - 1, PRESET_NOTES[name],
                                   Qt.ToolTipRole)
        user = self.store.names() if self.store is not None else []
        if user:
            self.combo.insertSeparator(self.combo.count())
            for name in user:
                freqs, _ = self.store.get(name)
                self.combo.addItem(name, f"user:{name}")
                self.combo.setItemData(self.combo.count() - 1,
                                       f"Your preset \u00b7 {len(freqs)} partials: "
                                       f"{format_partials(freqs)}", Qt.ToolTipRole)
        self.combo.addItem("Custom", "custom")
        if current is None:
            index = 0
        else:
            index = self.combo.findData(current)
            index = index if index >= 0 else self.combo.count() - 1
        self.combo.setCurrentIndex(index)
        self.combo.blockSignals(False)

    def _on_store_changed(self):
        self._rebuild_combo()
        if not self.is_linked():
            self._select_by_text()
        self._update_tooltip()
        self.sourceChanged.emit()

    def select_user_preset(self, name):
        """Point the menu at a just-saved preset (the fields already hold it)."""
        index = self.combo.findData(f"user:{name}")
        if index >= 0:
            self.combo.blockSignals(True)
            self.combo.setCurrentIndex(index)
            self.combo.blockSignals(False)
            self._update_tooltip()
            self._refresh_preview()
            self.sourceChanged.emit()
            self._commit()

    def user_preset_name(self):
        kind, key = self._kind()
        return key if kind == "user" else None

    # ── behaviour ──────────────────────────────────────────────────────────

    def apply_palette(self):
        self.color = VOICE_COLORS[self.letter]
        self.editor.color = QColor(self.color)
        self.editor.update()

    def _kind(self):
        """('link' | 'preset', index), ('user', name) or ('custom', None)."""
        kind, _, key = (self.combo.currentData() or "custom").partition(":")
        if kind in ("link", "preset"):
            return kind, int(key)
        return kind, key or None

    def is_linked(self):
        return self._kind()[0] == "link"

    def _source_card(self):
        kind, i = self._kind()
        return self.copy_sources[i][1] if kind == "link" else None

    def source_name(self):
        kind, i = self._kind()
        return self.copy_sources[i][0] if kind == "link" else None

    def _matched_preset(self):
        """Menu data of the preset the fields match (built-in first), or None."""
        current = ("".join(self.freq_field.text().split()),
                   "".join(self.amp_field.text().split()))

        def same(freqs, amps):
            return current == (format_partials(freqs).replace(" ", ""),
                               format_partials(amps).replace(" ", ""))

        for i, (_, freqs, amps) in enumerate(PRESETS):
            if same(freqs, amps):
                return f"preset:{i}"
        mine = self.user_preset_name()
        names = self.store.names() if self.store is not None else []
        # Prefer the user preset already chosen when two saved presets are identical.
        for name in ([mine] if mine in names else []) + names:
            if same(*self.store.get(name)):
                return f"user:{name}"
        return None

    def _select_by_text(self):
        """Point the menu at the preset the fields match, or Custom."""
        target = self._matched_preset() or "custom"
        self.combo.blockSignals(True)
        self.combo.setCurrentIndex(self.combo.findData(target))
        self.combo.blockSignals(False)
        self._update_tooltip()

    def _update_tooltip(self):
        tip = self.combo.itemData(self.combo.currentIndex(), Qt.ToolTipRole)
        self.combo.setToolTip(tip or "Spectrum source")

    def _set_texts(self, freq_text, amp_text):
        """Replace both fields, then announce one consistent change."""
        fe, ae = self.freq_field.edit, self.amp_field.edit
        if fe.text() == freq_text and ae.text() == amp_text:
            return
        for e in (fe, ae):
            e.blockSignals(True)
        fe.setText(freq_text)
        ae.setText(amp_text)
        for e in (fe, ae):
            e.blockSignals(False)
        ae.textChanged.emit(ae.text())

    def _sync_from_source(self):
        src = self._source_card()
        if src is not None:
            self._set_texts(src.freq_field.text(), src.amp_field.text())

    def _detach(self):
        if self.is_linked():
            self._select_by_text()
            self.sourceChanged.emit()

    def _on_edit_started(self):
        self._detach()
        self.dragging.emit(True)

    def _on_edited(self, freqs, amps):
        self._detach()
        self._set_texts(format_partials(freqs), format_partials(amps))

    def _on_edit_finished(self):
        self.dragging.emit(False)
        self._commit()

    def _on_typed(self, _text=None):
        # Typing is recorded once it pauses, so a word doesn't take one undo per letter.
        self._typing.start()
        self.btn_undo.setEnabled(True)

    def _on_text_changed(self):
        self._refresh_preview()
        if not self.is_linked():
            self._select_by_text()
        self.spectrumChanged.emit()

    def _on_combo(self, _index=None):
        kind, key = self._kind()
        self._animate_next = True
        if kind == "link":
            self._sync_from_source()
        elif kind == "preset":
            _, freqs, amps = PRESETS[key]
            self._set_texts(format_partials(freqs), format_partials(amps))
        elif kind == "user" and self.store is not None and (item := self.store.get(key)):
            self._set_texts(*map(format_partials, item))
        self._update_tooltip()
        self._refresh_preview()
        self._animate_next = False
        self.sourceChanged.emit()
        self.spectrumChanged.emit()
        if hasattr(self, "_history"):
            self._commit()

    def fill_amplitudes(self, rule):
        """Re-weight the current partials by *rule*(ratio, rank)."""
        spec = self.get_spectrum()
        if spec is None:
            return
        freqs = spec["freq"]
        rank = {i: k for k, i in enumerate(np.argsort(freqs, kind="stable"))}
        amps = [rule(f, rank[i]) for i, f in enumerate(freqs)]
        self._morph_next = True
        self._on_edited(list(freqs), amps)
        self._morph_next = False
        self._commit()

    def _refresh_preview(self):
        spec, err = self.parsed()
        ok = spec is not None
        self.freq_field.setInvalid(not ok, err)
        self.amp_field.setInvalid(not ok, err)
        self.error.setText(err or "")
        self.error.setVisible(not ok)
        self.editor.linked_to = self.source_name()
        if ok:
            self.editor.setSpectrum(spec["freq"], spec["amp"], True,
                                    animate=self._animate_next, morph=self._morph_next)
        else:
            self.editor.setSpectrum(self.editor.freqs, self.editor.amps, False)

    def parsed(self):
        """(spectrum, None) or (None, reason); a linked voice reports its source."""
        src = self._source_card()
        if src is not None:
            return src.parsed()
        return parse_spectrum(self.freq_field.text(), self.amp_field.text())

    def get_spectrum(self):
        """Spectrum dict, copied source, or None when the text is invalid."""
        return self.parsed()[0]

    # ── undo / redo ────────────────────────────────────────────────────────

    def _state(self):
        kind, key = self._kind()
        if kind == "link":
            return ("link", key)
        return ("text", self.freq_field.text(), self.amp_field.text())

    def _commit(self):
        """Record the current state if it differs from the last one recorded."""
        self._typing.stop()
        if self._restoring or not hasattr(self, "_history"):
            return
        state = self._state()
        if state == self._history[self._hpos]:
            return
        del self._history[self._hpos + 1:]
        self._history.append(state)
        del self._history[:-self.HISTORY]
        self._hpos = len(self._history) - 1
        self._update_history_buttons()

    def can_redo(self):
        return self._hpos < len(self._history) - 1

    def undo(self):
        self._commit()
        return self._go(-1)

    def redo(self):
        self._commit()
        return self._go(1)

    def _go(self, step):
        j = self._hpos + step
        if not 0 <= j < len(self._history):
            return False
        self._hpos = j
        self._restore(self._history[j])
        self._update_history_buttons()
        return True

    def _restore(self, state):
        self._restoring = True
        self._morph_next = True
        self.combo.blockSignals(True)
        if state[0] == "link":
            self.combo.setCurrentIndex(self.combo.findData(f"link:{state[1]}"))
            self.combo.blockSignals(False)
            self._sync_from_source()
        else:
            self.combo.setCurrentIndex(self.combo.findData("custom"))
            self.combo.blockSignals(False)
            self._set_texts(state[1], state[2])
            self._select_by_text()
        self._update_tooltip()
        self._refresh_preview()
        self._morph_next = False
        self._restoring = False
        self.sourceChanged.emit()
        self.spectrumChanged.emit()

    def _update_history_buttons(self):
        self.btn_undo.setEnabled(self._hpos > 0)
        self.btn_redo.setEnabled(self.can_redo())
        self.historyChanged.emit()
