"""The scale controls (shared by the live overlay popover and the figure editor) and the
name popover for saving a scale."""

from __future__ import annotations

from PySide6.QtCore import Signal, Qt
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QLayout, QVBoxLayout, QWidget

from . import theme
from .scale import (equal_major, equal_temperament, format_degrees, just_chromatic,
                    just_major, parse_degrees, Scale, ScaleStore)
from .widgets import Button, Field, global_rect, Popover, PresetCombo, StoreNamePopover

MAJOR_KEYS = ("12", "just")         # the choices that have a major-scale option


class ScaleNamePopover(StoreNamePopover):
    """Names a set of degrees and saves them as a scale."""

    MISSING = "No scale store"
    HINT = "Saved scales appear in this menu"

    def __init__(self, parent=None):
        super().__init__("Scale name", ScaleStore.MAX_NAME, parent)

    def popup(self, anchor, store, suggestion=""):
        self.store = store
        super().popup(anchor, "Save scale", suggestion)


class ScaleControls(QWidget):
    """Choose a scale: off, 12-TET, n-TET, 5-limit just (the 12-note guides can be
    reduced to major without restricting playback), your own ratios, or a saved scale.
    Holds no overlay itself;
    scaleChanged says what was chosen (a Scale, or None for off)."""

    scaleChanged = Signal(object)
    shapeChanged = Signal()             # rows were shown or hidden, or the note changed
    saving = Signal()                   # the name popover is about to open
    saved = Signal(str)
    failed = Signal(str)                # a saved scale couldn't be written or deleted
    exportRequested = Signal(object)    # the shown Scale, to write as a Scala file

    def __init__(self, store, width=330, name_parent=None, scala=False, parent=None):
        super().__init__(parent)
        self.store = store
        self._scale = None
        self._to_save = None
        self._name_pop = ScaleNamePopover(name_parent or self)
        self._name_pop.accepted.connect(self._save_named)
        col = QVBoxLayout(self)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(9)

        self.combo = PresetCombo()
        self.combo.setFixedWidth(width)
        self.combo.setToolTip("Only the chosen scale's ratios are drawn; nothing repeats "
                              "at the octave.")
        self.combo.deleteRequested.connect(self._delete)
        col.addWidget(self.combo)

        self.chk_major = QCheckBox("Major scale only")
        self.chk_major.setToolTip("Show only major-scale guides; all 12 notes remain playable")
        self.chk_major.toggled.connect(lambda _: self._apply())
        self.btn_scala = Button("Export .scl\u2026", "ph.download-simple", kind="ghost",
                                height=30)
        self.btn_scala.setToolTip("Export a Scala scale (.scl) and keyboard mapping (.kbm) "
                                  "for DAWs and synths")
        self.btn_scala.clicked.connect(self._export_scala)
        self._scala = scala
        major_row = QHBoxLayout()
        major_row.setContentsMargins(0, 0, 0, 0)
        major_row.addWidget(self.chk_major)
        major_row.addStretch(1)
        major_row.addWidget(self.btn_scala)
        self.major_row = QWidget()
        self.major_row.setLayout(major_row)
        col.addWidget(self.major_row)

        self.f_steps = Field("STEPS PER OCTAVE", "19")
        self.f_steps.edit.setFixedWidth(96)
        self.f_steps.edit.textEdited.connect(lambda _: self._apply())
        # n-TET: the export button sits right of the steps field, level with its box.
        self._steps_row = QHBoxLayout()
        self._steps_row.setContentsMargins(0, 0, 0, 0)
        self._steps_row.addWidget(self.f_steps)
        self._steps_row.addStretch(1)
        col.addLayout(self._steps_row)
        self.f_custom = Field("NOTES", "")
        self.f_custom.edit.setPlaceholderText("1, 9/8, 1.25, 702c")
        self.f_custom.edit.setToolTip(
            "Comma-separated notes as ratios (1.5 or 3/2) or cents (702c). Each note is "
            "labelled with its nearest interval.")
        self.f_custom.edit.textEdited.connect(lambda _: self._apply())
        col.addWidget(self.f_custom)

        # Only help for blank custom notes and errors; hidden (taking no space) otherwise.
        self.note = QLabel()
        self.note.setObjectName("hint")
        self.note.setTextFormat(Qt.RichText)
        self.note.setWordWrap(True)
        self.note.setFixedWidth(width)
        col.addWidget(self.note)

        self.btn_save = Button("Save\u2026", "ph.floppy-disk", kind="ghost", height=30)
        self.btn_save.setToolTip("Save these ratios as a named scale")
        self.btn_save.clicked.connect(self._save)
        # Custom ratios: Save on the left and the export button (moved here) on the right.
        self._actions = QHBoxLayout()
        self._actions.setContentsMargins(0, 0, 0, 0)
        self._actions.addWidget(self.btn_save)
        self._actions.addStretch(1)
        col.addLayout(self._actions)

        self.store.changed.connect(self._fill)
        self._fill()
        self.combo.currentIndexChanged.connect(lambda _: self._choice_changed())
        self._choice_changed()

    # --- public ---

    def scale(self):
        """The scale chosen, or None when off."""
        return self._scale

    def playback_scale(self):
        """Full chromatic notes for 12-TET/just, independent of major-only guides."""
        scale, err = self._current()
        if err:
            return None
        key = self.combo.currentData()
        if key == "12":
            return equal_temperament(12)
        if key == "just":
            return just_chromatic()
        return scale

    def state(self):
        return dict(key=self.combo.currentData(), major=self.chk_major.isChecked(),
                    steps=self.f_steps.text(), custom=self.f_custom.text())

    def set_state(self, state):
        self.chk_major.blockSignals(True)
        self.chk_major.setChecked(bool(state.get("major")))
        self.chk_major.blockSignals(False)
        self.f_steps.edit.setText(state.get("steps", "19"))
        self.f_custom.edit.setText(state.get("custom", ""))
        # Historical prime-limit settings are ignored: just intonation is always 5-limit.
        self._choose(max(0, self.combo.findData(state.get("key"))))

    def select_saved(self, name):
        i = self.combo.findData(f"user:{name}")
        if i >= 0:
            self._choose(i)

    def set_degrees(self, degrees):
        """Make *degrees* the custom scale (what was added or removed on the curve), or turn
        the overlay off when none are left. The box gets their values: built-in scales'
        interval labels are dropped, and only names chosen in custom/saved scales stay."""
        if degrees:
            key = self.combo.currentData()
            if not (key == "custom" or (isinstance(key, str) and key.startswith("user:"))):
                degrees = tuple((ratio, "") for ratio, _ in degrees)
            self.f_custom.edit.setText(format_degrees(degrees))
            self._choose(self.combo.findData("custom"))
        else:
            self._choose(self.combo.findData("off"))

    def _choose(self, index):
        """Select a row and apply it once, even when it is already the selected one (its
        contents may have changed)."""
        self.combo.blockSignals(True)
        self.combo.setCurrentIndex(index)
        self.combo.blockSignals(False)
        self._choice_changed()

    # --- internals ---

    def _fill(self):
        keep = self.combo.currentData()
        self.combo.blockSignals(True)
        self.combo.clear()
        for label, key in (("Off", "off"), ("12-TET (equal temperament)", "12"),
                           ("n-TET", "ntet"),
                           ("Just intonation", "just"),
                           ("Custom ratios\u2026", "custom")):
            self.combo.addItem(label, key)
        for name in self.store.names():
            self.combo.addItem(name, f"user:{name}")
        i = self.combo.findData(keep)
        self.combo.setCurrentIndex(i if i >= 0 else 0)
        self.combo.blockSignals(False)
        if i < 0 and keep is not None and self._scale is not None:
            self._choice_changed()
        elif i >= 0 and isinstance(keep, str) and keep.startswith("user:"):
            self._apply()       # the selected saved scale may have just been replaced

    def _delete(self, name):
        try:
            self.store.delete(name)
        except OSError as exc:
            self.failed.emit(f"Couldn't delete the scale: {exc}")

    def _choice_changed(self):
        key = self.combo.currentData()
        custom = key == "custom"
        # One export button: in the row under the menu, right of the n-TET steps, or right
        # of Save below custom ratios.
        row = (self._actions if custom else self._steps_row if key == "ntet"
               else self.major_row.layout())
        if row.indexOf(self.btn_scala) < 0:
            row.addWidget(self.btn_scala)
            if key == "ntet":
                row.setAlignment(self.btn_scala, Qt.AlignBottom)
        self.chk_major.setVisible(key in MAJOR_KEYS)
        self.btn_scala.setVisible(self._scala and key != "off")
        self.major_row.setVisible(key in MAJOR_KEYS
                                  or (self._scala and key not in ("off", "custom", "ntet")))
        self.f_steps.setVisible(key == "ntet")
        self.f_custom.setVisible(custom)
        self.btn_save.setVisible(custom)
        self._apply()

    def _current(self):
        """(Scale or None, error or None) for the controls."""
        key = self.combo.currentData()
        major = self.chk_major.isChecked()
        if key == "off":
            return None, None
        if key == "12":
            return (equal_major() if major else equal_temperament(12)), None
        if key == "ntet":
            try:
                return equal_temperament(int(self.f_steps.text())), None
            except ValueError:
                return None, "Steps per octave must be a whole number from 1 to 72"
        if key == "just":
            return (just_major() if major else just_chromatic()), None
        if key == "custom":
            degrees, err = parse_degrees(self.f_custom.text())
            return (Scale("Custom ratios", degrees) if degrees else None), err
        scale = self.store.get(key[5:]) if isinstance(key, str) else None
        return scale, None if scale else "That scale is gone"

    def _apply(self):
        key = self.combo.currentData()
        scale, err = self._current()
        invalid = err is not None
        self.f_steps.setInvalid(invalid and key == "ntet", err)
        self.f_custom.setInvalid(invalid and key == "custom" and bool(self.f_custom.text()), err)
        self.btn_save.setEnabled(not invalid and scale is not None)
        self.btn_scala.setEnabled(not invalid and scale is not None)
        if invalid:
            blank = key == "custom" and not self.f_custom.text().strip()
            self.note.setText("Notes the overlay marks, e.g. 1, 9/8, 1.25, 702c" if blank
                              else f"<span style='color:{theme.RED}'>{err}</span>")
        else:
            self.note.clear()
        self.note.setVisible(invalid)
        self.shapeChanged.emit()
        if invalid:
            return
        self._scale = scale
        self.scaleChanged.emit(scale)

    def _export_scala(self):
        if self._scale is not None:
            self.exportRequested.emit(self._scale)

    def _save(self):
        degrees, err = parse_degrees(self.f_custom.text())
        if degrees:
            self._to_save = degrees
            self.saving.emit()
            self._name_pop.popup(global_rect(self.btn_save), self.store, "")

    def _save_named(self, name):
        if not self._to_save:
            return
        try:
            self.store.save(name, self._to_save)
        except OSError as exc:
            self.failed.emit(f"Couldn't save the scale: {exc}")
            return
        self._to_save = None
        self.select_saved(name)
        self.saved.emit(name)


class ScalePopover(Popover):
    """The scale drawn over the live curve."""

    scaleChanged = Signal(object)       # a Scale, or None for off
    saved = Signal(str)
    failed = Signal(str)
    exportRequested = Signal(object)

    def __init__(self, store, parent=None):
        super().__init__(parent)
        self.store = store
        s = self.SHADOW
        col = QVBoxLayout(self)
        col.setContentsMargins(s + 16, s + 13, s + 16, s + 14)
        col.setSpacing(9)
        title = QLabel("SCALE OVERLAY")
        title.setObjectName("cardTitle")
        col.addWidget(title)
        self.controls = ScaleControls(store, name_parent=parent, scala=True)
        self.controls.scaleChanged.connect(self.scaleChanged)
        self.controls.saved.connect(self.saved)
        self.controls.failed.connect(self.failed)
        self.controls.saving.connect(self.dismiss)
        self.controls.exportRequested.connect(self.dismiss)
        self.controls.exportRequested.connect(self.exportRequested)
        # Always exactly as tall as what's shown: a manual adjustSize() ran before hidden
        # rows and the note had updated, so the card kept the previous choice's height.
        col.setSizeConstraint(QLayout.SetFixedSize)
        self.controls.shapeChanged.connect(self._fit)
        col.addWidget(self.controls)
        tip = QLabel("Ctrl-click the curve to add or remove a degree.")
        tip.setObjectName("hint")
        tip.setWordWrap(True)
        tip.setFixedWidth(330)
        col.addWidget(tip)
        self.adjustSize()

    def _fit(self):
        # Rows hidden a moment ago only reach the layouts through posted events: settle now.
        for layout in self.controls.findChildren(QLayout):
            layout.invalidate()
        self.controls.layout().invalidate()
        self.controls.updateGeometry()
        self.layout().invalidate()
        self.layout().activate()

    def scale(self):
        return self.controls.scale()

    def playback_scale(self):
        return self.controls.playback_scale()

    def state(self):
        return self.controls.state()

    def set_state(self, state):
        self.controls.set_state(state)

    def select_saved(self, name):
        self.controls.select_saved(name)

    def set_degrees(self, degrees):
        self.controls.set_degrees(degrees)