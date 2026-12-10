"""The Playback card's Sound section: an optional custom ADSR envelope."""

from __future__ import annotations

import json
import math
from dataclasses import asdict

from PySide6.QtCore import QSettings, Qt, Signal
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from .audio import Envelope
from .widgets import Button, Field, Toggle


FIELDS = (("attack", "ATTACK s", "Attack"), ("decay", "DECAY s", "Decay"),
          ("sustain", "SUSTAIN 0\u20131", "Sustain level"),
          ("release", "RELEASE s", "Release"), ("length", "CLICK s", "Click length"))


class SoundControls(QWidget):
    """Expandable controls for a custom envelope. While it is on it replaces Pluck and
    Sustain in every synthesized sound: clicks, glides, keys, MIDI and WAV export.
    Values and the on/off state are saved; edits apply to sounds started after them."""

    changed = Signal()
    failed = Signal(str)

    def __init__(self, settings=None, parent=None):
        super().__init__(parent)
        self.settings = settings if settings is not None else QSettings(
            "DissonanceStudio", "Sound")
        self.load_error = None
        self._envelope, custom = self._load()

        col = QVBoxLayout(self)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(7)
        head = QHBoxLayout()
        head.setSpacing(8)
        self.btn_expand = Button("Sound", "ph.caret-right", kind="ghost", height=28)
        self.btn_expand.setCheckable(True)
        self.btn_expand.setAccessibleName("Sound controls")
        self.btn_expand.toggled.connect(self.setExpanded)
        head.addWidget(self.btn_expand)
        head.addStretch(1)
        self.custom = Toggle("Custom envelope", checked=custom,
                             tooltip="Shape every sound with the envelope below "
                                     "instead of Pluck or Sustain")
        self.custom.toggled.connect(self._on_custom)
        head.addWidget(self.custom)
        col.addLayout(head)

        self.body = QWidget()
        grid = QGridLayout(self.body)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(8)
        self.fields = {}
        for i, (name, label, spoken) in enumerate(FIELDS):
            field = Field(label)
            field.edit.setAccessibleName(spoken)
            field.edit.editingFinished.connect(self._commit)
            self.fields[name] = field
            grid.addWidget(field, i // 3, i % 3)
        self.btn_reset = Button("Reset", "ph.arrow-counter-clockwise",
                                tooltip="Reset defaults")
        self.btn_reset.setAccessibleName("Reset defaults")
        self.btn_reset.clicked.connect(self.reset)
        grid.addWidget(self.btn_reset, 1, 2, Qt.AlignBottom)
        for c in range(3):
            grid.setColumnStretch(c, 1)
        self.error = QLabel()
        self.error.setObjectName("errorText")
        self.error.setWordWrap(True)
        self.error.hide()
        grid.addWidget(self.error, 2, 0, 1, 3)
        self.body.hide()
        col.addWidget(self.body)
        self._show(self._envelope)

    # ── public ─────────────────────────────────────────────────────────────

    def envelope(self):
        """The custom Envelope while it is on, else None (use the playback style)."""
        return self._envelope if self.custom.isChecked() else None

    def values(self):
        """The saved envelope, whether or not it is on."""
        return self._envelope

    def setExpanded(self, on):
        if self.btn_expand.isChecked() != on:
            self.btn_expand.setChecked(on)
        self.btn_expand.setIconName("ph.caret-down" if on else "ph.caret-right")
        self.body.setVisible(on)

    def reset(self):
        """Restore the default envelope (leaving it on or off)."""
        self._show(Envelope())
        self._commit()

    # ── internals ──────────────────────────────────────────────────────────

    def _show(self, envelope):
        for name, field in self.fields.items():
            field.edit.setText(f"{getattr(envelope, name):g}")
            field.setInvalid(False)
        self.error.hide()

    def _commit(self):
        values, problems = {}, []
        for name, _, label in FIELDS:
            field = self.fields[name]
            low, high = Envelope.LIMITS[name]
            try:
                value = float(field.text())
            except ValueError:
                value = math.nan
            ok = math.isfinite(value) and low <= value <= high
            message = f"{label} must be between {low:g} and {high:g}"
            field.setInvalid(not ok, message)
            if ok:
                values[name] = value
            else:
                problems.append(message)
        if problems:
            self.error.setText("; ".join(problems))
            self.error.show()
            return
        self.error.hide()
        envelope = Envelope(**values)
        if envelope != self._envelope:
            self._envelope = envelope
            self._save()
            self.changed.emit()

    def _on_custom(self, _on):
        self._save()
        self.changed.emit()

    def _load(self):
        try:
            custom = self.settings.value("custom", False, type=bool)
            raw = self.settings.value("envelope", "")
            if self.settings.status() != QSettings.NoError:
                raise ValueError("settings are unreadable; check permissions and format")
            if not raw:
                return Envelope(), bool(custom)
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError("expected envelope values")
            return Envelope(**data), bool(custom)
        except (ValueError, TypeError) as exc:
            self.load_error = f"Couldn't read the sound settings ({exc}); using defaults"
            return Envelope(), False

    def _save(self):
        self.settings.setValue("custom", self.custom.isChecked())
        self.settings.setValue("envelope", json.dumps(asdict(self._envelope)))
        self.settings.sync()
        if self.settings.status() != QSettings.NoError:
            self.failed.emit("Couldn't save the sound settings; check settings permissions")
