"""The sweep's transport bar (under the plot) and its settings popover."""

from __future__ import annotations

import math

from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import (QGraphicsOpacityEffect, QGridLayout, QHBoxLayout, QLabel,
                               QLayout, QSizePolicy, QSlider, QStyle, QStyleOptionSlider,
                               QVBoxLayout, QWidget)

from . import theme
from .music import (DEFAULT_REF, exact_hz, format_ratio, FREQ_HELP, freq_to_midi, note_name,
                    note_text, parse_freq, parse_ratio, PIANO_HIGH, PIANO_LOW, RATIO_HELP)
from .piano import draw_mini_piano, PianoPopup
from .sweep import PARAM_NAMES, Sweep
from .theme import mono_font, VOICE_COLORS
from .widgets import Button, DropDownCombo, Field, global_rect, Popover, Segmented, Toggle


class Scrubber(QSlider):
    """Timeline slider: a click jumps straight there, then drags."""

    RANGE = 1000

    def __init__(self, parent=None):
        super().__init__(Qt.Horizontal, parent)
        self.setRange(0, self.RANGE)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.NoFocus)
        self.setMinimumWidth(80)

    def setFraction(self, f):
        if not self.isSliderDown():
            self.blockSignals(True)
            self.setValue(round(min(max(f, 0.0), 1.0) * self.RANGE))
            self.blockSignals(False)

    def fraction(self):
        return self.value() / self.RANGE

    def mousePressEvent(self, ev):
        if ev.button() == Qt.LeftButton:
            opt = QStyleOptionSlider()
            self.initStyleOption(opt)
            style = self.style()
            groove = style.subControlRect(QStyle.CC_Slider, opt, QStyle.SC_SliderGroove, self)
            handle = style.subControlRect(QStyle.CC_Slider, opt, QStyle.SC_SliderHandle, self)
            if not handle.contains(ev.position().toPoint()):
                # Put the handle under the cursor first, so the press starts a drag.
                x = ev.position().x() - groove.x() - handle.width() / 2
                self.blockSignals(True)
                self.setValue(QStyle.sliderValueFromPosition(
                    self.minimum(), self.maximum(), int(x), groove.width() - handle.width()))
                self.blockSignals(False)
        super().mousePressEvent(ev)

    def wheelEvent(self, ev):
        ev.ignore()


class SweepBar(QWidget):
    """Transport for a sweep: play/pause, stop, timeline, time and the swept value."""

    playClicked = Signal()
    stopClicked = Signal()
    closeClicked = Signal()
    scrubStarted = Signal()
    scrubMoved = Signal(float)      # fraction of the sweep
    scrubEnded = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("plain")
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 8, 0, 0)
        row.setSpacing(8)
        self.btn_play = Button(icon="ph.play-fill", kind="play", tooltip="Play the sweep")
        self.btn_play.clicked.connect(self.playClicked.emit)
        self.btn_stop = Button(icon="ph.stop-fill", kind="ghost",
                               tooltip="Stop, and put the voice or fundamental back as it was")
        self.btn_stop.clicked.connect(self.stopClicked.emit)
        self.scrub = Scrubber()
        self.scrub.sliderPressed.connect(self._pressed)
        self.scrub.sliderMoved.connect(lambda _: self.scrubMoved.emit(self.scrub.fraction()))
        self.scrub.sliderReleased.connect(self.scrubEnded.emit)
        self.time = QLabel()
        self.time.setFont(mono_font(9))
        self.time.setObjectName("hint")
        self.value = QLabel()
        self.value.setFont(mono_font(9))
        self.value.setTextFormat(Qt.RichText)
        self.value.setMinimumWidth(1)
        self.value.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        self.btn_close = Button(icon="ph.x", kind="ghost",
                                tooltip="Close the sweep (puts the voice or fundamental "
                                        "back as it was)")
        self.btn_close.clicked.connect(self.closeClicked.emit)
        for w in (self.btn_play, self.btn_stop):
            row.addWidget(w, 0)
        row.addWidget(self.scrub, 1)
        row.addWidget(self.time, 0)
        row.addSpacing(4)
        row.addWidget(self.value, 0)
        row.addSpacing(4)
        row.addWidget(self.btn_close, 0)
        self.setState(False, False)

    def _pressed(self):
        self.scrubStarted.emit()
        self.scrubMoved.emit(self.scrub.fraction())

    def setState(self, playing, engaged):
        self.btn_play.setIconName("ph.pause-fill" if playing else "ph.play-fill")
        self.btn_play.setToolTip("Pause the sweep" if playing else "Play the sweep")
        self.btn_stop.setEnabled(engaged)

    def setPosition(self, t, duration):
        self.scrub.setFraction(t / duration if duration > 0 else 0.0)
        self.time.setText(f"{t:4.1f} / {duration:.1f} s")

    def setValueText(self, sweep, value=None):
        """Show the swept partial, or the fundamental, and its value now (or its range when
        idle)."""
        if sweep.fundamental:
            what, dot = "Fundamental", theme.SUBTEXT
        else:
            what = f"{sweep.letter} #{sweep.partial + 1} {sweep.param}"
            dot = VOICE_COLORS[sweep.letter]
        if value is None:
            now = (f"{sweep.format_value(sweep.start)} \u2192 "
                   f"{sweep.format_value(sweep.end)}")
            color = theme.MUTED
        else:
            now, color = sweep.format_value(value), theme.TEXT
            if sweep.fundamental:
                now += f" {note_text(value)}"
        self.value.setText(f"<span style='color:{dot}'>\u25cf</span> "
                           f"<span style='color:{theme.SUBTEXT}'>{what}</span> "
                           f"<b style='color:{color}'>{now}</b>")

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        # In a narrow window the value readout makes way for the timeline.
        self.value.setVisible(self.width() >= 460)

    def sizeHint(self):
        return QSize(600, 40)


class PianoPickButton(Button):
    """Small square button with a mini keyboard, beside a fundamental endpoint's field."""

    def __init__(self, tooltip=None, height=30, parent=None):
        super().__init__(kind="default", tooltip=tooltip, height=height, parent=parent)
        self.setFocusPolicy(Qt.TabFocus)

    def paintEvent(self, ev):
        super().paintEvent(ev)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        r = QRectF(self.rect())
        _, _, fg = self._colors()
        draw_mini_piano(p, QRectF(r.center().x() - 7.5, r.center().y() - 6, 15, 12), fg)


PARAMS = ("amp", "freq", "ref")
PICK_SPACING = 4                # between an endpoint's edit and its piano button
PARAM_TIP = ("Amplitude moves the partial's amplitude.\n"
             "Pitch moves the partial's frequency ratio.\n"
             "Fundamental moves the fundamental (Hz) under every voice; Voice and Partial "
             "don't apply")


class SweepForm(QWidget):
    """Which partial of which voice moves, or the fundamental, between which values and how
    fast. Shared by the sweep popover and the figure editor; sweep() is the Sweep the
    controls describe, or None while they're invalid (error() says why, and the note shows
    it)."""

    changed = Signal()          # any setting edited, after validating
    submitted = Signal()        # Return pressed in a field

    def __init__(self, field_width=96, parent=None, params=PARAMS, fixed_voice=None):
        super().__init__(parent)
        self.setObjectName("plain")
        self._params = tuple(params)
        if not self._params or any(param not in PARAMS for param in self._params):
            raise ValueError("Sweep parameters must be selected from PARAMS")
        col = QVBoxLayout(self)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(9)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)
        self.voice = Segmented(["A", "B", "C"], height=30)
        voice_rows = []
        self.partial = DropDownCombo()
        labels = {"amp": "Amplitude", "freq": "Pitch", "ref": "Fundamental"}
        self.param = Segmented([labels[param] for param in self._params], height=30)
        self.param.setToolTip(
            PARAM_TIP if "ref" in self._params else
            "Amplitude moves the partial's amplitude.\n"
            "Pitch moves the partial's frequency ratio")
        self._partial_rows = []     # (label, control) for Voice and Partial
        for r, (text, w) in enumerate((("Voice", self.voice), ("Partial", self.partial),
                                       ("Change", self.param))):
            label = QLabel(text)
            label.setObjectName("fieldLabel")
            grid.addWidget(label, r, 0, Qt.AlignLeft | Qt.AlignVCenter)
            grid.addWidget(w, r, 1)
            if w is not self.param:
                self._partial_rows += [label, w]
            if w is self.voice:
                voice_rows += [label, w]
        if fixed_voice is not None:
            if fixed_voice not in range(3):
                raise ValueError("Fixed voice must be 0, 1, or 2")
            self.voice.setCurrentIndex(fixed_voice, animate=False)
            for w in voice_rows:
                w.hide()
        grid.setColumnStretch(1, 1)
        col.addLayout(grid)

        fields = QHBoxLayout()
        fields.setSpacing(8)
        self._fields, self._field_width = fields, field_width
        self.f_from = Field("FROM", "0")
        self.f_to = Field("TO", "1")
        self.f_rate = Field("RATE /s", "0.2")
        self._pick_buttons = {}     # endpoint field -> its piano button
        for f in (self.f_from, self.f_to, self.f_rate):
            f.edit.textEdited.connect(self._edited)
            f.edit.returnPressed.connect(self.submitted.emit)
            if f is self.f_rate:
                f.edit.setFixedWidth(field_width)
                fields.addWidget(f, 0)
                continue
            self._add_picker(f)
            # From and To share the row's width, the edit giving way to the piano button
            # when it shows; Ignored keeps the row's size hint the same either way.
            policy = f.sizePolicy()
            policy.setHorizontalPolicy(QSizePolicy.Ignored)
            f.setSizePolicy(policy)
            f.setMinimumWidth(field_width)
            fields.addWidget(f, 1)
        col.addLayout(fields)
        self.note = QLabel()
        self.note.setObjectName("hint")
        self.note.setTextFormat(Qt.RichText)
        col.addWidget(self.note)

        self._piano = None          # this form's own endpoint picker, made on first use
        self._piano_field = None    # the endpoint field it is setting
        self._spectra = (None, None, None)
        self._amp_memory = ("0", "1", "0.2")    # Amplitude's fields while another Change shows
        self._fundamental = DEFAULT_REF
        self._param_index = 0
        self._sweep = None
        self._error = None
        self.voice.changed.connect(lambda _: self._target_changed(voice=True))
        self.partial.currentIndexChanged.connect(lambda _: self._target_changed())
        self.param.changed.connect(self._param_changed)
        self._show_param()
        self.apply_palette()

    # ── public ─────────────────────────────────────────────────────────────

    def apply_palette(self):
        for i, letter in enumerate("ABC"):
            self.voice.setColor(i, VOICE_COLORS[letter])

    def setSpectra(self, spectra):
        """The voices' spectra (None where invalid), to list the chosen voice's partials."""
        self._spectra = tuple(spectra)
        self._fill_partials()
        self.validate()

    def setFundamental(self, hz):
        """The fundamental (Hz) a fundamental sweep starts from when Fundamental is chosen;
        doesn't change settings already showing."""
        if hz is not None and math.isfinite(hz) and hz > 0:
            self._fundamental = float(hz)

    def setSweep(self, sweep):
        self._block(True)
        self.voice.setCurrentIndex(sweep.voice, animate=False)
        self._param_index = self._params.index(sweep.param)
        self.param.setCurrentIndex(self._param_index, animate=False)
        self._fill_partials(sweep.partial)
        for f, v in ((self.f_from, sweep.start), (self.f_to, sweep.end),
                     (self.f_rate, sweep.rate)):
            f.edit.setText(self._exact_text(f, v) if sweep.fundamental else f"{v:g}")
        self._block(False)
        self._show_param()
        self.validate()

    def sweep(self):
        """The Sweep the controls describe, or None while they're invalid."""
        return self._sweep

    def error(self):
        """Why sweep() is None, or None when it isn't."""
        return self._error

    def fields_width(self):
        """Width the From, To and Rate row needs for every edit at its full field width
        beside the piano buttons, whether or not they show now."""
        pick = max(b.sizeHint().width() for b in self._pick_buttons.values())
        return 3 * self._field_width + 2 * (pick + PICK_SPACING) + 2 * self._fields.spacing()

    def _exact_text(self, field, v):
        """Text for a fundamental sweep's *field* that reads back as exactly *v*: what it
        shows already if that does (a note, say), else Hz with every digit needed."""
        try:
            if (float if field is self.f_rate else parse_freq)(field.text()) == v:
                return field.text()
        except ValueError:
            pass
        return exact_hz(v)

    def validate(self):
        """Read the controls into a Sweep, flagging what's wrong; emits changed."""
        param = self._params[self.param.currentIndex()]
        amp, ref = param == "amp", param == "ref"
        bad, problem, values = [], None, []
        for f in (self.f_from, self.f_to):
            try:
                if ref:
                    v = parse_freq(f.text())
                else:
                    v = float(f.text()) if amp else parse_ratio(f.text())
                ok = math.isfinite(v) and (v >= 0 if amp else v > 0)
            except ValueError:
                ok = False
            if not ok:
                bad.append(f)
                problem = problem or ("Amplitudes must be 0 or more" if amp else
                                      f"Fundamentals must be {FREQ_HELP}" if ref else
                                      f"Pitches must be {RATIO_HELP}")
            values.append(v if ok else None)
        try:
            rate = float(self.f_rate.text())
            ok = math.isfinite(rate) and rate > 0
        except ValueError:
            ok = False
        if not ok:
            bad.append(self.f_rate)
            problem = problem or ("Rate must be above 0 Hz per second" if ref else
                                  "Rate must be above 0 per second")
        if problem is None and values[0] == values[1]:
            bad += [self.f_from, self.f_to]
            problem = "From and To must differ"
        if problem is None and not math.isfinite(abs(values[1] - values[0]) / rate):
            bad += [self.f_from, self.f_to, self.f_rate]
            problem = "The sweep would never end: raise Rate or narrow From and To"
        if problem is None and not ref and self.partial.currentIndex() < 0:
            problem = f"Voice {'ABC'[self.voice.currentIndex()]} has no valid partials"
        for f in (self.f_from, self.f_to, self.f_rate):
            f.setInvalid(f in bad, problem)
        if problem is None:
            sweep = Sweep(self.voice.currentIndex(), max(self.partial.currentIndex(), 0),
                          param, values[0], values[1], rate)
            self.note.setText(f"{PARAM_NAMES[sweep.param].capitalize()} "
                              f"{sweep.span_text()}")
        else:
            sweep = None
            self.note.setText(f"<span style='color:{theme.RED}'>{problem}</span>")
        self._sweep, self._error = sweep, problem
        self.changed.emit()

    # ── internals ──────────────────────────────────────────────────────────

    def _block(self, on):
        for w in (self.voice, self.partial, self.param):
            w.blockSignals(on)

    def _add_picker(self, field):
        """Put a piano button after *field*'s edit, under its label; only a fundamental
        sweep shows it."""
        lay = field.layout()
        lay.removeWidget(field.edit)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(PICK_SPACING)
        row.addWidget(field.edit)
        which = "From" if field is self.f_from else "To"
        btn = PianoPickButton(tooltip=f"Pick the {which} note on a piano (sets only this "
                                      f"endpoint)",
                              height=field.edit.sizeHint().height())
        btn.clicked.connect(lambda: self._open_picker(field))
        btn.setVisible(False)
        row.addWidget(btn)
        lay.addLayout(row)
        self._pick_buttons[field] = btn

    def _picker(self):
        if self._piano is None:
            # Picking an endpoint plays nothing and sets no fundamental but the field's.
            self._piano = PianoPopup(self, selection_only=True)
            self._piano.noteChosen.connect(self._on_picked)
        return self._piano

    def _open_picker(self, field):
        """Open the piano for *field*; its own button closes it again, and the other
        endpoint's button moves it to that endpoint."""
        piano = self._picker()
        if piano.isVisible() and field is self._piano_field:
            piano.dismiss()
            return
        self._piano_field = field
        try:
            freq = parse_freq(field.text())
        except ValueError:
            freq = self._fundamental
        caption = f"SWEEP  \u00b7  {'FROM' if field is self.f_from else 'TO'}"
        if piano.isVisible():
            piano.caption.setText(caption)
            piano.setFrequency(freq)
            n = int(min(max(round(freq_to_midi(freq)), PIANO_LOW), PIANO_HIGH))
            piano.keyboard.ensure_visible(n)
            return
        btn = self._pick_buttons[field]
        piano.popup(global_rect(field.edit, btn), freq, caption)

    def _on_picked(self, freq):
        """Write the key chosen as its note name, which reads back as exactly that key."""
        field = self._piano_field
        if field is None or self._param_index != 2:
            return
        field.edit.setText(note_name(round(freq_to_midi(freq))))
        self.validate()

    def _fill_partials(self, keep=None):
        spec = self._spectra[self.voice.currentIndex()]
        keep = self.partial.currentIndex() if keep is None else keep
        self.partial.blockSignals(True)
        self.partial.clear()
        if spec is not None:
            for i, (f, a) in enumerate(zip(spec["freq"], spec["amp"])):
                self.partial.addItem(f"#{i + 1}  \u00b7  \u00d7{format_ratio(f)}  \u00b7  "
                                     f"amp {a:.3g}")
            self.partial.setCurrentIndex(min(max(keep, 0), self.partial.count() - 1))
        self.partial.blockSignals(False)

    def _current_ratio(self):
        spec = self._spectra[self.voice.currentIndex()]
        i = self.partial.currentIndex()
        return spec["freq"][i] if spec is not None and 0 <= i < len(spec["freq"]) else None

    def _target_changed(self, voice=False):
        if voice:
            self._fill_partials()
        if self._param_index == 1:
            self._pitch_defaults()
        self.validate()

    def _pitch_defaults(self):
        f = self._current_ratio()
        if f is not None:
            self._set_fields(f"{f:.4g}", f"{f + 0.5:.4g}", "0.1")

    def _fundamental_defaults(self):
        # An octave up from the fundamental in about 5 s.
        f = self._fundamental
        self._set_fields(exact_hz(f), exact_hz(2 * f), f"{f / 5:.4g}")

    def _show_param(self):
        """Label the fields with the chosen parameter's units, and grey out Voice and
        Partial for the fundamental, which they don't apply to."""
        ref = self._params[self._param_index] == "ref"
        for f, text in ((self.f_from, "FROM"), (self.f_to, "TO")):
            f.findChild(QLabel).setText(f"{text} Hz" if ref else text)
        self.f_rate.findChild(QLabel).setText("RATE Hz/s" if ref else "RATE /s")
        for btn in self._pick_buttons.values():
            btn.setVisible(ref)
        if not ref and self._piano is not None and self._piano.isVisible():
            self._piano.dismiss()
        for w in self._partial_rows:
            w.setEnabled(not ref)
            if ref and w.graphicsEffect() is None:
                fade = QGraphicsOpacityEffect(w)
                fade.setOpacity(0.4)
                w.setGraphicsEffect(fade)
            elif not ref and w.graphicsEffect() is not None:
                w.setGraphicsEffect(None)

    def _param_changed(self, index):
        if index == self._param_index:
            return
        if self._param_index == 0:
            self._amp_memory = (self.f_from.text(), self.f_to.text(), self.f_rate.text())
        self._param_index = index
        if index == 0:
            self._set_fields(*self._amp_memory)
        elif index == 1:
            self._pitch_defaults()
        else:
            self._fundamental_defaults()
        self._show_param()
        self.validate()

    def _set_fields(self, a, b, rate):
        for f, v in ((self.f_from, a), (self.f_to, b), (self.f_rate, rate)):
            f.edit.setText(v)

    def _edited(self, _text=None):
        self.validate()


SHARED_SCALE_TIP = ("On: one scale for the whole sweep, so the curve rises and falls with "
                    "it.\nOff: every frame is scaled to its own peak, as everywhere else")


class SweepPopover(Popover):
    """Sweep settings: which partial moves, between which values, how fast."""

    changed = Signal()          # any setting edited
    playRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        s = self.SHADOW
        col = QVBoxLayout(self)
        col.setContentsMargins(s + 16, s + 13, s + 16, s + 14)
        col.setSpacing(9)
        title = QLabel("SWEEP")
        title.setObjectName("cardTitle")
        col.addWidget(title)

        self.form = SweepForm()
        self.form.submitted.connect(self._play)
        # One width for every Change (see _fit_width): the summary or error wraps to the
        # controls' width instead of widening the card.
        self.form.note.setWordWrap(True)
        col.addWidget(self.form)
        # Always exactly as tall as what's shown, as the wrapped note grows and shrinks.
        col.setSizeConstraint(QLayout.SetFixedSize)
        self._rows = [self.form.layout().itemAt(0), self.form.layout().itemAt(1)]

        toggles = QHBoxLayout()
        toggles.setSpacing(14)
        self.loop = Toggle("Loop", tooltip="Play back and forth until paused")
        self.sound = Toggle("Sound",
                            tooltip="Keep the last sound you played sounding while the "
                                    "partial or fundamental changes")
        self.shared = Toggle("Shared scale", tooltip=SHARED_SCALE_TIP)
        for t in (self.loop, self.sound, self.shared):
            t.toggled.connect(lambda _: self.changed.emit())
            toggles.addWidget(t)
        toggles.addStretch(1)
        self.btn_play = Button("Play", "ph.play-fill", kind="play", height=30,
                               tooltip="Play the sweep")
        self.btn_play.clicked.connect(self._play)
        self.btn_play.setEnabled(False)
        toggles.addWidget(self.btn_play)
        # Its size hint (toggles + Play) counts in _fit_width, so nothing squeezes.
        self._rows.append(toggles)
        col.addLayout(toggles)
        self._fit_width()
        self.form.changed.connect(self._form_changed)

    # ── public ─────────────────────────────────────────────────────────────

    def apply_palette(self):
        self.form.apply_palette()

    def setSpectra(self, spectra):
        """The voices' spectra (None where invalid), to list the chosen voice's partials."""
        self.form.setSpectra(spectra)

    def setSweep(self, sweep):
        self.form.setSweep(sweep)

    def setFundamental(self, hz):
        """The fundamental (Hz) a fundamental sweep starts from when Fundamental is chosen."""
        self.form.setFundamental(hz)

    def sweep(self):
        """The Sweep the controls describe, or None while they're invalid."""
        return self.form.sweep()

    def popup(self, anchor):
        self._fit_width()
        self.form.validate()
        super().popup(anchor)

    # ── internals ──────────────────────────────────────────────────────────

    def _fit_width(self):
        """Wrap the note at the widest row of controls, which no Change alters (the From
        and To fields stretch to it, piano buttons or not), so the card keeps one width
        whatever the Change or the note says."""
        width = max(max(row.sizeHint().width() for row in self._rows),
                    self.form.fields_width())
        if self.form.note.maximumWidth() != width:
            self.form.note.setFixedWidth(width)

    def _settle(self):
        # Re-layout now, so the card has its new height before it next paints.
        self.form.layout().invalidate()
        self.form.updateGeometry()
        self.layout().invalidate()
        self.layout().activate()

    def _form_changed(self):
        self.btn_play.setEnabled(self.form.sweep() is not None)
        self._settle()
        self.changed.emit()

    def _play(self):
        if self.form.sweep() is not None:
            self.dismiss()
            self.playRequested.emit()
