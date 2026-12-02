"""Chord lists for listening tests: named chords with their own fundamental and timbre."""

from __future__ import annotations

import copy
import itertools
import json
import math
import os
import random
from pathlib import Path

from PySide6.QtCore import (QAbstractAnimation, QObject, QPoint, QRect, QRectF, QStandardPaths,
                            QTimer, QVariantAnimation, Qt, Signal)
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPen
from PySide6.QtWidgets import (QApplication, QComboBox, QFrame, QGraphicsOpacityEffect,
                               QGridLayout,
                               QHBoxLayout, QLabel, QLineEdit, QScrollArea, QSizePolicy,
                               QVBoxLayout, QWidget)

from . import theme
from .audio import PLAY_STYLES
from .model import compute_dissonance_3d, CURVE_MARGIN, interval_value, triad_evaluator
from .music import format_hz, note_text, parse_ratio, RATIO_HELP
from .piano import NoteButton
from .presets import PRESET_NOTES, PRESETS
from .theme import diss_color, draw_icon, mix, mono_font, with_alpha
from .widgets import (Button, crossfade, Field, NoWheelCombo, Popover, rounded, SmoothScroller,
                      Tween)


MAX_NOTES = 3
_ids = itertools.count(1)       # identifies a chord on screen while rows move around


def chord_ratios(chord):
    return [parse_ratio(n) for n in chord["notes"]]


def chord_value(chord, max_ratio, step, surfaces):
    """The chord's dissonance on the analysis's 0-1 scale, or None for a single note.

    The first note plays voice A's part at ratio 1 (its pitch is the fundamental), so
    a two-note chord reads like the curve and a three-note one like the triad surface,
    each computed for the chord's own timbre and fundamental. *surfaces* caches the
    triad evaluators, which take a whole surface to build.
    """
    ratios = chord_ratios(chord)
    if len(ratios) < 2:
        return None
    ref = chord["ref"] * ratios[0]
    rel = [r / ratios[0] for r in ratios[1:]]
    specs = chord["spectra"]
    if len(rel) == 1:
        return interval_value(specs[0], specs[1], ref, rel[0], max_ratio + CURVE_MARGIN)
    key = (json.dumps(specs), round(ref, 9), max_ratio, step)
    if key not in surfaces:
        x, y, z = compute_dissonance_3d(*specs, ref, max_ratio, step)
        surfaces[key] = triad_evaluator(tuple(specs), ref, x, y, z)
    return surfaces[key](*rel)


def _clean_chord(item, position=0):
    """A chord read from disk, or None if it's malformed. *position* stands in for a
    missing "seq" (the chord's place in the user's own order) in older files."""
    try:
        notes = [str(n).strip() for n in item["notes"]]
        if not 1 <= len(notes) <= MAX_NOTES:
            return None
        for n in notes:
            parse_ratio(n)
        ref = float(item["ref"])
        spectra = []
        for s in item["spectra"]:
            freqs = [float(x) for x in s["freq"]]
            amps = [float(x) for x in s["amp"]]
            if not freqs or len(freqs) != len(amps) or min(freqs) <= 0:
                return None
            spectra.append({"freq": freqs, "amp": amps})
        if len(spectra) != len(notes) or not (math.isfinite(ref) and ref > 0):
            return None
        return dict(name=str(item.get("name", "")).strip() or "Chord", notes=notes, ref=ref,
                    timbre=str(item.get("timbre", "")), spectra=spectra,
                    seq=int(item.get("seq", position)))
    except (KeyError, TypeError, ValueError):
        return None


def _saved(chord):
    out = {k: chord[k] for k in ("name", "notes", "ref", "timbre", "spectra")}
    out["seq"] = chord.get("seq", 0)
    return out


class ChordListStore(QObject):
    """The user's chord lists, kept in chord_lists.json in the app's data folder."""

    changed = Signal()
    MAX_NAME = 60
    DEFAULT = "My chords"

    def __init__(self, path=None, parent=None):
        super().__init__(parent)
        if path is None:
            folder = QStandardPaths.writableLocation(QStandardPaths.AppDataLocation)
            path = Path(folder or Path.home()) / "chord_lists.json"
        self.path = Path(path)
        self._lists = {}            # name -> [chord], in the order created
        self.current = None
        self.load_error = None
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            for item in data.get("lists", []):
                name = str(item["name"]).strip()
                if name and name not in self._lists:
                    chords = (_clean_chord(c, k) for k, c in enumerate(item.get("chords", [])))
                    self._lists[name] = [c for c in chords if c is not None]
            if data.get("current") in self._lists:
                self.current = data["current"]
        except FileNotFoundError:
            pass
        except Exception as exc:
            self.load_error = f"Couldn't read saved chord lists ({exc})"
        if not self._lists:
            self._lists[self.DEFAULT] = []
        if self.current is None:
            self.current = next(iter(self._lists))

    def names(self):
        return list(self._lists)

    def chords(self, name=None):
        return copy.deepcopy(self._lists.get(self.current if name is None else name, []))

    def validate_name(self, name, exclude=None):
        """Why *name* can't be used for a list, or None."""
        name = name.strip()
        if not name:
            return "Give the list a name"
        if len(name) > self.MAX_NAME:
            return f"Keep the name under {self.MAX_NAME} characters"
        if name.lower() in {n.lower() for n in self._lists if n != exclude}:
            return f"You already have a list called \u201c{name}\u201d"
        return None

    def unique_name(self, base):
        names = {n.lower() for n in self._lists}
        if base.lower() not in names:
            return base
        k = 2
        while f"{base} {k}".lower() in names:
            k += 1
        return f"{base} {k}"

    def set_chords(self, chords, name=None):
        lists = dict(self._lists)
        lists[self.current if name is None else name] = [_saved(c) for c in chords]
        self._write(lists, self.current)

    def set_current(self, name):
        if name in self._lists and name != self.current:
            self._write(self._lists, name)

    def add_list(self, name, chords=()):
        lists = dict(self._lists)
        lists[name] = [_saved(c) for c in chords]
        self._write(lists, name)

    def rename(self, old, new):
        lists = {(new if n == old else n): c for n, c in self._lists.items()}
        self._write(lists, new if self.current == old else self.current)

    def delete(self, name):
        """Remove list *name*; returns its chords so it can be restored."""
        lists = dict(self._lists)
        chords = lists.pop(name, [])
        if not lists:
            lists[self.DEFAULT if name != self.DEFAULT else f"{self.DEFAULT} 2"] = []
        current = self.current if self.current in lists else next(iter(lists))
        self._write(lists, current)
        return chords

    def _write(self, lists, current):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        payload = {"version": 1, "current": current,
                   "lists": [dict(name=n, chords=c) for n, c in lists.items()]}
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)
        self._lists = lists
        self.current = current
        self.changed.emit()


# ═══════════════════════════════════════════════════════════════════════════
#  Widgets
# ═══════════════════════════════════════════════════════════════════════════

class NamePopover(Popover):
    """Asks for a list name."""

    accepted = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._check = None
        s = self.SHADOW
        col = QVBoxLayout(self)
        col.setContentsMargins(s + 16, s + 13, s + 16, s + 14)
        col.setSpacing(9)
        self.title = QLabel()
        self.title.setObjectName("cardTitle")
        col.addWidget(self.title)
        self.name = QLineEdit()
        self.name.setPlaceholderText("List name")
        self.name.setMaxLength(ChordListStore.MAX_NAME + 10)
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
        self.btn_ok = Button("Create", kind="primary", height=30)
        self.btn_ok.clicked.connect(self._accept)
        row.addWidget(self.btn_ok)
        col.addLayout(row)

    def popup(self, anchor, title, text, action, check):
        """*check(name)* returns why a name can't be used, or None."""
        self._check = check
        self.title.setText(title.upper())
        self.btn_ok.setText(action)
        self.btn_ok.updateGeometry()
        self.name.setText(text)
        self._validate()
        super().popup(anchor)
        self.name.setFocus()
        self.name.selectAll()

    def _validate(self):
        err = self._check(self.name.text()) if self._check else None
        if err and self.name.text().strip():
            self.note.setText(f"<span style='color:{theme.RED}'>{err}</span>")
        else:
            self.note.setText("Lists save automatically as you edit them")
        self.btn_ok.setEnabled(err is None)
        return err is None

    def _accept(self):
        if self._validate():
            self.accepted.emit(self.name.text().strip())
            self.dismiss()

    def keyPressEvent(self, ev):
        if ev.key() in (Qt.Key_Return, Qt.Key_Enter):
            self._accept()
            return
        super().keyPressEvent(ev)


class ChordRow(QWidget):
    """One chord: number, name and details, with play, edit and remove buttons."""

    playRequested = Signal(object, str)
    editRequested = Signal(object)
    deleteRequested = Signal(object)

    H = 58

    def __init__(self, chord, parent):
        super().__init__(parent)
        self.cid = chord["_id"]
        self.chord = chord
        self.number = 1
        self.setToolTip("Dissonance on the same 0\u20131 scale as the curve (two notes) or "
                        "the triad surface (three notes),\nfor this chord's own timbre and "
                        "fundamental and the current MAX RATIO and 3D STEP.")
        self.setFixedHeight(self.H)
        self.setMouseTracking(True)     # to show the hand cursor only over the grip
        self._hover = Tween(self, 0.0, 140, self.update)
        self._playing = Tween(self, 0.0, 240, self.update)
        self._editing = Tween(self, 0.0, 200, self.update)
        self._lift = Tween(self, 0.0, 160, self.update)
        self.top = Tween(self, 0.0, 420, self._place)
        self._press = None          # global press point, until it becomes a drag
        self.dragging = False
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 12, 0)
        lay.setSpacing(6)
        lay.addStretch(1)
        self.play_buttons = []
        for style in PLAY_STYLES:
            btn = Button(style, "ph.play-fill", kind="play", height=30,
                         tooltip=f"Play this chord ({style.lower()})")
            btn.clicked.connect(lambda _=False, s=style: self.playRequested.emit(self.cid, s))
            lay.addWidget(btn, 0, Qt.AlignVCenter)
            self.play_buttons.append(btn)
        lay.addSpacing(4)
        edit = Button(icon="ph.pencil-simple", kind="ghost", height=30,
                      tooltip="Edit this chord  (double-click)")
        edit.clicked.connect(lambda: self.editRequested.emit(self.cid))
        remove = Button(icon="ph.trash", kind="ghost", height=30, tooltip="Remove this chord")
        remove.clicked.connect(lambda: self.deleteRequested.emit(self.cid))
        lay.addWidget(edit, 0, Qt.AlignVCenter)
        lay.addWidget(remove, 0, Qt.AlignVCenter)

    def setChord(self, chord, number):
        self.chord, self.number = chord, number
        self.update()

    def setPlaying(self, on):
        self._playing.to(1.0 if on else 0.0, 160 if on else 600)

    def setEditing(self, on):
        self._editing.to(1.0 if on else 0.0)

    def _place(self):
        self.move(0, round(self.top.value))

    def enterEvent(self, ev):
        self._hover.to(1.0)
        super().enterEvent(ev)

    def leaveEvent(self, ev):
        self._hover.to(0.0, 220)
        super().leaveEvent(ev)

    def mouseDoubleClickEvent(self, ev):
        if ev.button() == Qt.LeftButton:
            self.editRequested.emit(self.cid)

    # Dragging a row by its grip (where the number is) reorders the list; the view moves
    # it and makes room.

    GRIP_W = 44

    def _on_grip(self, ev):
        return ev.position().x() < self.GRIP_W

    def mousePressEvent(self, ev):
        if ev.button() == Qt.LeftButton and self._on_grip(ev):
            self._press = ev.globalPosition().toPoint()
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        pos = ev.globalPosition().toPoint()
        if (self._press is not None and not self.dragging
                and (pos - self._press).manhattanLength() >= QApplication.startDragDistance()):
            self.dragging = True
            self.setCursor(Qt.ClosedHandCursor)
            self._lift.to(1.0)
            self.parentWidget().drag_begin(self, self._press)
        if self.dragging:
            self.parentWidget().drag_move(pos)
        elif self._press is None:
            if self._on_grip(ev):
                self.setCursor(Qt.OpenHandCursor)
            else:
                self.unsetCursor()
        super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev):
        if self.dragging:
            self.dragging = False
            self._lift.to(0.0, 240)
            self.parentWidget().drag_end()
        if self._on_grip(ev):
            self.setCursor(Qt.OpenHandCursor)
        else:
            self.unsetCursor()
        self._press = None
        super().mouseReleaseEvent(ev)

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        h, pl, ed, lift = (self._hover.value, self._playing.value, self._editing.value,
                           self._lift.value)
        path = rounded(r, 10)
        bg = mix(with_alpha(theme.SURFACE, 0.55), QColor(theme.SURFACE), h)
        bg = mix(bg, QColor(theme.PANEL), max(pl * 0.75, lift))
        p.fillPath(path, bg)
        p.setPen(QPen(mix(mix(theme.LINE, theme.BLUE, ed), theme.BORDER, lift), 1.0))
        p.drawPath(path)
        if pl > 0.01:
            p.fillPath(rounded(QRectF(r.left() + 1, r.top() + 14, 3, r.height() - 28), 1.5),
                       with_alpha(theme.BLUE, pl))

        # The number gives way to a grip while the row is hovered, to show it can be dragged.
        number_rect = QRectF(r.left() + 8, r.top(), 32, r.height())
        grip = max(h, lift)
        p.setFont(mono_font(10, bold=True))
        p.setPen(with_alpha(mix(theme.MUTED, theme.BLUE, max(pl, ed)), 1.0 - grip))
        p.drawText(number_rect, Qt.AlignCenter, str(self.number))
        if grip > 0.01:
            draw_icon(p, "ph.dots-six-vertical", with_alpha(theme.SUBTEXT, grip),
                      number_rect, 16)

        left = r.left() + 46
        right = self.play_buttons[0].x() - 14 if self.play_buttons else r.right() - 12
        c = self.chord
        # Dissonance value with a bar, like the ranked results ("…" while it's computed).
        vfont = mono_font(10, bold=True)
        p.setFont(vfont)
        value_rect = QRectF(right - 80, r.top() + 9, 80, 18)
        if "_diss" not in c or c["_diss"] is None:
            p.setPen(QColor(theme.MUTED))
            p.drawText(value_rect, Qt.AlignRight | Qt.AlignTop,
                       "\u2026" if "_diss" not in c else "\u2014")
        else:
            diss = c["_diss"]
            color = diss_color(diss)
            p.setPen(color)
            p.drawText(value_rect, Qt.AlignRight | Qt.AlignTop, f"{diss:.3f}")
            bar = QRectF(right - 62, r.top() + 33, 62, 4)
            p.fillPath(rounded(bar, 2), with_alpha(theme.BORDER, 0.35))
            p.fillPath(rounded(QRectF(bar.left(), bar.top(),
                                      max(4.0, bar.width() * min(max(diss, 0.0), 1.0)), 4),
                               2), color)
        right -= 92
        width = max(10.0, right - left)
        name_font = QFont(self.font())
        name_font.setPixelSize(13)
        name_font.setBold(True)
        p.setFont(name_font)
        p.setPen(QColor(theme.TEXT))
        p.drawText(QRectF(left, r.top() + 9, width, 20), Qt.AlignLeft | Qt.AlignTop,
                   QFontMetricsF(name_font).elidedText(c["name"], Qt.ElideRight, width))
        sub_font = QFont(self.font())
        sub_font.setPixelSize(11)
        p.setFont(sub_font)
        p.setPen(QColor(theme.MUTED))
        sub = (f"{' : '.join(c['notes'])}   \u00b7   {note_text(c['ref'])}  "
               f"{format_hz(c['ref'])} Hz   \u00b7   {c['timbre']}")
        p.drawText(QRectF(left, r.top() + 31, width, 18), Qt.AlignLeft | Qt.AlignTop,
                   QFontMetricsF(sub_font).elidedText(sub, Qt.ElideRight, width))


class ChordListView(QWidget):
    """The chords as rows that slide to their new places when the order changes."""

    playRequested = Signal(object, str)
    editRequested = Signal(object)
    deleteRequested = Signal(object)
    reordered = Signal(list)        # chord ids in their new order, after a drag

    GAP = 6
    EDGE = 36                       # px from the list's edge where a drag scrolls it

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("plain")
        self.rows = {}
        self.order = []
        self.scroll_area = None     # set by the page, for scrolling during a drag
        self._drag = None
        self._autoscroll = QTimer(self)
        self._autoscroll.setInterval(16)
        self._autoscroll.timeout.connect(self._scroll_step)

    @classmethod
    def row_top(cls, index):
        return index * (ChordRow.H + cls.GAP)

    def setChords(self, chords, animate=True):
        ids = {c["_id"] for c in chords}
        self.order = [c["_id"] for c in chords]
        for cid in [k for k in self.rows if k not in ids]:
            self._remove(self.rows.pop(cid), animate)
        for i, chord in enumerate(chords):
            row = self.rows.get(chord["_id"])
            top = self.row_top(i)
            if row is None:
                row = ChordRow(chord, self)
                row.playRequested.connect(self.playRequested)
                row.editRequested.connect(self.editRequested)
                row.deleteRequested.connect(self.deleteRequested)
                row.resize(self.width(), ChordRow.H)
                self.rows[chord["_id"]] = row
                if animate:
                    row.top.set(top + 12)
                    self._fade(row, 0.0, 1.0)
                    row.top.to(top, 320)
                else:
                    row.top.set(top)
                row.show()
            elif animate:
                row.top.to(top, 420)
            else:
                row.top.set(top)
            row.setChord(chord, i + 1)
        self.setMinimumHeight(self.row_top(len(chords)) if chords else 120)
        self.update()

    # ── drag to reorder ────────────────────────────────────────────────────

    def drag_begin(self, row, press):
        if row.cid not in self.order:
            return
        self._drag = dict(row=row, grab=self.mapFromGlobal(press).y() - row.y(),
                          index=self.order.index(row.cid), pos=press)
        row.top.stop()
        row.raise_()
        self._autoscroll.start()

    def drag_move(self, pos):
        d = self._drag
        if d is None:
            return
        d["pos"] = pos
        row = d["row"]
        last = len(self.order) - 1
        y = min(max(self.mapFromGlobal(pos).y() - d["grab"], 0), self.row_top(last))
        row.top.set(y)
        index = min(max(int(round(y / (ChordRow.H + self.GAP))), 0), last)
        if index != d["index"]:
            self.order.remove(row.cid)
            self.order.insert(index, row.cid)
            d["index"] = index
            for i, cid in enumerate(self.order):
                other = self.rows[cid]
                other.number = i + 1
                other.update()
                if other is not row:
                    other.top.to(self.row_top(i), 220)

    def drag_end(self):
        d, self._drag = self._drag, None
        self._autoscroll.stop()
        if d is None:
            return
        d["row"].top.to(self.row_top(d["index"]), 200)
        self.reordered.emit(list(self.order))

    def _scroll_step(self):
        """Scroll while a dragged row is held near the top or bottom of the list."""
        if self._drag is None or self.scroll_area is None:
            return
        port = self.scroll_area.viewport()
        y = port.mapFromGlobal(self._drag["pos"]).y()
        bar = self.scroll_area.verticalScrollBar()
        step = 0
        if y < self.EDGE:
            step = -max(2, (self.EDGE - y) // 3)
        elif y > port.height() - self.EDGE:
            step = max(2, (y - port.height() + self.EDGE) // 3)
        if step and bar.minimum() <= bar.value() + step <= bar.maximum():
            bar.setValue(bar.value() + step)
            self.drag_move(self._drag["pos"])

    def _fade(self, row, start, end, done=None):
        fx = QGraphicsOpacityEffect(row)
        fx.setOpacity(start)
        row.setGraphicsEffect(fx)
        anim = QVariantAnimation(row)
        anim.setDuration(240 if end > start else 160)
        anim.setStartValue(start)
        anim.setEndValue(end)
        anim.valueChanged.connect(lambda v: fx.setOpacity(float(v)))
        # Drop the effect afterwards: it renders the row offscreen on every repaint.
        anim.finished.connect(done or (lambda: row.setGraphicsEffect(None)))
        anim.start(QAbstractAnimation.DeleteWhenStopped)

    def _remove(self, row, animate):
        row.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        if animate:
            self._fade(row, 1.0, 0.0, row.deleteLater)
        else:
            row.deleteLater()

    def setPlaying(self, cid):
        for key, row in self.rows.items():
            row.setPlaying(key == cid)

    def update_rows(self):
        for row in self.rows.values():
            row.update()

    def setEditing(self, cid):
        for key, row in self.rows.items():
            row.setEditing(key == cid)

    def resizeEvent(self, ev):
        for row in self.rows.values():
            row.resize(self.width(), ChordRow.H)
        super().resizeEvent(ev)

    def paintEvent(self, ev):
        if self.rows:
            return
        p = QPainter(self)
        f = QFont(self.font())
        f.setPixelSize(12)
        p.setFont(f)
        p.setPen(QColor(theme.MUTED))
        p.drawText(QRectF(self.rect()).adjusted(16, 36, -16, -16),
                   Qt.AlignHCenter | Qt.AlignTop | Qt.TextWordWrap,
                   "No chords in this list yet \u2014 fill in the fields above and "
                   "press Add chord")


class _Panel(QWidget):
    """Slightly inset rounded area that holds the chord editor."""

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        path = rounded(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 12)
        p.fillPath(path, with_alpha(theme.BASE, 0.45))
        p.setPen(QPen(QColor(theme.LINE), 1.0))
        p.drawPath(path)


class ChordListPage(QWidget):
    """Build, save, shuffle and play lists of named chords."""

    playRequested = Signal(object, object)      # chord, play style (None: the current one)
    pianoRequested = Signal(QRect, float)       # anchor, fundamental
    message = Signal(str, str)                  # status text, colour role
    notify = Signal(str, str, object)           # toast text, kind, (label, action) or None

    HINT = ("Notes are ratios to the fundamental, such as 1.25, 5/4 or 386c, "
            "up to three per chord")

    def __init__(self, store, presets, voices, fundamental, parent=None):
        """*voices()* gives the sidebar spectra, *fundamental()* the sidebar's Hz text."""
        super().__init__(parent)
        self.setObjectName("plain")
        self.store, self.presets = store, presets
        self._voices, self._fundamental = voices, fundamental
        self.chords = []
        self._editing = None        # id of the chord in the editor
        self._keep = None           # (timbre, spectra) of that chord
        self._add_timbre = "voices"
        self._range = None          # (MAX RATIO, 3D STEP) the values are computed for
        self._surfaces = {}
        # Values are computed one chord per tick so a long list never freezes the window.
        self._calc = QTimer(self)
        self._calc.setSingleShot(True)
        self._calc.setInterval(0)
        self._calc.timeout.connect(self._calc_next)

        col = QVBoxLayout(self)
        col.setContentsMargins(0, 6, 0, 0)
        col.setSpacing(10)

        bar = QHBoxLayout()
        bar.setSpacing(6)
        self.list_combo = NoWheelCombo()
        self.list_combo.setToolTip("Switch between your chord lists")
        self.list_combo.activated.connect(self._on_list_chosen)
        self.btn_new = Button("New list", "ph.plus", kind="ghost",
                              tooltip="Start a new, empty chord list")
        self.btn_rename = Button(icon="ph.pencil-simple", kind="ghost", tooltip="Rename this list")
        self.btn_delete = Button(icon="ph.trash", kind="ghost", tooltip="Delete this list")
        self.count = QLabel()
        self.count.setObjectName("hint")
        self.btn_shuffle = Button("Shuffle", "ph.shuffle",
                                  tooltip="Put the chords in a random order")
        self.btn_reset_order = Button("Reset order", "ph.sort-ascending",
                                      tooltip="Put the chords back in your own order, as "
                                              "before shuffling")
        for b in (self.btn_new, self.btn_shuffle, self.btn_reset_order):
            b.setProperty("shrinkable", True)
            b.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        bar.addWidget(self.list_combo, 1)
        for w in (self.btn_new, self.btn_rename, self.btn_delete):
            bar.addWidget(w, 0)
        bar.addStretch(1)
        bar.addWidget(self.count, 0, Qt.AlignVCenter)
        bar.addSpacing(6)
        bar.addWidget(self.btn_reset_order, 0)
        bar.addWidget(self.btn_shuffle, 0)
        col.addLayout(bar)

        self.editor = _Panel()
        ed = QVBoxLayout(self.editor)
        ed.setContentsMargins(12, 10, 12, 10)
        ed.setSpacing(8)
        self.f_name = Field("NAME")
        self.f_notes = Field("NOTES")
        self.f_notes.edit.setPlaceholderText("1, 5/4, 3/2")
        self.f_notes.edit.setToolTip(f"Up to three notes, each {RATIO_HELP}")
        self.f_ref = Field("FUNDAMENTAL Hz", fundamental())
        self.f_ref.edit.ensurePolished()
        self.btn_note = NoteButton(height=self.f_ref.edit.sizeHint().height(),
                                   tooltip="Pick the fundamental on a piano keyboard")
        self.btn_note.setFixedWidth(110)
        timbre_col = QWidget()
        timbre_lay = QVBoxLayout(timbre_col)
        timbre_lay.setContentsMargins(0, 0, 0, 0)
        timbre_lay.setSpacing(4)
        cap = QLabel("TIMBRE")
        cap.setObjectName("fieldLabel")
        self.timbre = NoWheelCombo()
        self.timbre.setToolTip("The spectrum the chord's notes are played with")
        for combo, chars in ((self.timbre, 8), (self.list_combo, 10)):
            combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(chars)
        timbre_lay.addWidget(cap)
        timbre_lay.addWidget(self.timbre)
        self._grid = QGridLayout()
        self._grid.setHorizontalSpacing(8)
        self._grid.setVerticalSpacing(8)
        self._timbre_col = timbre_col
        self._two_rows = None
        self._place_fields(False)
        ed.addLayout(self._grid)
        foot = QHBoxLayout()
        foot.setSpacing(6)
        self.info = QLabel(self.HINT)
        self.info.setObjectName("hint")
        self.info.setTextFormat(Qt.RichText)
        self.info.setMinimumWidth(1)
        foot.addWidget(self.info, 1)
        self.btn_preview = Button("Preview", "ph.play-fill", kind="play",
                                  tooltip="Hear the chord in the fields with the current "
                                          "playback style")
        self.btn_cancel = Button("Cancel", kind="ghost", tooltip="Stop editing without saving")
        self.btn_cancel.hide()
        self.btn_add = Button("Add chord", "ph.plus", kind="primary",
                              tooltip="Add this chord to the list  (Enter)")
        for b in (self.btn_preview, self.btn_cancel, self.btn_add):
            foot.addWidget(b, 0)
        ed.addLayout(foot)
        col.addWidget(self.editor, 0)

        self.list_view = ChordListView()
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.viewport().setAutoFillBackground(False)
        self.scroll.setWidget(self.list_view)
        self.scroll.setMinimumHeight(1)
        self.list_view.scroll_area = self.scroll
        self._scroller = SmoothScroller(self.scroll)
        col.addWidget(self.scroll, 1)

        self.name_pop = NamePopover(self)
        self.name_pop.accepted.connect(lambda name: self._name_action(name))
        self._name_action = None

        self.btn_new.clicked.connect(self._new_list)
        self.btn_rename.clicked.connect(self._rename_list)
        self.btn_delete.clicked.connect(self._delete_list)
        self.btn_shuffle.clicked.connect(self._shuffle)
        self.btn_reset_order.clicked.connect(self._reset_order)
        self.list_view.reordered.connect(self._on_reordered)
        self.btn_note.clicked.connect(self._open_piano)
        self.btn_preview.clicked.connect(self.preview)
        self.btn_cancel.clicked.connect(lambda: self._end_edit(animate=True))
        self.btn_add.clicked.connect(self._submit)
        for field in (self.f_name, self.f_notes, self.f_ref):
            field.edit.returnPressed.connect(self._submit)
        self.f_notes.edit.textChanged.connect(lambda: self.f_notes.setInvalid(False))
        self.f_ref.edit.textChanged.connect(self._update_note_button)
        self.timbre.activated.connect(self._on_timbre_chosen)
        self.list_view.playRequested.connect(self._play_row)
        self.list_view.editRequested.connect(self._start_edit)
        self.list_view.deleteRequested.connect(self._delete_chord)
        presets.changed.connect(self._fill_timbres)

        self._fill_timbres()
        self._fill_lists()
        self._load_current(animate=False)
        self._update_note_button()

    # ── helpers ────────────────────────────────────────────────────────────

    def _place_fields(self, two_rows):
        """One row of fields, or two when the page is narrow."""
        if two_rows == self._two_rows:
            return
        self._two_rows = two_rows
        g = self._grid
        widgets = (self.f_name, self.f_notes, self.f_ref, self.btn_note, self._timbre_col)
        for w in widgets:
            g.removeWidget(w)
        for column in range(5):
            g.setColumnStretch(column, 0)
        if two_rows:
            spots = ((0, 0, 1, 2), (0, 2, 1, 2), (1, 0, 1, 1), (1, 1, 1, 1), (1, 2, 1, 2))
            stretches = (2, 0, 2, 2)
        else:
            spots = ((0, 0, 1, 1), (0, 1, 1, 1), (0, 2, 1, 1), (0, 3, 1, 1), (0, 4, 1, 1))
            stretches = (3, 3, 2, 0, 3)
        for w, spot in zip(widgets, spots):
            align = Qt.AlignBottom if w is self.btn_note else Qt.AlignmentFlag(0)
            g.addWidget(w, *spot, align)
        for column, stretch in enumerate(stretches):
            g.setColumnStretch(column, stretch)

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        w = self.width()
        self._place_fields(w < 760)
        for b in (self.btn_new, self.btn_shuffle, self.btn_reset_order):
            b.setCompact(w < 620)

    def _index(self, cid):
        return next((i for i, c in enumerate(self.chords) if c["_id"] == cid), None)

    # ── order: the user's own (seq) and the one on screen ──────────────────

    def _shuffled(self):
        """Whether the list differs from the user's own order (after a shuffle)."""
        seqs = [c.get("seq", 0) for c in self.chords]
        return seqs != sorted(seqs)

    def _next_seq(self):
        return max((c.get("seq", 0) for c in self.chords), default=-1) + 1

    def _on_reordered(self, ids):
        was_shuffled = self._shuffled()
        by_id = {c["_id"]: c for c in self.chords}
        self.chords = [by_id[cid] for cid in ids if cid in by_id]
        # Dragging an unshuffled list rearranges the user's own order; dragging a
        # shuffled one only changes this shuffle, so Reset order still goes back.
        if not was_shuffled:
            for k, c in enumerate(self.chords):
                c["seq"] = k
        self._commit()

    def _reset_order(self):
        if not self._shuffled():
            return
        self.chords.sort(key=lambda c: c.get("seq", 0))
        self._commit()
        self.scroll.verticalScrollBar().setValue(0)
        self.message.emit("Back to your own order", "GREEN")

    def _say(self, text, error=False):
        self.info.setText(f"<span style='color:{theme.RED}'>{text}</span>" if error else text)

    def _commit(self, animate=True):
        """Save the list and bring the rows up to date."""
        try:
            self.store.set_chords(self.chords)
        except OSError as exc:
            self.notify.emit(f"Couldn't save the chord list: {exc}", "error", None)
        self.list_view.setChords(self.chords, animate=animate)
        self._refresh_counts()
        self._calc.start()

    # ── dissonance values ──────────────────────────────────────────────────

    def setAnalysisRange(self, max_ratio, step):
        """Use the analysis's MAX RATIO and 3D STEP, so values match the rest of the app."""
        if (max_ratio, step) == self._range:
            return
        self._range = (max_ratio, step)
        self._surfaces.clear()
        for c in self.chords:
            c.pop("_diss", None)
        self.list_view.update_rows()
        self._calc.start()

    def _calc_next(self):
        if self._range is None:
            return
        chord = next((c for c in self.chords if "_diss" not in c), None)
        if chord is None:
            return
        try:
            chord["_diss"] = chord_value(chord, *self._range, self._surfaces)
        except Exception:
            chord["_diss"] = None
        self.list_view.update_rows()
        self._calc.start()

    def _refresh_counts(self):
        n = len(self.chords)
        self.count.setText(f"{n} chord{'s' if n != 1 else ''}")
        self.btn_shuffle.setEnabled(n > 1)
        self.btn_reset_order.setEnabled(self._shuffled())
        if self._editing is None:
            self.f_name.edit.setPlaceholderText(f"Chord {n + 1}")

    def _scroll_to(self, cid):
        i = self._index(cid)
        if i is not None:
            top = ChordListView.row_top(i)
            self.scroll.ensureVisible(0, top + ChordRow.H // 2, 0, ChordRow.H // 2 + 8)

    # ── lists ──────────────────────────────────────────────────────────────

    def _fill_lists(self):
        self.list_combo.blockSignals(True)
        self.list_combo.clear()
        self.list_combo.addItems(self.store.names())
        self.list_combo.setCurrentIndex(self.store.names().index(self.store.current))
        self.list_combo.blockSignals(False)

    def _load_current(self, animate=True):
        if self._editing is not None:
            self._end_edit()
        self.chords = [dict(c, _id=next(_ids)) for c in self.store.chords()]

        def change():
            self.list_view.setChords(self.chords, animate=False)
            self.list_view.setPlaying(None)
        if animate:
            crossfade(self.scroll, change, 200)
        else:
            change()
        self.scroll.verticalScrollBar().setValue(0)
        self._refresh_counts()
        self._calc.start()

    def _switch_to(self, name):
        try:
            self.store.set_current(name)
        except OSError as exc:
            self.notify.emit(f"Couldn't switch lists: {exc}", "error", None)
        self._fill_lists()
        self._load_current()

    def _on_list_chosen(self, index):
        name = self.list_combo.itemText(index)
        if name != self.store.current:
            self._switch_to(name)

    def _anchor(self, widget):
        return QRect(widget.mapToGlobal(QPoint(0, 0)), widget.size())

    def _ask_name(self, anchor_widget, title, text, action, check, then):
        self._name_action = then
        self.name_pop.popup(self._anchor(anchor_widget), title, text, action, check)

    def _new_list(self):
        def create(name):
            try:
                self.store.add_list(name)
            except OSError as exc:
                self.notify.emit(f"Couldn't create the list: {exc}", "error", None)
                return
            self._fill_lists()
            self._load_current()
            self.message.emit(f"Started the chord list \u201c{name}\u201d", "GREEN")
        self._ask_name(self.btn_new, "New chord list", self.store.unique_name("Chord list"),
                       "Create", self.store.validate_name, create)

    def _rename_list(self):
        old = self.store.current

        def rename(name):
            if name == old:
                return
            try:
                self.store.rename(old, name)
            except OSError as exc:
                self.notify.emit(f"Couldn't rename the list: {exc}", "error", None)
                return
            self._fill_lists()
            self.message.emit(f"Renamed \u201c{old}\u201d to \u201c{name}\u201d", "GREEN")
        self._ask_name(self.btn_rename, "Rename list", old, "Rename",
                       lambda t: self.store.validate_name(t, exclude=old), rename)

    def _delete_list(self):
        name = self.store.current
        try:
            chords = self.store.delete(name)
        except OSError as exc:
            self.notify.emit(f"Couldn't delete the list: {exc}", "error", None)
            return
        self._fill_lists()
        self._load_current()

        def restore():
            restored = self.store.unique_name(name)
            try:
                self.store.add_list(restored, chords)
            except OSError as exc:
                self.notify.emit(f"Couldn't restore the list: {exc}", "error", None)
                return
            self._fill_lists()
            self._load_current()

        self.message.emit(f"Deleted the chord list \u201c{name}\u201d", "BLUE")
        self.notify.emit(f"Deleted the chord list \u201c{name}\u201d", "info", ("Undo", restore))

    def _shuffle(self):
        if len(self.chords) < 2:
            return
        before = list(self.chords)
        for _ in range(12):     # a shuffle that changes nothing would look broken
            random.shuffle(self.chords)
            if [c["_id"] for c in self.chords] != [c["_id"] for c in before]:
                break
        self._commit()
        self.scroll.verticalScrollBar().setValue(0)
        list_name = self.store.current

        def undo():
            same = {c["_id"] for c in self.chords} == {c["_id"] for c in before}
            if self.store.current == list_name and same:
                self.chords = before
                self._commit()

        self.message.emit(f"Shuffled {len(self.chords)} chords", "GREEN")
        self.notify.emit(f"Shuffled {len(self.chords)} chords", "info", ("Undo", undo))

    # ── the editor ─────────────────────────────────────────────────────────

    def _fill_timbres(self):
        current = self.timbre.currentData()
        combo = self.timbre
        combo.blockSignals(True)
        combo.clear()
        if self._keep is not None:
            combo.addItem(f"{self._keep[0]} (as saved)", "keep")
            combo.setItemData(0, "Keep the spectra this chord was saved with", Qt.ToolTipRole)
            combo.insertSeparator(combo.count())
        combo.addItem("Voices A, B, C", "voices")
        combo.setItemData(combo.count() - 1, "The sidebar voices as they are now: the first "
                          "note uses A, the second B and the third C", Qt.ToolTipRole)
        for name, _, _ in PRESETS:
            combo.addItem(name, f"preset:{name}")
            combo.setItemData(combo.count() - 1, PRESET_NOTES.get(name, ""), Qt.ToolTipRole)
        users = self.presets.names()
        if users:
            combo.insertSeparator(combo.count())
            for name in users:
                combo.addItem(name, f"user:{name}")
        index = combo.findData(current)
        combo.setCurrentIndex(index if index >= 0 else combo.findData("voices"))
        combo.blockSignals(False)
        combo.update()

    def _on_timbre_chosen(self, _index):
        if self._editing is None:
            self._add_timbre = self.timbre.currentData()

    def _timbre_spectra(self, n):
        """(spectra for *n* notes, timbre label, None) or (None, None, reason)."""
        key = self.timbre.currentData()
        if key == "keep" and self._keep is not None:
            label, spectra = self._keep
            spectra = copy.deepcopy(spectra[:n])
            while len(spectra) < n:
                spectra.append(copy.deepcopy(spectra[-1]))
            return spectra, label, None
        if key == "voices":
            specs = list(self._voices())[:n]
            if any(s is None for s in specs):
                return None, None, "One of the sidebar voices has invalid input"
            label = "Voice A" if n == 1 else "Voices " + ", ".join("ABC"[:n])
            return copy.deepcopy(specs), label, None
        kind, name = str(key).split(":", 1)
        if kind == "preset":
            freqs, amps = next((f, a) for p, f, a in PRESETS if p == name)
        else:
            item = self.presets.get(name)
            if item is None:
                return None, None, f"The preset \u201c{name}\u201d no longer exists"
            freqs, amps = item
        spec = {"freq": [float(x) for x in freqs], "amp": [float(x) for x in amps]}
        return [copy.deepcopy(spec) for _ in range(n)], name, None

    def _editor_chord(self):
        """The chord described by the editor, or None after flagging what's wrong."""
        problems = []
        notes = [n.strip() for n in self.f_notes.text().split(",")]
        try:
            for n in notes:
                parse_ratio(n)
            notes_ok = 1 <= len(notes) <= MAX_NOTES
            notes_err = None if notes_ok else "A chord has one to three notes"
        except ValueError:
            notes_err = f"Each note must be {RATIO_HELP}"
        if notes_err:
            problems.append(notes_err)
        self.f_notes.setInvalid(bool(notes_err), notes_err)
        try:
            ref = float(self.f_ref.text())
            ref_err = None if math.isfinite(ref) and ref > 0 else "above 0"
        except ValueError:
            ref_err = "a number"
        if ref_err:
            problems.append(f"The fundamental must be {ref_err} (Hz)")
        self.f_ref.setInvalid(bool(ref_err), problems[-1] if ref_err else None)
        if problems:
            self._say(problems[0], error=True)
            return None
        spectra, label, err = self._timbre_spectra(len(notes))
        if err:
            self._say(err, error=True)
            return None
        self._say(self.HINT)
        name = self.f_name.text().strip() or self.f_name.edit.placeholderText()
        return dict(name=name[:ChordListStore.MAX_NAME], notes=notes, ref=ref, timbre=label,
                    spectra=spectra)

    def preview(self):
        chord = self._editor_chord()
        if chord is not None:
            self.playRequested.emit(chord, None)

    def setFundamental(self, freq):
        self.f_ref.edit.setText(format_hz(freq))

    def _update_note_button(self):
        try:
            f = float(self.f_ref.text())
            ok = math.isfinite(f) and f > 0
        except ValueError:
            ok = False
        self.btn_note.setText(note_text(f) if ok else "Piano")
        if ok:
            self.f_ref.setInvalid(False)

    def fundamental(self):
        try:
            f = float(self.f_ref.text())
        except ValueError:
            return None
        return f if math.isfinite(f) and f > 0 else None

    def _open_piano(self):
        top_left = self.f_ref.mapToGlobal(QPoint(0, 0))
        bottom_right = self.btn_note.mapToGlobal(QPoint(self.btn_note.width() - 1,
                                                        self.btn_note.height() - 1))
        freq = self.fundamental()
        if freq is None:
            try:
                freq = float(self._fundamental())
            except ValueError:
                freq = 261.63
        self.pianoRequested.emit(QRect(top_left, bottom_right), freq)

    def _submit(self):
        chord = self._editor_chord()
        if chord is None:
            return
        if self._editing is not None and self._index(self._editing) is not None:
            chord["_id"] = self._editing
            chord["seq"] = self.chords[self._index(self._editing)].get("seq", 0)
            self.chords[self._index(self._editing)] = chord
            self._end_edit(animate=True)
            self.message.emit(f"Updated \u201c{chord['name']}\u201d", "GREEN")
        else:
            chord["_id"] = next(_ids)
            chord["seq"] = self._next_seq()
            self.chords.append(chord)
            self.f_name.edit.clear()
            self.message.emit(f"Added \u201c{chord['name']}\u201d", "GREEN")
        self._commit()
        self._scroll_to(chord["_id"])
        self.f_name.edit.setFocus()

    def _start_edit(self, cid):
        i = self._index(cid)
        if i is None:
            return
        chord = self.chords[i]

        def change():
            self._editing = cid
            self._keep = (chord["timbre"], copy.deepcopy(chord["spectra"]))
            self.f_name.edit.setText(chord["name"])
            self.f_name.edit.setPlaceholderText(chord["name"])
            self.f_notes.edit.setText(", ".join(chord["notes"]))
            self.f_ref.edit.setText(format_hz(chord["ref"]))
            self._fill_timbres()
            self.timbre.setCurrentIndex(self.timbre.findData("keep"))
            self.btn_add.setText("Save changes")
            self.btn_add.setIconName("ph.check")
            self.btn_add.setToolTip("Save the changes to this chord  (Enter)")
            self.btn_cancel.show()
            self._say(f"Editing \u201c{chord['name']}\u201d \u2014 {self.HINT[0].lower()}"
                      f"{self.HINT[1:]}")
        crossfade(self.editor, change, 180)
        self.list_view.setEditing(cid)
        self._scroll_to(cid)
        self.f_name.edit.setFocus()
        self.f_name.edit.selectAll()

    def _end_edit(self, animate=False):
        def change():
            self._editing = None
            self._keep = None
            self._fill_timbres()
            index = self.timbre.findData(self._add_timbre)
            self.timbre.setCurrentIndex(index if index >= 0 else self.timbre.findData("voices"))
            self.f_name.edit.clear()
            self.btn_add.setText("Add chord")
            self.btn_add.setIconName("ph.plus")
            self.btn_add.setToolTip("Add this chord to the list  (Enter)")
            self.btn_cancel.hide()
            self.f_notes.setInvalid(False)
            self.f_ref.setInvalid(False)
            self._say(self.HINT)
            self._refresh_counts()
        if animate:
            crossfade(self.editor, change, 180)
        else:
            change()
        self.list_view.setEditing(None)

    # ── rows ───────────────────────────────────────────────────────────────

    def _play_row(self, cid, style):
        i = self._index(cid)
        if i is not None:
            self.playRequested.emit(self.chords[i], style)

    def setPlaying(self, cid):
        self.list_view.setPlaying(cid)

    def _delete_chord(self, cid):
        i = self._index(cid)
        if i is None:
            return
        chord = self.chords.pop(i)
        if self._editing == cid:
            self._end_edit(animate=True)
        self._commit()
        list_name = self.store.current

        def undo():
            if self.store.current != list_name:
                if list_name not in self.store.names():
                    return
                self._switch_to(list_name)
            self.chords.insert(min(i, len(self.chords)), chord)
            self._commit()

        self.message.emit(f"Removed \u201c{chord['name']}\u201d", "BLUE")
        self.notify.emit(f"Removed \u201c{chord['name']}\u201d", "info", ("Undo", undo))
