"""Piano keyboard picker for the fundamental."""

from __future__ import annotations

import math
import time

import numpy as np

from PySide6.QtCore import QPointF, QRectF, QSize, QTimer, Qt, Signal
from PySide6.QtGui import (QColor, QCursor, QFont, QFontMetricsF, QLinearGradient, QPainter,
                           QPainterPath, QPen)
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from . import theme
from .music import (DEFAULT_REF, describe_freq, freq_to_midi, midi_to_freq, note_name,
                    PIANO_HIGH, PIANO_LOW)
from .theme import is_dark, mix, with_alpha
from .widgets import Button, Popover, rounded, Tween


def _is_black(midi):
    return midi % 12 in (1, 3, 6, 8, 10)


def _key_path(r, radius):
    """A rectangle with only its bottom corners rounded, like the front of a key."""
    rad = min(radius, r.width() / 2, r.height() / 2)
    path = QPainterPath()
    path.moveTo(r.left(), r.top())
    path.lineTo(r.right(), r.top())
    path.lineTo(r.right(), r.bottom() - rad)
    path.quadTo(r.right(), r.bottom(), r.right() - rad, r.bottom())
    path.lineTo(r.left() + rad, r.bottom())
    path.quadTo(r.left(), r.bottom(), r.left(), r.bottom() - rad)
    path.closeSubpath()
    return path


def _piano_colors():
    """(white key, black key, key bed) for the active theme."""
    if is_dark():
        return QColor("#d5dae6"), QColor("#1b1b27"), QColor("#09090f")
    return QColor("#ffffff"), QColor("#2b2d34"), QColor("#3a3d44")


def draw_mini_piano(p, rect, color):
    p.save()
    pen = QPen(QColor(color), 1.3)
    pen.setJoinStyle(Qt.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)
    p.drawRoundedRect(rect, 2.0, 2.0)
    kw = rect.width() / 3
    bw = kw * 0.62
    for i in (1, 2):
        x = rect.left() + kw * i
        p.drawLine(QPointF(x, rect.top() + rect.height() * 0.58), QPointF(x, rect.bottom()))
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(color))
    for i in (1, 2):
        x = rect.left() + kw * i
        p.drawRoundedRect(QRectF(x - bw / 2, rect.top(), bw, rect.height() * 0.6), 0.8, 0.8)
    p.restore()


class NoteButton(Button):
    """The fundamental as a note name; opens the piano picker."""

    def __init__(self, tooltip=None, height=32, parent=None):
        super().__init__("C4", tooltip=tooltip, height=height, parent=parent)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._open = Tween(self, 0.0, 220, self.update)

    def sizeHint(self):
        fm = QFontMetricsF(self._font())
        return QSize(int(math.ceil(fm.horizontalAdvance(self.text()))) + 70, self._h)

    def setOpen(self, on):
        self._open.to(1.0 if on else 0.0)

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        bg, border, fg = self._colors()
        o = self._open.value
        path = rounded(r, 8)
        p.fillPath(path, bg)
        p.setPen(QPen(mix(border or QColor(theme.PANEL), theme.BLUE, o), 1.0 + 0.2 * o))
        p.drawPath(path)
        if self.hasFocus():
            p.setPen(QPen(with_alpha(theme.BLUE, 0.8), 1.4))
            p.drawPath(rounded(r.adjusted(1.5, 1.5, -1.5, -1.5), 7))
        font = self._font()
        text = self.text()
        tw = QFontMetricsF(font).horizontalAdvance(text)
        x = r.adjusted(0, 0, -22, 0).center().x() - (tw + 23) / 2
        draw_mini_piano(p, QRectF(x, r.center().y() - 6, 15, 12), mix(fg, theme.BLUE, o))
        p.setFont(font)
        p.setPen(fg)
        p.drawText(QRectF(x + 23, r.top(), tw + 2, r.height()), Qt.AlignVCenter | Qt.AlignLeft,
                   text)
        caret = QPen(mix(theme.MUTED, theme.BLUE, max(0.6 * self._hover.value, o)), 1.6)
        caret.setCapStyle(Qt.RoundCap)
        caret.setJoinStyle(Qt.RoundJoin)
        p.setPen(caret)
        p.translate(r.right() - 15, r.center().y())
        p.rotate(180.0 * o)
        p.drawPolyline([QPointF(-3.5, -1.75), QPointF(0, 1.75), QPointF(3.5, -1.75)])


class RollingText(QWidget):
    """Large text that rolls up or down to a new value."""

    def __init__(self, pixel_size=28, widest="C\u266f-1", parent=None):
        super().__init__(parent)
        self._font = QFont()
        self._font.setFamilies(["Segoe UI Variable Display", "Segoe UI", "Inter"])
        self._font.setPixelSize(pixel_size)
        self._font.setWeight(QFont.Bold)
        fm = QFontMetricsF(self._font)
        self.setFixedSize(int(math.ceil(fm.horizontalAdvance(widest))) + 6,
                          int(math.ceil(fm.height())) + 2)
        self._old = self._new = ""
        self._dir = 1
        self._t = Tween(self, 1.0, 280, self.update)

    def text(self):
        return self._new

    def setText(self, text, direction=0):
        if text == self._new:
            return
        self._old, self._new = self._new, text
        if direction and self.isVisible():
            self._dir = 1 if direction > 0 else -1
            self._t.set(0.0)
            self._t.to(1.0)
        else:
            self._t.set(1.0)
        self.update()

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.TextAntialiasing, True)
        p.setFont(self._font)
        p.setPen(QColor(theme.TEXT))
        r = QRectF(self.rect())
        t = self._t.value
        shift = r.height() * 0.6
        align = Qt.AlignLeft | Qt.AlignVCenter
        if t < 1.0 and self._old:
            p.setOpacity(1.0 - t)
            p.drawText(r.translated(0, -self._dir * shift * t), align, self._old)
        p.setOpacity(t)
        p.drawText(r.translated(0, self._dir * shift * (1.0 - t)), align, self._new)


class PianoKeyboard(QWidget):
    """The 88 keys of a piano, scrolling horizontally."""

    notePressed = Signal(int)
    hovered = Signal(int)          # MIDI note under the mouse, or -1
    viewChanged = Signal()

    WHITE_W = 26.0
    RAIL = 9.0                     # felt strip above the keys that carries the selection marker
    BLACK_SHIFT = {1: -0.07, 3: 0.07, 6: -0.09, 8: 0.0, 10: 0.09}
    # (rise, fall) time constants in seconds for hover, press and selection.
    TAUS = ((0.045, 0.2), (0.018, 0.14), (0.07, 0.16))

    def __init__(self, visible_whites=24, height=132, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedSize(int(visible_whites * self.WHITE_W), height)
        W = self.WHITE_W
        self.whites, self.blacks, self.geom = [], [], {}
        for m in range(PIANO_LOW, PIANO_HIGH + 1):
            if not _is_black(m):
                self.geom[m] = (len(self.whites) * W, W)
                self.whites.append(m)
        bw = W * 0.6
        for m in range(PIANO_LOW, PIANO_HIGH + 1):
            if _is_black(m):
                edge = self.geom[m + 1][0]
                self.geom[m] = (edge - bw / 2 + self.BLACK_SHIFT[m % 12] * W, bw)
                self.blacks.append(m)
        self.content_width = len(self.whites) * W
        self.selected = None
        self._hover = None
        self._pressed = None
        self._levels = {}            # midi -> [hover, press, selection], as drawn
        self._targets = {}           # midi -> the same three, as aimed for
        self._goal = 0.0
        self._scroll = Tween(self, 0.0, 380, self._on_view)
        self._mark = Tween(self, 60.0, 300, self._on_view)
        self._clock = QTimer(self)
        self._clock.setTimerType(Qt.PreciseTimer)
        self._clock.setInterval(15)
        self._clock.timeout.connect(self._tick)
        self._last = 0.0

    # ── geometry and scrolling ─────────────────────────────────────────────

    def max_scroll(self):
        return max(0.0, self.content_width - self.width())

    def offset(self):
        return self._scroll.value

    def marker(self):
        """Centre and width (content px) of the selection marker, between keys if detuned."""
        mf = float(np.clip(self._mark.value, PIANO_LOW, PIANO_HIGH))
        m0 = min(int(math.floor(mf)), PIANO_HIGH - 1)
        t = mf - m0
        (x0, w0), (x1, w1) = self.geom[m0], self.geom[m0 + 1]
        return (x0 + w0 / 2) * (1 - t) + (x1 + w1 / 2) * t, w0 * (1 - t) + w1 * t

    def visible_range(self):
        """The first and last white keys wholly in view."""
        W, off = self.WHITE_W, self._scroll.value
        last = len(self.whites) - 1
        i0 = int(np.clip(math.ceil(off / W - 1e-6), 0, last))
        i1 = int(np.clip(math.floor((off + self.width()) / W + 1e-6) - 1, 0, last))
        return self.whites[i0], self.whites[i1]

    def scroll_to(self, x, animate=True, ms=380):
        x = float(np.clip(x, 0.0, self.max_scroll()))
        self._goal = x
        if animate:
            self._scroll.to(x, ms)
        else:
            self._scroll.set(x)

    def scroll_by(self, dx, ms=380):
        base = self._goal if self._scroll.running() else self._scroll.value
        self.scroll_to(base + dx, ms=ms)

    def center_on(self, midi, animate=True):
        x, w = self.geom[midi]
        self.scroll_to(x + w / 2 - self.width() / 2, animate)

    def ensure_visible(self, midi, margin=1.5):
        x, w = self.geom[midi]
        pad = margin * self.WHITE_W
        if x - pad < self._goal:
            self.scroll_to(x - pad)
        elif x + w + pad > self._goal + self.width():
            self.scroll_to(x + w + pad - self.width())

    def _on_view(self):
        if self.underMouse():
            self._set_hover(self._key_at(QPointF(self.mapFromGlobal(QCursor.pos()))))
        self.update()
        self.viewChanged.emit()

    # ── selection and per-key animation ────────────────────────────────────

    def setPitch(self, midi_float, animate=True):
        """Select the key nearest *midi_float*; the marker sits at the exact pitch."""
        n = int(round(midi_float))
        sel = n if PIANO_LOW <= n <= PIANO_HIGH else None
        if sel != self.selected:
            if self.selected is not None:
                self._set(self.selected, 2, 0.0, animate)
            if sel is not None:
                self._set(sel, 2, 1.0, animate)
            self.selected = sel
        target = float(np.clip(midi_float, PIANO_LOW, PIANO_HIGH))
        if animate:
            self._mark.to(target)
        else:
            self._mark.set(target)

    def flash(self, midi):
        """Press and release a key, for notes chosen from the computer keyboard."""
        self._set(midi, 1, 1.0)
        QTimer.singleShot(110, lambda: self._pressed != midi and self._set(midi, 1, 0.0))

    def release(self):
        if self._pressed is not None:
            self._set(self._pressed, 1, 0.0)
            self._pressed = None
        self._set_hover(None)

    def _set(self, midi, k, value, animate=True):
        cur = self._levels.setdefault(midi, [0.0, 0.0, 0.0])
        self._targets.setdefault(midi, [0.0, 0.0, 0.0])[k] = value
        if not animate:
            cur[k] = value
            self.update()
        elif not self._clock.isActive():
            self._last = time.perf_counter()
            self._clock.start()

    def _tick(self):
        now = time.perf_counter()
        dt = min(0.05, now - self._last)
        self._last = now
        busy = False
        for m in list(self._levels):
            cur, tgt = self._levels[m], self._targets[m]
            for k in range(3):
                c, t = cur[k], tgt[k]
                if c == t:
                    continue
                rise, fall = self.TAUS[k]
                c += (t - c) * (1.0 - math.exp(-dt / (rise if t > c else fall)))
                if abs(t - c) < 0.003:
                    c = t
                else:
                    busy = True
                cur[k] = c
            if not any(cur) and not any(tgt):
                del self._levels[m], self._targets[m]
        self.update()
        if not busy:
            self._clock.stop()

    def _lv(self, midi):
        return self._levels.get(midi, (0.0, 0.0, 0.0))

    # ── mouse ──────────────────────────────────────────────────────────────

    def _white_h(self):
        return self.height() - self.RAIL - 1.0

    def _black_h(self):
        return self._white_h() * 0.62

    def _key_at(self, pos):
        if not (0 <= pos.x() < self.width() and 0 <= pos.y() <= self.height()):
            return None
        x = pos.x() + self._scroll.value
        if pos.y() <= self.RAIL + self._black_h():
            for m in self.blacks:
                bx, bw = self.geom[m]
                if bx <= x < bx + bw:
                    return m
        i = int(x // self.WHITE_W)
        return self.whites[i] if 0 <= i < len(self.whites) else None

    def _set_hover(self, midi):
        if midi == self._hover:
            return
        if self._hover is not None:
            self._set(self._hover, 0, 0.0)
        self._hover = midi
        if midi is not None:
            self._set(midi, 0, 1.0)
        self.hovered.emit(-1 if midi is None else midi)

    def mousePressEvent(self, ev):
        if ev.button() != Qt.LeftButton:
            return
        m = self._key_at(ev.position())
        if m is not None:
            self._pressed = m
            self._set(m, 1, 1.0)
            self.notePressed.emit(m)

    def mouseMoveEvent(self, ev):
        m = self._key_at(ev.position())
        self._set_hover(m)
        if self._pressed is not None and m is not None and m != self._pressed:
            self._set(self._pressed, 1, 0.0)
            self._pressed = m
            self._set(m, 1, 1.0)
            self.notePressed.emit(m)

    def mouseReleaseEvent(self, ev):
        if ev.button() == Qt.LeftButton and self._pressed is not None:
            self._set(self._pressed, 1, 0.0)
            self._pressed = None

    def leaveEvent(self, ev):
        self._set_hover(None)
        super().leaveEvent(ev)

    def wheelEvent(self, ev):
        px = ev.pixelDelta()
        if not px.isNull():
            d = px.x() if abs(px.x()) > abs(px.y()) else px.y()
            self.scroll_to(self._scroll.value - d, animate=False)
        else:
            a = ev.angleDelta()
            d = a.x() if abs(a.x()) > abs(a.y()) else a.y()
            self.scroll_by(-d / 120.0 * 3 * self.WHITE_W, ms=260)
        ev.accept()

    # ── painting ───────────────────────────────────────────────────────────

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        W, off = self.WHITE_W, self._scroll.value
        w, h = self.width(), self.height()
        top, wh, bh = self.RAIL, self._white_h(), self._black_h()
        white, black, bed = _piano_colors()
        accent = QColor(theme.BLUE)
        dark = is_dark()
        p.setClipPath(rounded(QRectF(0, 0, w, h), 8))
        p.fillRect(QRectF(0, 0, w, h), bed)

        font = QFont(self.font())
        font.setPixelSize(9)
        font.setWeight(QFont.DemiBold)
        p.setFont(font)
        idle_label = QColor("#8b90a0")
        sel_label = QColor(theme.BASE) if dark else QColor("#ffffff")
        sel_mix = 0.7 if dark else 0.85

        i0 = max(0, int(off // W))
        i1 = min(len(self.whites) - 1, int((off + w) // W))
        for i in range(i0, i1 + 1):
            m = self.whites[i]
            hov, prs, sel = self._lv(m)
            r = QRectF(i * W - off + 0.5, top, W - 1.0, wh)
            col = mix(white, accent, sel * sel_mix)
            col = mix(col, accent, 0.18 * hov * (1.0 - sel))
            col = mix(col, "#000000", 0.10 * prs)
            path = _key_path(r, 4.0)
            grad = QLinearGradient(0, top, 0, top + wh)
            grad.setColorAt(0.0, mix(col, "#000000", 0.16 + 0.08 * prs))
            grad.setColorAt(0.12, col)
            grad.setColorAt(1.0, col)
            p.fillPath(path, grad)
            lip = 6.0 - 4.0 * prs
            p.save()
            p.setClipPath(path, Qt.IntersectClip)
            p.fillRect(QRectF(r.left(), r.bottom() - lip, r.width(), lip),
                       mix(col, "#000000", 0.14))
            p.restore()
            alpha = 1.0 if m % 12 == 0 else max(sel, hov)
            if alpha > 0.01:
                lc = mix(idle_label, sel_label, sel)
                lc.setAlphaF(lc.alphaF() * alpha)
                p.setPen(lc)
                p.drawText(QRectF(r.left(), r.bottom() - lip - 16, r.width(), 13),
                           Qt.AlignCenter, note_name(m))

        for m in self.blacks:
            bx, bw = self.geom[m]
            x = bx - off
            if x + bw < -3 or x > w + 3:
                continue
            hov, prs, sel = self._lv(m)
            r = QRectF(x, top, bw, bh)
            p.fillPath(_key_path(r.adjusted(0.5, 0, 2.5, 2.5 - 1.5 * prs), 3.5),
                       QColor(0, 0, 0, 70 if dark else 55))
            col = mix(black, accent, sel * (0.85 if dark else 0.9))
            col = mix(col, accent, 0.35 * hov * (1.0 - sel))
            p.fillPath(_key_path(r, 3.0), col)
            face = r.adjusted(1.6, 0, -1.6, -(7.0 - 4.5 * prs))
            grad = QLinearGradient(0, face.top(), 0, face.bottom())
            grad.setColorAt(0.0, mix(col, "#ffffff", 0.04))
            grad.setColorAt(1.0, mix(col, "#ffffff", 0.16 - 0.06 * prs))
            p.fillPath(_key_path(face, 2.5), grad)

        shade = QLinearGradient(0, top, 0, top + 10)
        shade.setColorAt(0.0, QColor(0, 0, 0, 90))
        shade.setColorAt(1.0, QColor(0, 0, 0, 0))
        p.fillRect(QRectF(0, top, w, 10), shade)
        p.fillRect(QRectF(0, 0, w, top), bed)

        if self.selected is not None:
            cx, kw = self.marker()
            mw = max(8.0, kw * 0.7)
            pill = QRectF(cx - off - mw / 2, top / 2 - 1.75, mw, 3.5)
            for grow, a in ((4.0, 0.12), (2.0, 0.24)):
                p.fillPath(rounded(pill.adjusted(-grow, -grow / 2, grow, grow / 2),
                                   1.75 + grow / 2), with_alpha(accent, a))
            p.fillPath(rounded(pill, 1.75), accent)

        for amount, x0, x1 in ((off, 0.0, 26.0), (self.max_scroll() - off, w, w - 26.0)):
            a = min(1.0, amount / (2 * W)) * (0.45 if dark else 0.3)
            if a > 0.005:
                g = QLinearGradient(x0, 0, x1, 0)
                g.setColorAt(0.0, QColor(0, 0, 0, int(255 * a)))
                g.setColorAt(1.0, QColor(0, 0, 0, 0))
                p.fillRect(QRectF(min(x0, x1), 0, 26.0, h), g)


class PianoOverview(QWidget):
    """The whole keyboard in miniature, with the visible range highlighted."""

    def __init__(self, keyboard, parent=None):
        super().__init__(parent)
        self.kb = keyboard
        self.setFixedSize(keyboard.width(), 18)
        self.setCursor(Qt.PointingHandCursor)
        self._hover = Tween(self, 0.0, 160, self.update)
        self._grab = None
        keyboard.viewChanged.connect(self.update)

    def _scale(self):
        return self.width() / self.kb.content_width

    def enterEvent(self, ev):
        self._hover.to(1.0)
        super().enterEvent(ev)

    def leaveEvent(self, ev):
        self._hover.to(0.0, 240)
        super().leaveEvent(ev)

    def mousePressEvent(self, ev):
        if ev.button() != Qt.LeftButton:
            return
        s, x = self._scale(), ev.position().x()
        left, span = self.kb.offset() * s, self.kb.width() * s
        if left <= x <= left + span:
            self._grab = x - left
        else:
            self._grab = span / 2
            self.kb.scroll_to(x / s - self.kb.width() / 2)

    def mouseMoveEvent(self, ev):
        if self._grab is not None and ev.buttons() & Qt.LeftButton:
            self.kb.scroll_to((ev.position().x() - self._grab) / self._scale(), ms=90)

    def mouseReleaseEvent(self, ev):
        self._grab = None

    def wheelEvent(self, ev):
        self.kb.wheelEvent(ev)

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        s, h = self._scale(), float(self.height())
        white, black, bed = _piano_colors()
        p.setClipPath(rounded(QRectF(self.rect()), 5))
        p.fillRect(self.rect(), bed)
        W = self.kb.WHITE_W * s
        wcol = mix(white, bed, 0.3)
        for i in range(len(self.kb.whites)):
            p.fillRect(QRectF(i * W + 0.5, 0, W - 1.0, h), wcol)
        for m in self.kb.blacks:
            bx, bw = self.kb.geom[m]
            p.fillRect(QRectF(bx * s, 0, bw * s, h * 0.6), black)
        hv = self._hover.value
        win = QRectF(self.kb.offset() * s, 0.5, self.kb.width() * s, h - 1.0)
        p.fillPath(rounded(win, 4), with_alpha(theme.BLUE, 0.22 + 0.12 * hv))
        p.setPen(QPen(with_alpha(theme.BLUE, 0.75 + 0.25 * hv), 1.4))
        p.drawPath(rounded(win.adjusted(0.7, 0.2, -0.7, -0.2), 4))
        if self.kb.selected is not None:
            cx, _ = self.kb.marker()
            p.setPen(QPen(bed, 1.0))
            p.setBrush(QColor(theme.BLUE))
            p.drawRoundedRect(QRectF(cx * s - 2.0, 2.0, 4.0, h - 4.0), 2.0, 2.0)


class PianoPopup(Popover):
    """Floating keyboard for picking the fundamental. With *selection_only* it only picks a
    note: no play button, and Space doesn't ask to play."""

    noteChosen = Signal(float)     # Hz
    playRequested = Signal()

    CAPTION = "FUNDAMENTAL  \u00b7  VOICE A"
    PLAY_TIP = "Play voice A at this fundamental  (Space)"

    def __init__(self, parent=None, *, selection_only=False):
        super().__init__(parent)
        self.selection_only = selection_only
        self._freq = DEFAULT_REF
        self._hz = Tween(self, math.log2(self._freq), 320, self._show_hz)

        self.keyboard = PianoKeyboard()
        self.overview = PianoOverview(self.keyboard)

        s = self.SHADOW
        col = QVBoxLayout(self)
        col.setContentsMargins(s + 16, s + 12, s + 16, s + 12)
        col.setSpacing(10)

        head = QHBoxLayout()
        head.setSpacing(12)
        self.note_label = RollingText()
        head.addWidget(self.note_label, 0, Qt.AlignVCenter)
        info = QVBoxLayout()
        info.setSpacing(1)
        self.caption = QLabel(self.CAPTION)
        self.caption.setObjectName("cardTitle")
        self.hz_label = QLabel()
        self.hz_label.setObjectName("pianoHz")
        self.sub_label = QLabel()
        self.sub_label.setObjectName("hint")
        self.sub_label.setTextFormat(Qt.RichText)
        for label in (self.caption, self.hz_label, self.sub_label):
            info.addWidget(label)
        head.addLayout(info)
        head.addStretch(1)

        self.btn_prev = Button(icon="ph.caret-left", kind="ghost", height=30,
                               tooltip="Lower notes")
        self.btn_next = Button(icon="ph.caret-right", kind="ghost", height=30,
                               tooltip="Higher notes")
        self.range_label = QLabel()
        self.range_label.setObjectName("hint")
        self.range_label.setAlignment(Qt.AlignCenter)
        self.range_label.setFixedWidth(66)
        self.btn_play = Button(icon="ph.play-fill", kind="play", height=30,
                               tooltip=self.PLAY_TIP)
        self.btn_close = Button(icon="ph.x", kind="ghost", height=30, tooltip="Close  (Esc)")
        sep = QFrame()
        sep.setObjectName("vsep")
        sep.setFixedSize(1, 22)
        for widget in (self.btn_prev, self.range_label, self.btn_next):
            head.addWidget(widget, 0, Qt.AlignVCenter)
        if selection_only:
            sep.hide()
            self.btn_play.hide()
        else:
            head.addSpacing(4)
            head.addWidget(sep, 0, Qt.AlignVCenter)
            head.addSpacing(4)
            head.addWidget(self.btn_play, 0, Qt.AlignVCenter)
        head.addWidget(self.btn_close, 0, Qt.AlignVCenter)
        col.addLayout(head)
        col.addWidget(self.overview)
        col.addWidget(self.keyboard)

        foot = QHBoxLayout()
        foot.setSpacing(12)
        action = "choose the note" if selection_only else "set the fundamental"
        hint = QLabel(f"Click a key to {action}  \u00b7  drag across keys to glide"
                      "  \u00b7  \u2190 \u2192 semitone  \u00b7  \u2191 \u2193 octave")
        hint.setObjectName("hint")
        # The keyboard sets the width; the hint mustn't stretch the popup.
        hint.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        hint.setMinimumWidth(1)
        self.hover_label = QLabel()
        self.hover_label.setObjectName("pianoHover")
        self.hover_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        foot.addWidget(hint, 1)
        foot.addWidget(self.hover_label, 0)
        col.addLayout(foot)

        octave = 7 * PianoKeyboard.WHITE_W
        self.btn_prev.clicked.connect(lambda: self.keyboard.scroll_by(-octave))
        self.btn_next.clicked.connect(lambda: self.keyboard.scroll_by(octave))
        self.btn_play.clicked.connect(self.playRequested.emit)
        self.btn_close.clicked.connect(self.dismiss)
        self.keyboard.notePressed.connect(self._choose)
        self.keyboard.hovered.connect(self._on_hover)
        self.keyboard.viewChanged.connect(self._on_view)
        self.setFrequency(self._freq, animate=False)

    # ── opening and closing ────────────────────────────────────────────────

    def popup(self, anchor, freq, caption=CAPTION, play_tip=PLAY_TIP):
        self.caption.setText(caption)
        self.btn_play.setToolTip(play_tip)
        self.setFrequency(freq, animate=False)
        n = int(np.clip(round(freq_to_midi(freq)), PIANO_LOW, PIANO_HIGH))
        self.keyboard.center_on(n, animate=False)
        super().popup(anchor)

    def hideEvent(self, ev):
        self.keyboard.release()
        super().hideEvent(ev)

    # ── state ──────────────────────────────────────────────────────────────

    def setFrequency(self, freq, animate=True):
        old, self._freq = self._freq, float(freq)
        self.keyboard.setPitch(freq_to_midi(self._freq), animate)
        n, name, cents = describe_freq(self._freq)
        rising = (self._freq > old) - (self._freq < old)
        self.note_label.setText(name, rising if animate else 0)
        parts = []
        if round(cents) != 0:
            parts.append(f"<span style='color:{theme.YELLOW}'>{cents:+.0f}\u00a2</span>")
        if PIANO_LOW <= n <= PIANO_HIGH:
            nick = {60: "middle C", 69: "concert A"}.get(n)
            if nick:
                parts.append(nick)
            parts.append(f"key {n - PIANO_LOW + 1} of 88")
        else:
            parts.append("beyond the piano's range")
        self.sub_label.setText("  \u00b7  ".join(parts))
        if animate:
            self._hz.to(math.log2(self._freq), 320)
        else:
            self._hz.set(math.log2(self._freq))

    def _show_hz(self):
        self.hz_label.setText(f"{2.0 ** self._hz.value:.2f} Hz")

    def _choose(self, midi, from_keys=False):
        midi = int(np.clip(midi, PIANO_LOW, PIANO_HIGH))
        if from_keys:
            self.keyboard.flash(midi)
            self.keyboard.ensure_visible(midi)
        freq = midi_to_freq(midi)
        self.setFrequency(freq)
        self.noteChosen.emit(freq)

    def _step(self, semis):
        mf = freq_to_midi(self._freq)
        if abs(semis) == 1 and abs(mf - round(mf)) > 0.005:
            # Detuned: the first step lands on the neighbouring key in that direction.
            target = math.floor(mf) if semis < 0 else math.ceil(mf)
        else:
            target = int(round(mf)) + semis
        self._choose(target, from_keys=True)

    def _on_hover(self, midi):
        self.hover_label.setText("" if midi < 0 else
                                 f"{note_name(midi)}  \u00b7  {midi_to_freq(midi):.2f} Hz")

    def _on_view(self):
        lo, hi = self.keyboard.visible_range()
        self.range_label.setText(f"{note_name(lo)} \u2013 {note_name(hi)}")

    # ── input ──────────────────────────────────────────────────────────────

    def keyPressEvent(self, ev):
        key = ev.key()
        if key in (Qt.Key_Return, Qt.Key_Enter):
            self.dismiss()
            return
        if key == Qt.Key_Space:
            if not (ev.isAutoRepeat() or self.selection_only):
                self.playRequested.emit()
            return
        step = {Qt.Key_Left: -1, Qt.Key_Right: 1, Qt.Key_Down: -12, Qt.Key_Up: 12}.get(key)
        if step:
            self._step(step)
            return
        super().keyPressEvent(ev)
