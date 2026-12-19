"""Animated, custom-painted controls shared across the app."""

from __future__ import annotations

import math

import numpy as np

from PySide6.QtCore import (QAbstractAnimation, QEasingCurve, QEvent, QObject, QPoint,
                            QPointF, QRect, QRectF, QSize, QTimer, QVariantAnimation, Qt,
                            Signal)
from PySide6.QtGui import (QColor, QCursor, QFont, QFontMetricsF, QLinearGradient, QPainter,
                           QPainterPath, QPen, QPixmap)
from PySide6.QtWidgets import (QAbstractButton, QAbstractItemView, QApplication, QComboBox,
                               QFrame, QGraphicsOpacityEffect, QHBoxLayout, QLabel,
                               QLineEdit, QSizePolicy, QSplitter, QSplitterHandle, QStyle,
                               QStyleOptionViewItem, QStyledItemDelegate, QVBoxLayout, QWidget)

from . import theme
from .theme import diss_color, draw_icon, GLYPHS, icon_pixmap, is_dark, mix, with_alpha


class Tween:
    """One eased float that can be retargeted mid-flight without a jump."""

    def __init__(self, owner, value=0.0, ms=160, on_change=None,
                 curve=QEasingCurve.OutCubic):
        self.value = float(value)
        self._cb = on_change
        self._anim = QVariantAnimation(owner)
        self._anim.setDuration(ms)
        self._anim.setEasingCurve(curve)
        self._anim.valueChanged.connect(self._step)

    def _step(self, v):
        self.value = float(v)
        if self._cb is not None:
            self._cb()

    def to(self, target, ms=None):
        self._anim.stop()
        if ms is not None:
            self._anim.setDuration(ms)
        if abs(float(target) - self.value) < 1e-9:
            self._step(target)
            return
        # Re-keying a stopped animation emits stale in-between values; only start() should.
        self._anim.blockSignals(True)
        self._anim.setStartValue(self.value)
        self._anim.setEndValue(float(target))
        self._anim.blockSignals(False)
        self._anim.start()

    def set(self, value):
        self._anim.stop()
        self._step(value)

    def stop(self):
        self._anim.stop()

    def running(self):
        return self._anim.state() == QAbstractAnimation.Running


def rounded(rect, radius):
    path = QPainterPath()
    path.addRoundedRect(rect, radius, radius)
    return path


def draw_shadow(p, rect, radius, spread, drop, strength):
    """Soft drop shadow under a rounded card: *spread* px wide, *drop* px down."""
    for k in range(spread, 0, -2):
        p.fillPath(rounded(rect.adjusted(-k, -k + drop, k, k + drop), radius + k),
                   QColor(0, 0, 0, int(strength * (1 - k / spread) ** 2)))


class Button(QAbstractButton):
    """Rounded button whose colours ease between idle, hover and pressed states.

    kind: 'default', 'primary', 'ghost', 'danger' or 'play'.
    """

    def __init__(self, text="", icon=None, kind="default", tooltip=None, height=32,
                 parent=None):
        super().__init__(parent)
        self._hint = None
        self._reserve = ()
        self.setText(text)
        self.kind = kind
        self._icon = icon
        self._h = height
        self._hover = Tween(self, 0.0, 140, self.update)
        self._down = Tween(self, 0.0, 90, self.update)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.TabFocus)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        if tooltip:
            self.setToolTip(tooltip)

    def setIconName(self, name):
        self._icon = name
        self.updateGeometry()
        self.update()

    def reserveTexts(self, *texts):
        """Size the button for the widest of these labels, so swapping them never moves
        its neighbours."""
        self._reserve = texts
        self._hint = None
        self.updateGeometry()

    def widthFor(self, compact):
        """Width in its icon-only or labelled form, whatever form it is in now."""
        label = self.property("fullText") if self.property("fullText") is not None \
            else self.text()
        if compact or not label:
            return self._h
        fm = QFontMetricsF(self._font())
        w = max(fm.horizontalAdvance(t) for t in (label,) + tuple(self._reserve))
        return int(math.ceil(w + 28 + (22 if self._icon else 0)))

    def setCompact(self, compact):
        """Icon only, keeping the label in the tooltip (unless the "compactTip" property
        is False); for tight layouts."""
        if not self._icon or compact == (self.property("fullText") is not None):
            return
        if compact:
            self.setProperty("fullText", self.text())
            self.setProperty("fullTip", self.toolTip())
            if self.property("compactTip") is not False:
                self.setToolTip(self.toolTip() or self.text())
            self.setText("")
        else:
            self.setText(self.property("fullText"))
            self.setToolTip(self.property("fullTip"))
            self.setProperty("fullText", None)
        self.updateGeometry()
        self.update()

    def sizeHint(self):
        # Cached: layouts ask often (on every text change near the button).
        key = (self.text(), bool(self._icon), self._h, self.kind, self._reserve)
        if self._hint is None or self._hint[0] != key:
            if not self.text():
                size = QSize(self._h, self._h)
            else:
                size = QSize(self.widthFor(False), self._h)
            self._hint = (key, size)
        return self._hint[1]

    def minimumSizeHint(self):
        # Header buttons may be squeezed to their icon until setCompact() catches up.
        if self.property("shrinkable") and self._icon:
            return QSize(self._h, self._h)
        return self.sizeHint()

    def _font(self):
        f = QFont(self.font())
        if self.kind == "primary":
            f.setBold(True)
        return f

    def enterEvent(self, ev):
        self._hover.to(1.0)
        super().enterEvent(ev)

    def leaveEvent(self, ev):
        self._hover.to(0.0, 220)
        super().leaveEvent(ev)

    def mousePressEvent(self, ev):
        if ev.button() == Qt.LeftButton:
            self._down.to(1.0, 60)
        super().mousePressEvent(ev)

    def mouseReleaseEvent(self, ev):
        self._down.to(0.0, 200)
        super().mouseReleaseEvent(ev)

    def changeEvent(self, ev):
        if ev.type() == QEvent.EnabledChange:
            self.update()
        elif ev.type() in (QEvent.FontChange, QEvent.StyleChange):
            self._hint = None
        super().changeEvent(ev)

    def _colors(self):
        h, d = self._hover.value, self._down.value
        if not self.isEnabled():
            if self.kind == "ghost":
                return with_alpha(theme.SURFACE, 0.0), None, with_alpha(theme.MUTED, 0.45)
            return QColor(theme.PANEL), None, QColor(theme.MUTED)
        k = self.kind
        if k == "primary":
            accent = QColor(theme.BLUE)
            bg = mix(mix(accent, accent.lighter(115), h), accent.darker(118), d)
            return bg, None, QColor(theme.BASE)
        if k == "ghost":
            bg = mix(with_alpha(theme.SURFACE, 0.0), QColor(theme.SURFACE), h)
            return mix(bg, QColor(theme.PANEL), d), None, mix(theme.SUBTEXT, theme.TEXT, h)
        if k == "danger":
            bg = mix(mix(theme.SURFACE, theme.RED, h), QColor(theme.RED).darker(120), d)
            return bg, mix(mix(theme.SURFACE, theme.RED, 0.35), theme.RED, h), mix(theme.RED, theme.BASE, h)
        if k == "play":
            bg = mix(mix(theme.SURFACE, theme.GREEN, h), QColor(theme.GREEN).darker(120), d)
            return bg, mix(theme.PANEL, theme.GREEN, h), mix(theme.GREEN, theme.BASE, h)
        bg = mix(mix(theme.SURFACE, theme.PANEL, h), QColor(theme.BORDER), d * 0.7)
        return bg, mix(theme.PANEL, theme.BORDER, h), QColor(theme.TEXT)

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        bg, border, fg = self._colors()
        path = rounded(r, 8)
        p.fillPath(path, bg)
        if border is not None:
            p.setPen(QPen(border, 1.0))
            p.drawPath(path)
        if self.hasFocus() and self.focusPolicy() != Qt.NoFocus:
            p.setPen(QPen(with_alpha(theme.BLUE, 0.8), 1.4))
            p.drawPath(rounded(r.adjusted(1.5, 1.5, -1.5, -1.5), 7))
        p.setFont(self._font())
        fm = QFontMetricsF(self._font())
        text = self.text()
        isz = 15 if text else 16
        if text:
            tw = fm.horizontalAdvance(text)
            total = tw + ((isz + 7) if self._icon else 0)
            x = r.center().x() - total / 2
            if self._icon:
                draw_icon(p, self._icon, fg, QRectF(x, r.top(), isz, r.height()), isz)
                x += isz + 7
            p.setPen(fg)
            p.drawText(QRectF(x, r.top(), tw + 2, r.height()), Qt.AlignVCenter | Qt.AlignLeft,
                       text)
        elif self._icon:
            draw_icon(p, self._icon, fg, r, isz)


class Segmented(QWidget):
    """Pill-style segmented control whose highlight slides between segments."""

    changed = Signal(int)

    def __init__(self, labels, icons=None, height=34, stretch=True, parent=None):
        super().__init__(parent)
        self._labels = list(labels)
        self._icons = list(icons) if icons else [None] * len(self._labels)
        self._colors = [None] * len(self._labels)
        self._index = 0
        self._hover = -1
        self._stretch = stretch
        self._compact = False
        self._pos = Tween(self, 0.0, 280, self.update)
        self.setMouseTracking(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedHeight(height)
        self.setFocusPolicy(Qt.TabFocus)
        self.setSizePolicy(QSizePolicy.Expanding if stretch else QSizePolicy.Fixed,
                           QSizePolicy.Fixed)

    def _font(self):
        f = QFont(self.font())
        f.setWeight(QFont.DemiBold)
        return f

    def _natural(self, i):
        fm = QFontMetricsF(self._font())
        if self._compact and self._icons[i]:
            return 46.0
        return fm.horizontalAdvance(self._labels[i]) + 30 + (22 if self._icons[i] else 0)

    def widthFor(self, compact):
        """Natural width with or without labels."""
        n = len(self._labels)
        old, self._compact = self._compact, compact
        w = sum(self._natural(i) for i in range(n)) + 3 * (n - 1) + 8
        self._compact = old
        return int(w)

    def setCompact(self, compact):
        """Show only the icons (labels move to the tooltip) to save width."""
        if compact != self._compact:
            self._compact = compact
            self.setToolTip(" \u00b7 ".join(self._labels) if compact else "")
            self.updateGeometry()
            self.update()

    def sizeHint(self):
        return QSize(self.widthFor(self._compact), self.height())

    def minimumSizeHint(self):
        return self.sizeHint() if not self._stretch else QSize(60, self.height())

    def _rects(self):
        inner = QRectF(self.rect()).adjusted(4, 4, -4, -4)
        n = len(self._labels)
        gap = 3.0
        if self._stretch:
            widths = [(inner.width() - gap * (n - 1)) / n] * n
        else:
            widths = [self._natural(i) for i in range(n)]
        out, x = [], inner.left()
        for w in widths:
            out.append(QRectF(x, inner.top(), w, inner.height()))
            x += w + gap
        return out

    def currentIndex(self):
        return self._index

    def setCurrentIndex(self, index, animate=True):
        index = int(np.clip(index, 0, len(self._labels) - 1))
        self._index = index
        if animate and self.isVisible():
            self._pos.to(float(index))
        else:
            self._pos.set(float(index))

    def setLabel(self, i, text):
        self._labels[i] = text
        self.updateGeometry()
        self.update()

    def setColor(self, i, color):
        self._colors[i] = color
        self.update()

    def _hit(self, pos):
        for i, r in enumerate(self._rects()):
            if r.contains(QPointF(pos)):
                return i
        return -1

    def mouseMoveEvent(self, ev):
        h = self._hit(ev.position())
        if h != self._hover:
            self._hover = h
            self.update()

    def leaveEvent(self, ev):
        self._hover = -1
        self.update()
        super().leaveEvent(ev)

    def mousePressEvent(self, ev):
        i = self._hit(ev.position())
        if ev.button() == Qt.LeftButton and i >= 0 and i != self._index:
            self.setCurrentIndex(i)
            self.changed.emit(i)

    def keyPressEvent(self, ev):
        step = {Qt.Key_Left: -1, Qt.Key_Right: 1}.get(ev.key())
        if step:
            i = int(np.clip(self._index + step, 0, len(self._labels) - 1))
            if i != self._index:
                self.setCurrentIndex(i)
                self.changed.emit(i)
            return
        super().keyPressEvent(ev)

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        outer = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.fillPath(rounded(outer, 10), QColor(theme.MANTLE))
        p.setPen(QPen(QColor(theme.LINE), 1.0))
        p.drawPath(rounded(outer, 10))

        rects = self._rects()
        pos = float(np.clip(self._pos.value, 0, len(rects) - 1))
        i0 = int(math.floor(pos))
        i1 = min(i0 + 1, len(rects) - 1)
        t = pos - i0
        a, b = rects[i0], rects[i1]
        pill = QRectF(a.left() + (b.left() - a.left()) * t, a.top(),
                      a.width() + (b.width() - a.width()) * t, a.height())
        p.fillPath(rounded(pill, 7), QColor(theme.PANEL))
        if self.hasFocus():
            p.setPen(QPen(with_alpha(theme.BLUE, 0.7), 1.2))
            p.drawPath(rounded(pill, 7))

        p.setFont(self._font())
        fm = QFontMetricsF(self._font())
        for i, r in enumerate(rects):
            weight = max(0.0, 1.0 - abs(pos - i))
            custom = self._colors[i]
            if custom:
                idle, sel = mix(custom, theme.MUTED, 0.3), QColor(custom)
            else:
                idle, sel = QColor(theme.MUTED), QColor(theme.BLUE)
            if i == self._hover and i != self._index:
                idle = mix(idle, theme.TEXT, 0.6)
            col = mix(idle, sel, weight)
            text = "" if self._compact and self._icons[i] else self._labels[i]
            tw = fm.horizontalAdvance(text)
            icon = self._icons[i]
            total = tw + (22 if text else 16) if icon else tw
            x = r.center().x() - total / 2
            if icon:
                draw_icon(p, icon, col, QRectF(x, r.top(), 16, r.height()), 16)
                x += 22
            p.setPen(col)
            p.drawText(QRectF(x, r.top(), tw + 2, r.height()), Qt.AlignVCenter | Qt.AlignLeft, text)


class Toggle(QAbstractButton):
    """Animated on/off switch with an optional caption."""

    def __init__(self, text="", checked=False, tooltip=None, parent=None):
        super().__init__(parent)
        self.setText(text)
        self.setCheckable(True)
        self.setChecked(checked)
        self._t = Tween(self, 1.0 if checked else 0.0, 200, self.update)
        self._hover = Tween(self, 0.0, 140, self.update)
        self.toggled.connect(lambda on: self._t.to(1.0 if on else 0.0))
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedHeight(28)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        if tooltip:
            self.setToolTip(tooltip)

    def sizeHint(self):
        fm = QFontMetricsF(self.font())
        w = 36 + (10 + fm.horizontalAdvance(self.text()) if self.text() else 0)
        return QSize(int(math.ceil(w)) + 2, 28)

    def enterEvent(self, ev):
        self._hover.to(1.0)
        super().enterEvent(ev)

    def leaveEvent(self, ev):
        self._hover.to(0.0)
        super().leaveEvent(ev)

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        t, h = self._t.value, self._hover.value
        track = QRectF(1, (self.height() - 20) / 2, 36, 20)
        p.fillPath(rounded(track, 10), mix(mix(theme.PANEL, theme.BORDER, h * 0.5), theme.BLUE, t))
        knob_x = track.left() + 10 + 16 * t
        knob = mix(theme.SUBTEXT, "#ffffff" if is_dark() else theme.BASE, t)
        p.setPen(Qt.NoPen)
        p.setBrush(knob)
        p.drawEllipse(QPointF(knob_x, track.center().y()), 7, 7)
        if self.text():
            p.setPen(mix(theme.SUBTEXT, theme.TEXT, max(h, t * 0.6)))
            p.drawText(QRectF(track.right() + 10, 0, self.width() - track.right() - 10,
                              self.height()), Qt.AlignVCenter | Qt.AlignLeft, self.text())


class _Snapshot(QWidget):
    """A frozen picture of a widget that fades away over the live one."""

    def __init__(self, parent, pixmap):
        super().__init__(parent)
        self.pix = pixmap
        self.opacity = 1.0
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setGeometry(parent.rect())

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setOpacity(self.opacity)
        p.drawPixmap(0, 0, self.pix)


class Cover(QWidget):
    """Plain panel that hides its parent while something slow happens underneath."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setGeometry(parent.rect())
        parent.installEventFilter(self)

    def eventFilter(self, obj, ev):
        if ev.type() == QEvent.Resize:
            self.setGeometry(obj.rect())
        return False

    def paintEvent(self, ev):
        QPainter(self).fillRect(self.rect(), QColor(theme.MANTLE))


def crossfade(container, change, ms=220):
    """Snapshot *container*, apply *change()*, then dissolve the snapshot."""
    if not container.isVisible() or container.width() < 2 or container.height() < 2:
        change()
        return
    snap = _Snapshot(container, container.grab())
    snap.show()
    snap.raise_()
    change()
    snap.raise_()
    anim = QVariantAnimation(snap)
    anim.setDuration(ms)
    anim.setStartValue(1.0)
    anim.setEndValue(0.0)
    anim.setEasingCurve(QEasingCurve.InOutQuad)

    def step(v):
        snap.opacity = float(v)
        snap.update()

    anim.valueChanged.connect(step)
    anim.finished.connect(snap.deleteLater)
    anim.start()


class Toast(QWidget):
    """Transient notification that slides in at the bottom-right of its host."""

    SHADOW = 10

    def __init__(self, host):
        super().__init__(host)
        self.host = host
        self.kind = "ok"
        self._action = None
        self._closing = False
        self._fx = QGraphicsOpacityEffect(self)
        self._fx.setOpacity(0.0)
        self.setGraphicsEffect(self._fx)
        self._t = Tween(self, 0.0, 240, self._apply)
        lay = QHBoxLayout(self)
        s = self.SHADOW
        lay.setContentsMargins(14 + s, 10 + s, 10 + s, 10 + s)
        lay.setSpacing(10)
        self.icon = QLabel()
        self.icon.setFixedSize(18, 18)
        lay.addWidget(self.icon, 0, Qt.AlignVCenter)
        self.text = QLabel()
        self.text.setWordWrap(True)
        self.text.setMaximumWidth(340)
        lay.addWidget(self.text, 1)
        self.action_btn = Button("", kind="ghost", height=28)
        self.action_btn.clicked.connect(self._run_action)
        lay.addWidget(self.action_btn, 0)
        close = Button(icon="ph.x", kind="ghost", height=26, tooltip="Dismiss")
        close.clicked.connect(self.dismiss)
        lay.addWidget(close, 0)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.dismiss)
        host.installEventFilter(self)
        self.hide()

    def eventFilter(self, obj, ev):
        if obj is self.host and ev.type() == QEvent.Resize and self.isVisible():
            self._apply()
        return False

    def show_message(self, text, kind="ok", action=None, timeout=4500):
        self.kind = kind
        self._action = action
        color = {"ok": theme.GREEN, "error": theme.RED}.get(kind, theme.BLUE)
        name = {"ok": "ph.check-circle", "error": "ph.warning-circle"}.get(kind, "ph.info")
        pm = icon_pixmap(name, color, 18, self.devicePixelRatioF())
        if pm is not None:
            self.icon.setPixmap(pm)
        else:
            self.icon.setText(GLYPHS.get(name, ""))
        self.text.setText(text)
        self.action_btn.setVisible(action is not None)
        if action is not None:
            self.action_btn.setText(action[0])
            self.action_btn.updateGeometry()
        self.adjustSize()
        self._closing = False
        if not self.isVisible():
            self._t.set(0.0)
            self.show()
        self.raise_()
        self._t.to(1.0)
        self._timer.start(timeout)

    def dismiss(self):
        self._timer.stop()
        self._closing = True
        self._t.to(0.0, 200)

    def _run_action(self):
        if self._action is not None:
            self._action[1]()
        self.dismiss()

    def _apply(self):
        t = self._t.value
        if self._closing and t <= 0.001:
            self.hide()
            return
        x = self.host.width() - self.width() - 8
        y = self.host.height() - self.height() - 30 + round((1.0 - t) * 14)
        self.move(x, y)
        self._fx.setOpacity(t)

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        s = self.SHADOW
        r = QRectF(self.rect()).adjusted(s, s, -s, -s)
        draw_shadow(p, r, 12, s, 3, 26)
        p.fillPath(rounded(r, 12), QColor(theme.SURFACE))
        p.setPen(QPen(QColor(theme.PANEL), 1.0))
        p.drawPath(rounded(r, 12))
        accent = {"ok": theme.GREEN, "error": theme.RED}.get(self.kind, theme.BLUE)
        p.fillPath(rounded(QRectF(r.left() + 1, r.top() + 10, 3, r.height() - 20), 1.5),
                   QColor(accent))


class ActivityBar(QWidget):
    """Slim progress line; shown only when a computation is slow enough to notice."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(3)
        self._value = Tween(self, 0.0, 260, self.update)
        self._alpha = Tween(self, 0.0, 260, self.update)
        self._phase = 0.0
        self._tick = QTimer(self)
        self._tick.setInterval(16)
        self._tick.setTimerType(Qt.PreciseTimer)
        self._tick.timeout.connect(self._advance)

    def start(self):
        self._value.set(0.0)
        self._alpha.to(1.0)
        self._tick.start()

    def setProgress(self, fraction):
        if self._alpha.value > 0 or self._alpha.running():
            self._value.to(max(self._value.value, float(fraction)), 180)

    def finish(self):
        if self._alpha.value <= 0.001 and not self._alpha.running():
            return
        self._value.to(1.0, 160)
        self._alpha.to(0.0, 420)
        QTimer.singleShot(460, self._stop_if_hidden)

    def _stop_if_hidden(self):
        if self._alpha.value <= 0.001:
            self._tick.stop()

    def _advance(self):
        self._phase = (self._phase + 0.012) % 1.0
        self.update()

    def paintEvent(self, ev):
        a = self._alpha.value
        if a <= 0.001:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()
        p.setOpacity(a)
        p.fillRect(QRectF(0, 0, w, h), with_alpha(theme.BLUE, 0.12))
        fill = max(0.04, self._value.value) * w
        p.fillPath(rounded(QRectF(0, 0, fill, h), 1.5), QColor(theme.BLUE))
        # A soft highlight sweeping along the filled part reads as "still working".
        cx = self._phase * fill
        grad = QLinearGradient(cx - 60, 0, cx + 60, 0)
        grad.setColorAt(0.0, with_alpha("#ffffff", 0.0))
        grad.setColorAt(0.5, with_alpha("#ffffff", 0.45))
        grad.setColorAt(1.0, with_alpha("#ffffff", 0.0))
        p.fillRect(QRectF(max(0, cx - 60), 0, min(120, fill), h), grad)


class LevelMeter(QWidget):
    """Tiny output level bar with fast attack and slow release."""

    GAIN = 2.6
    HEIGHT = 18
    # RMS whose bar is under the half pixel it needs to be drawn: silence on the meter.
    SILENT = 0.5 / (HEIGHT * GAIN)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(4, self.HEIGHT)
        self._level = 0.0

    def setLevel(self, rms):
        target = float(np.clip(rms * self.GAIN, 0.0, 1.0))
        self._level = target if target > self._level else self._level * 0.82 + target * 0.18
        self.update()

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        r = QRectF(self.rect())
        p.fillPath(rounded(r, 2), QColor(theme.PANEL))
        h = r.height() * self._level
        if h > 0.5:
            p.fillPath(rounded(QRectF(r.left(), r.bottom() - h, r.width(), h), 2),
                       mix(theme.GREEN, theme.YELLOW, self._level))


class SmoothScroller(QObject):
    """Eases mouse-wheel scrolling of a scroll area instead of jumping by lines."""

    STEP = 72

    def __init__(self, area):
        super().__init__(area)
        self.bar = area.verticalScrollBar()
        self.target = None
        self.anim = QVariantAnimation(self)
        self.anim.setDuration(200)
        self.anim.setEasingCurve(QEasingCurve.OutCubic)
        self.anim.valueChanged.connect(lambda v: self.bar.setValue(int(round(v))))
        area.viewport().installEventFilter(self)

    def eventFilter(self, obj, ev):
        if ev.type() != QEvent.Wheel or ev.modifiers() != Qt.NoModifier:
            return False
        if not ev.pixelDelta().isNull():
            return False  # touchpads already scroll smoothly
        dy = ev.angleDelta().y()
        if dy == 0 or self.bar.maximum() <= self.bar.minimum():
            return False
        running = self.anim.state() == QAbstractAnimation.Running
        base = self.target if running and self.target is not None else self.bar.value()
        self.target = float(np.clip(base - dy / 120.0 * self.STEP,
                                    self.bar.minimum(), self.bar.maximum()))
        self.anim.stop()
        self.anim.setStartValue(float(self.bar.value()))
        self.anim.setEndValue(self.target)
        self.anim.start()
        return True


class _RoundedHighlight(QStyledItemDelegate):
    """Wraps a menu's own row delegate, rounding the corners of its highlight."""

    def __init__(self, inner, parent):
        super().__init__(parent)
        self.inner = inner

    def sizeHint(self, option, index):
        return self.inner.sizeHint(option, index)

    def paint(self, p, option, index):
        if not option.state & QStyle.State_Selected:
            self.inner.paint(p, option, index)
            return
        # Plain row, then the stock highlighted row clipped to a rounded shape.
        plain = QStyleOptionViewItem(option)
        plain.state &= ~QStyle.State_Selected
        self.inner.paint(p, plain, index)
        rect = option.rect
        # Rows can be wider than the visible list; round the part that shows.
        view = option.widget
        visible = QRectF(rect)
        if view is not None and hasattr(view, "viewport"):
            visible.setRight(min(visible.right(), view.viewport().width()))
        shape = rounded(visible.adjusted(3, 1, -3, -1), 6)
        dpr = p.device().devicePixelRatioF()
        pm = QPixmap(QSize(math.ceil(rect.width() * dpr), math.ceil(rect.height() * dpr)))
        pm.setDevicePixelRatio(dpr)
        pm.fill(Qt.transparent)
        q = QPainter(pm)
        q.translate(-rect.x(), -rect.y())
        self.inner.paint(q, option, index)
        q.setRenderHint(QPainter.Antialiasing, True)
        # Erase outside the rounded shape (DestinationOut only affects painted pixels).
        outside = QPainterPath()
        outside.addRect(QRectF(rect).adjusted(-2, -2, 2, 2))
        outside = outside.subtracted(shape)
        q.setCompositionMode(QPainter.CompositionMode_DestinationOut)
        q.fillPath(outside, QColor(0, 0, 0))
        q.end()
        p.drawPixmap(rect.topLeft(), pm)


class DropDownCombo(QComboBox):
    """Combo box whose list opens with the current choice on the box, and fades in and out."""

    DROP = 6            # px the list settles by as it appears
    OPEN_MS, CLOSE_MS = 220, 140

    def __init__(self, parent=None):
        super().__init__(parent)
        # Every option in view, so the alignment doesn't depend on a scroll position.
        self.setMaxVisibleItems(24)
        self.setItemDelegate(_RoundedHighlight(self.itemDelegate(), self))
        self._container = self.view().parentWidget()
        # A see-through, shadowless window, so only the rounded list shows. Translucency must
        # be set before setWindowFlags recreates the window, and Windows needs it frameless.
        self._container.setAttribute(Qt.WA_TranslucentBackground)
        self._container.setWindowFlags(self._container.windowFlags()
                                       | Qt.FramelessWindowHint | Qt.NoDropShadowWindowHint)
        self._container.setFrameShape(QFrame.NoFrame)
        self._base = None               # resting position of the open list
        self._opening = False           # shown, waiting for its first frame to fade in
        self._closing = False           # fading out; the hide comes at the end
        self._t = Tween(self, 0.0, self.OPEN_MS, self._apply_anim)
        self._hover = Tween(self, 0.0, 140, self.update)
        self._down = Tween(self, 0.0, 90, self.update)
        self.setCursor(Qt.PointingHandCursor)
        for w in (self._container, self.view(), self.view().viewport()):
            w.installEventFilter(self)

    def _popup_width(self, popup):
        return popup.width()

    def _popup_shown(self, popup):
        """Hook for subclasses, called once the list is in place."""

    # ── the closed box ─────────────────────────────────────────────────────

    def enterEvent(self, ev):
        self._hover.to(1.0, 140)
        super().enterEvent(ev)

    def leaveEvent(self, ev):
        self._hover.to(0.0, 220)
        super().leaveEvent(ev)

    def mousePressEvent(self, ev):
        if ev.button() == Qt.LeftButton:
            self._down.to(1.0, 60)
        super().mousePressEvent(ev)

    def mouseReleaseEvent(self, ev):
        self._down.to(0.0, 200)
        super().mouseReleaseEvent(ev)

    def changeEvent(self, ev):
        if ev.type() == QEvent.EnabledChange:
            self.update()
        super().changeEvent(ev)

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        h, d = self._hover.value, self._down.value
        path = rounded(r, 8)
        if self.isEnabled():
            bg = mix(mix(theme.SURFACE, theme.PANEL, h), theme.BORDER, d * 0.7)
            border = mix(theme.PANEL, theme.BORDER, h)
            if self.hasFocus():
                border = QColor(theme.BLUE)
            fg, caret = QColor(theme.TEXT), mix(theme.SUBTEXT, theme.BLUE, h)
        else:
            bg, border, fg, caret = QColor(theme.PANEL), QColor(theme.PANEL), QColor(theme.MUTED), QColor(theme.MUTED)
        p.fillPath(path, bg)
        p.setPen(QPen(border, 1.0))
        p.drawPath(path)
        text_r = r.adjusted(10, 0, -30, 0)
        p.setFont(self.font())
        p.setPen(fg)
        p.drawText(text_r, Qt.AlignVCenter | Qt.AlignLeft,
                   QFontMetricsF(self.font()).elidedText(self.currentText(), Qt.ElideRight,
                                                         text_r.width()))
        pen = QPen(caret, 1.6)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        p.setPen(pen)
        cx, cy = r.right() - 15, r.center().y()
        p.drawPolyline([QPointF(cx - 3.5, cy - 1.75), QPointF(cx, cy + 1.75),
                        QPointF(cx + 3.5, cy - 1.75)])

    # ── the list ───────────────────────────────────────────────────────────

    def showPopup(self):
        self._closing = False
        self._down.to(0.0, 200)         # the release goes to the list, not the box
        # Hidden until positioned; our fade replaces Qt's roll-out, which fights the move.
        self._container.setWindowOpacity(0.0)
        QApplication.setEffectEnabled(Qt.UI_AnimateCombo, False)
        super().showPopup()
        view = self.view()
        popup = view.window()
        width = max(self._popup_width(popup), self.width())
        screen = (self.screen() or QApplication.primaryScreen()).availableGeometry()
        height = min(popup.height(), screen.height())
        view.scrollToTop()
        current = self.model().index(max(0, self.currentIndex()), 0)
        row = view.visualRect(current)
        inset = view.viewport().mapTo(popup, QPoint(0, 0)).y() + row.top()
        top = self.mapToGlobal(QPoint(0, 0))
        # Centre the current row on the box; near a screen edge the list is pushed back
        # on screen instead.
        y = top.y() + (self.height() - row.height()) // 2 - inset
        y = max(screen.top(), min(y, screen.bottom() + 1 - height))
        x = max(screen.left(), min(top.x(), screen.right() + 1 - width))
        popup.setGeometry(x, y, width, height)
        view.scrollTo(current, QAbstractItemView.EnsureVisible)
        self._popup_shown(popup)
        self._base = QPoint(x, y)
        self._t.set(0.0)
        self._opening = True
        QTimer.singleShot(200, self._start_fade)

    def _start_fade(self):
        if self._opening and self._container.isVisible() and not self._closing:
            self._opening = False
            self._t.to(1.0, self.OPEN_MS)

    def hidePopup(self):
        if not self._container.isVisible():
            self._opening = self._closing = False
            super().hidePopup()
            return
        if self._closing:
            return
        self._opening = False
        self._closing = True
        self._t.to(0.0, self.CLOSE_MS)

    def _apply_anim(self):
        t = self._t.value
        if self._closing and t <= 0.001:
            self._closing = False
            QComboBox.hidePopup(self)
            # The list covered the box, so the mouse may have left it meanwhile.
            if not self.rect().contains(self.mapFromGlobal(QCursor.pos())):
                self._hover.to(0.0, 220)
            return
        self._container.setWindowOpacity(t)
        if self._base is not None:
            self._container.move(self._base + QPoint(0, round(-(1.0 - t) * self.DROP)))

    def eventFilter(self, obj, ev):
        kind = ev.type()
        if obj is self._container:
            if kind == QEvent.Paint:
                if self._opening:
                    QTimer.singleShot(0, self._start_fade)
                # Skip the style's square menu panel.
                return True
            elif kind == QEvent.Close and self._container.isVisible():
                # A click outside closes the list directly; fade it out instead.
                ev.ignore()
                self.hidePopup()
                return True
        elif self._closing and kind in (QEvent.MouseButtonPress, QEvent.MouseButtonRelease,
                                        QEvent.MouseButtonDblClick, QEvent.MouseMove,
                                        QEvent.KeyPress, QEvent.KeyRelease, QEvent.Wheel):
            return True         # the list is on its way out: no second pick
        return False


class NoWheelCombo(DropDownCombo):
    """Combo box that lets the wheel scroll its container unless it has focus."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.StrongFocus)

    def wheelEvent(self, ev):
        if self.hasFocus():
            super().wheelEvent(ev)
        else:
            ev.ignore()


class _TrashLayer(QWidget):
    """Paints trash buttons over the menu rows of the user's presets; clicks pass through."""

    def __init__(self, combo, parent):
        super().__init__(parent)
        self.combo = combo
        self.setAttribute(Qt.WA_TransparentForMouseEvents)

    def paintEvent(self, ev):
        combo = self.combo
        view = combo.view()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        offset = view.viewport().mapTo(self.parentWidget(), QPoint(0, 0)) - self.pos()
        p.setClipRect(QRect(offset, view.viewport().size()))
        for row in range(combo.count()):
            if combo.user_name(row) is None:
                continue
            rect = QRectF(combo.icon_rect(view.visualRect(combo.model().index(row, 0))))
            rect.translate(offset.x(), offset.y())
            h, d = combo.levels(row)
            side = min(rect.width(), rect.height() - 1.0)
            chip = QRectF(rect.center().x() - side / 2, rect.center().y() - side / 2,
                          side, side)
            if h > 0.001 or d > 0.001:
                bg = mix(mix(with_alpha(theme.SURFACE, 0.0), theme.SURFACE, h), theme.PANEL, d)
                p.fillPath(rounded(chip, 7), bg)
            # On the highlighted row, match the row text's colour.
            hot = combo.hover is not None and combo.hover[0] == row
            idle = QColor(theme.BASE) if hot else QColor(theme.SUBTEXT)
            draw_icon(p, "ph.trash", mix(idle, theme.TEXT, h), chip, 15)


class PresetCombo(NoWheelCombo):
    """Voice menu; the user's presets carry a trash button."""

    deleteRequested = Signal(str)

    ICON = 26

    def __init__(self, parent=None):
        super().__init__(parent)
        self.hover = None               # (row, over its trash icon)
        self._pressed = None            # row whose trash button is held down
        self._tweens = {}               # row -> (hover Tween, press Tween)
        view = self.view()
        view.setMouseTracking(True)     # the base class already filters its viewport
        self._layer = _TrashLayer(self, view.parentWidget())
        view.verticalScrollBar().valueChanged.connect(self._layer.update)

    def user_name(self, row):
        data = self.itemData(row)
        return data[5:] if isinstance(data, str) and data.startswith("user:") else None

    def _tw(self, row):
        tw = self._tweens.get(row)
        if tw is None:
            tw = self._tweens[row] = (Tween(self, 0.0, 140, self._layer.update),
                                      Tween(self, 0.0, 90, self._layer.update))
        return tw

    def levels(self, row):
        """(hover, press) of a row's trash button, as drawn."""
        tw = self._tweens.get(row)
        return (tw[0].value, tw[1].value) if tw else (0.0, 0.0)

    def _set_hover(self, hover):
        old = self.hover[0] if self.hover is not None and self.hover[1] else None
        new = hover[0] if hover is not None and hover[1] else None
        self.hover = hover
        if old != new:
            if old is not None:
                self._tw(old)[0].to(0.0, 220)
            if new is not None:
                self._tw(new)[0].to(1.0, 140)
        self._layer.update()

    def icon_rect(self, row_rect):
        # Menu rows can be wider than the visible list; pin the icon to its right edge.
        right = min(row_rect.right(), self.view().viewport().width() - 1)
        return QRect(right - self.ICON - 2, row_rect.top(), self.ICON, row_rect.height())

    def showPopup(self):
        self.hover = None
        self._pressed = None
        for hov, down in self._tweens.values():
            hov.set(0.0)
            down.set(0.0)
        super().showPopup()

    def _popup_width(self, popup):
        width = super()._popup_width(popup)
        if any(self.user_name(r) is not None for r in range(self.count())):
            chrome = popup.width() - self.view().viewport().width()
            width = max(width, self.view().sizeHintForColumn(0) + self.ICON + 6 + chrome)
        return width

    def _popup_shown(self, popup):
        self._layer.setGeometry(popup.rect())
        self._layer.raise_()
        self._layer.show()

    def eventFilter(self, obj, ev):
        if super().eventFilter(obj, ev):
            return True
        if obj is not self.view().viewport():
            return False
        kind = ev.type()
        if kind in (QEvent.MouseMove, QEvent.MouseButtonPress, QEvent.MouseButtonRelease,
                    QEvent.MouseButtonDblClick):
            view = self.view()
            pos = ev.position().toPoint()
            index = view.indexAt(pos)
            row = index.row() if index.isValid() else -1
            name = self.user_name(row) if row >= 0 else None
            over = name is not None and self.icon_rect(view.visualRect(index)).contains(pos)
            hover = (row, over) if row >= 0 else None
            if hover != self.hover:
                self._set_hover(hover)
            if kind == QEvent.MouseButtonRelease and self._pressed is not None:
                pressed, self._pressed = self._pressed, None
                self._tw(pressed)[1].to(0.0, 200)
                if over and row == pressed and ev.button() == Qt.LeftButton:
                    self.hidePopup()
                    QTimer.singleShot(0, lambda n=name: self.deleteRequested.emit(n))
                return True
            if over and kind != QEvent.MouseMove:
                if ev.button() == Qt.LeftButton:
                    self._pressed = row
                    self._tw(row)[1].to(1.0, 60)
                return True
        elif kind == QEvent.Leave and self.hover is not None:
            self._set_hover(None)
        return False


class Card(QFrame):
    """Rounded surface with a small-caps title and an optional header row."""

    def __init__(self, title=None, parent=None, margins=(14, 11, 14, 12)):
        super().__init__(parent)
        self.setObjectName("card")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(*margins)
        outer.setSpacing(8)
        self.header = QHBoxLayout()
        self.header.setSpacing(8)
        if title:
            self.title = QLabel(title.upper())
            self.title.setObjectName("cardTitle")
            self.header.addWidget(self.title, 0, Qt.AlignVCenter)
        self.header.addStretch(1)
        outer.addLayout(self.header)
        self.body = QVBoxLayout()
        self.body.setSpacing(7)
        outer.addLayout(self.body, 1)


class _ThrottledHandle(QSplitterHandle):
    """Applies a live drag at most once per 60 Hz frame, so heavy panes can repaint."""

    INTERVAL_MS = 16

    def __init__(self, orientation, parent):
        super().__init__(orientation, parent)
        self._pressed = False
        self._offset = 0
        self._pending = None
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setTimerType(Qt.PreciseTimer)
        self._timer.setInterval(self.INTERVAL_MS)
        self._timer.timeout.connect(self._apply)

    def _pick(self, pt):
        return pt.x() if self.orientation() == Qt.Horizontal else pt.y()

    def _apply(self):
        pos, self._pending = self._pending, None
        if pos is not None:
            self.moveSplitter(self.closestLegalPosition(pos))

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._pressed = True
            self._offset = self._pick(e.position().toPoint())
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if not self._pressed or not self.opaqueResize():
            super().mouseMoveEvent(e)
            return
        if not (e.buttons() & Qt.LeftButton):
            return
        self._pending = self._pick(self.parentWidget().mapFromGlobal(
            e.globalPosition().toPoint())) - self._offset
        if not self._timer.isActive():
            self._timer.start()

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._pressed = False
            self._timer.stop()
            self._apply()
        super().mouseReleaseEvent(e)


class ThrottledSplitter(QSplitter):
    """QSplitter whose live drag is throttled (see _ThrottledHandle)."""

    def createHandle(self):
        return _ThrottledHandle(self.orientation(), self)


def line_edit_height():
    """A text field's natural height, for other controls that share its rows."""
    probe = QLineEdit()
    probe.ensurePolished()
    return probe.sizeHint().height()


class Field(QWidget):
    """Labelled line edit; *inline* puts the label to the left."""

    def __init__(self, label, value="", inline=False, label_width=74, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self) if inline else QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8 if inline else 4)
        cap = QLabel(label)
        cap.setObjectName("fieldLabel")
        if inline:
            cap.setFixedWidth(label_width)
        lay.addWidget(cap)
        self.edit = QLineEdit(value)
        lay.addWidget(self.edit)

    def text(self):
        return self.edit.text()

    def setInvalid(self, invalid, message=None):
        if (self.edit.property("invalid") == "true") != bool(invalid):
            self.edit.setProperty("invalid", "true" if invalid else "false")
            self.edit.style().unpolish(self.edit)
            self.edit.style().polish(self.edit)
        self.edit.setToolTip(message if invalid and message else "")


class DissBar(QWidget):
    """Small rounded bar showing a 0-1 dissonance in its consonance colour."""

    def __init__(self, width=62, height=4, parent=None):
        super().__init__(parent)
        self.setFixedSize(width, height)
        self.value = 0.0

    def setValue(self, value):
        self.value = float(np.clip(value, 0.0, 1.0))
        self.update()

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        r = QRectF(self.rect())
        rad = r.height() / 2
        p.fillPath(rounded(r, rad), QColor(theme.SURFACE))
        if self.value > 0:
            p.fillPath(rounded(QRectF(r.left(), r.top(), max(r.height(), r.width() * self.value),
                                      r.height()), rad), diss_color(self.value))


def global_rect(first, last=None):
    """Screen rectangle from *first*'s top-left to the bottom-right of *last* (default
    *first*), e.g. the anchor of a Popover."""
    last = first if last is None else last
    return QRect(first.mapToGlobal(QPoint(0, 0)),
                 last.mapToGlobal(QPoint(last.width() - 1, last.height() - 1)))


class Popover(QWidget):
    """Floating card that fades in beside an anchor; subclasses lay out inside SHADOW."""

    openChanged = Signal(bool)

    SHADOW = 18

    def __init__(self, parent=None):
        super().__init__(parent, Qt.Popup | Qt.FramelessWindowHint | Qt.NoDropShadowWindowHint)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setFocusPolicy(Qt.StrongFocus)
        self._opening = False
        self._closing = False
        self._dir = 1
        self._base = QPoint()
        self._t = Tween(self, 0.0, 220, self._apply)

    def popup(self, anchor):
        """Open below *anchor* (a global QRect), or above it when there's no room below."""
        self._closing = False
        self.adjustSize()
        s = self.SHADOW
        screen = (QApplication.screenAt(anchor.center())
                  or QApplication.primaryScreen()).availableGeometry()
        x, y = anchor.left() - s, anchor.bottom() + 8 - s
        self._dir = 1
        above = anchor.top() - 8 - self.height() + s
        if y + self.height() > screen.bottom() and above >= screen.top():
            y, self._dir = above, -1
        x = max(screen.left(), min(x, screen.right() + 1 - self.width()))
        self._base = QPoint(x, y)
        self._t.set(0.0)
        self._opening = True
        self.show()
        self.raise_()
        self.activateWindow()
        self.setFocus()
        QTimer.singleShot(200, self._start_fade)

    def _start_fade(self):
        # Wait for the first frame: creating the native window can stall ~100 ms.
        if self._opening and self.isVisible() and not self._closing:
            self._opening = False
            self._t.to(1.0, 240)

    def prewarm(self):
        """Lay out and render once while hidden, so the first opening doesn't stutter."""
        self.adjustSize()
        self.grab()

    def dismiss(self):
        if not self.isVisible() or self._closing:
            return
        self._opening = False
        self._closing = True
        self._t.to(0.0, 150)

    def _apply(self):
        t = self._t.value
        if self._closing and t <= 0.001:
            self._closing = False
            self.hide()
            return
        self.setWindowOpacity(t)
        self.move(self._base + QPoint(0, round(-(1.0 - t) * 10 * self._dir)))

    def showEvent(self, ev):
        super().showEvent(ev)
        self.openChanged.emit(True)

    def hideEvent(self, ev):
        self._t.stop()
        self._opening = False
        self._closing = False
        self.openChanged.emit(False)
        super().hideEvent(ev)

    def mousePressEvent(self, ev):
        s = self.SHADOW
        if not QRectF(self.rect()).adjusted(s, s, -s, -s).contains(ev.position()):
            ev.accept()
            self.dismiss()
            return
        super().mousePressEvent(ev)

    def keyPressEvent(self, ev):
        if ev.key() == Qt.Key_Escape:
            self.dismiss()
            return
        super().keyPressEvent(ev)

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        s = self.SHADOW
        r = QRectF(self.rect()).adjusted(s, s, -s, -s)
        draw_shadow(p, r, 14, s, 5, 30)
        p.fillPath(rounded(r, 14), QColor(theme.MANTLE))
        p.setPen(QPen(QColor(theme.PANEL), 1.0))
        p.drawPath(rounded(r.adjusted(0.5, 0.5, -0.5, -0.5), 14))
        if self._opening:
            QTimer.singleShot(0, self._start_fade)


class NamePopover(Popover):
    """Popover asking for a name; subclasses say whether a name is usable in review()."""

    accepted = Signal(str)

    def __init__(self, placeholder="", max_length=60, parent=None):
        super().__init__(parent)
        s = self.SHADOW
        col = QVBoxLayout(self)
        col.setContentsMargins(s + 16, s + 13, s + 16, s + 14)
        col.setSpacing(9)
        self.title = QLabel()
        self.title.setObjectName("cardTitle")
        col.addWidget(self.title)
        self.name = QLineEdit()
        self.name.setPlaceholderText(placeholder)
        self.name.setMaxLength(max_length + 10)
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
        self.btn_ok = Button("Save", kind="primary", height=30)
        self.btn_ok.clicked.connect(self._accept)
        row.addWidget(self.btn_ok)
        col.addLayout(row)

    def review(self, name):
        """(why *name* can't be used or None, note to show, button text) for a stripped name."""
        return None, "", self.btn_ok.text()

    def popup(self, anchor, title, text):
        self.title.setText(title.upper())
        self.name.setText(text)
        self._validate()
        super().popup(anchor)
        self.name.setFocus()
        self.name.selectAll()

    def _validate(self):
        name = self.name.text().strip()
        err, note, action = self.review(name)
        if err and name:
            note = f"<span style='color:{theme.RED}'>{err}</span>"
        self.note.setText(note)
        self.note.setVisible(bool(note))
        if action != self.btn_ok.text():
            self.btn_ok.setText(action)
            self.btn_ok.updateGeometry()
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


class StoreNamePopover(NamePopover):
    """Asks for the name to save something under in *store* (a NamedStore); a name already
    saved is offered as a replacement. MISSING is the error with no store, HINT the note
    under a usable new name."""

    MISSING = "No store"
    HINT = ""

    def __init__(self, placeholder, max_length, parent=None):
        super().__init__(placeholder, max_length, parent)
        self.btn_ok.setIconName("ph.floppy-disk")
        self.store = None

    def review(self, name):
        if self.store is None:
            return self.MISSING, "", "Save"
        err = self.store.validate_name(name)
        if not err and name in self.store.names():
            return None, (f"<span style='color:{theme.YELLOW}'>Replaces your saved "
                          f"\u201c{name}\u201d</span>"), "Replace"
        return err, self.HINT, "Save"
