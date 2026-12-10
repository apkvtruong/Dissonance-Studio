"""Ranked result lists and the inspector panel."""

from __future__ import annotations

import numpy as np

from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import (QColor, QFont, QFontMetricsF, QPainter, QStandardItem,
                           QStandardItemModel)
from PySide6.QtWidgets import (QAbstractItemView, QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QListView, QStackedWidget, QStyle, QStyledItemDelegate,
                               QVBoxLayout, QWidget)

from . import theme
from .music import (cents_text, format_ratio, just_ratio, ratio_to_cents,
                    ratio_to_interval_name, triad_proportion)
from .theme import diss_color, draw_icon, mono_font, with_alpha
from .widgets import Button, Card, DissBar, rounded, SmoothScroller


ROLE_PRIMARY = Qt.UserRole + 1
ROLE_SECONDARY = Qt.UserRole + 2
ROLE_VALUE = Qt.UserRole + 3
ROLE_ROW = Qt.UserRole + 4


class ResultDelegate(QStyledItemDelegate):
    """Paints one ranked result: ratio, interval names, dissonance value and bar."""

    ROW_H = 56

    def __init__(self, view):
        super().__init__(view)
        self.view = view

    def sizeHint(self, option, index):
        return QSize(1, self.ROW_H)

    def paint(self, p, option, index):
        p.save()
        p.setRenderHint(QPainter.Antialiasing, True)
        r = QRectF(option.rect).adjusted(3, 2, -3, -2)
        hovered = bool(option.state & QStyle.State_MouseOver)
        selected = bool(option.state & QStyle.State_Selected)
        payload = self.view.payload(index)
        linked = self.view.linked_key is not None and payload == self.view.linked_key
        if selected:
            p.fillPath(rounded(r, 10), QColor(theme.PANEL))
        elif hovered or linked:
            p.fillPath(rounded(r, 10), QColor(theme.SURFACE))
        if selected or linked:
            p.fillPath(rounded(QRectF(r.left() + 1, r.top() + 13, 3, r.height() - 26), 1.5),
                       QColor(theme.BLUE))

        value = float(index.data(ROLE_VALUE))
        color = diss_color(value)
        vfont = mono_font(10, bold=True)
        fm = QFontMetricsF(vfont)
        right = r.right() - 12
        vtext = f"{value:.3f}"
        p.setFont(vfont)
        p.setPen(color)
        p.drawText(QRectF(right - 80, r.top() + 9, 80, fm.height()),
                   Qt.AlignRight | Qt.AlignTop, vtext)
        bar = QRectF(right - 62, r.top() + 14 + fm.height(), 62, 4)
        p.fillPath(rounded(bar, 2), with_alpha(theme.BORDER, 0.35))
        p.fillPath(rounded(QRectF(bar.left(), bar.top(),
                                  max(4.0, bar.width() * float(np.clip(value, 0, 1))), 4), 2),
                   color)

        text_right = right - 74
        if hovered:
            draw_icon(p, "ph.play-fill", theme.GREEN, QRectF(text_right - 16, r.top(), 16, r.height()), 13)
            text_right -= 24
        left = r.left() + 14
        width = max(10.0, text_right - left)
        p.setFont(vfont)
        p.setPen(QColor(theme.TEXT))
        p.drawText(QRectF(left, r.top() + 8, width, 20), Qt.AlignLeft | Qt.AlignTop,
                   index.data(ROLE_PRIMARY))
        sfont = QFont(option.font)
        sfont.setPixelSize(11)
        p.setFont(sfont)
        p.setPen(QColor(theme.MUTED))
        secondary = QFontMetricsF(sfont).elidedText(index.data(ROLE_SECONDARY), Qt.ElideRight,
                                                     width)
        p.drawText(QRectF(left, r.top() + 30, width, 18), Qt.AlignLeft | Qt.AlignTop, secondary)
        p.restore()


class ResultList(QListView):
    """Ranked results; emits the payload of clicked and hovered rows."""

    activatedRow = Signal(object)
    hoveredRow = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._model = QStandardItemModel(self)
        self.setModel(self._model)
        self.setItemDelegate(ResultDelegate(self))
        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)
        self.viewport().setAttribute(Qt.WA_Hover, True)
        self.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setUniformItemSizes(True)
        self.setFrameShape(QFrame.NoFrame)
        self.setCursor(Qt.PointingHandCursor)
        self.linked_key = None
        self._payloads = []
        self._hover_key = None
        self._empty = "Nothing to show yet"
        self.clicked.connect(self._on_click)
        self._scroller = SmoothScroller(self)

    def payload(self, index):
        row = index.data(ROLE_ROW)
        return self._payloads[row] if row is not None and 0 <= row < len(self._payloads) else None

    def _on_click(self, index):
        payload = self.payload(index)
        if payload is not None:
            self.activatedRow.emit(payload)

    def _set_hover(self, key):
        if key != self._hover_key:
            self._hover_key = key
            self.hoveredRow.emit(key)

    def mouseMoveEvent(self, ev):
        super().mouseMoveEvent(ev)
        index = self.indexAt(ev.position().toPoint())
        self._set_hover(self.payload(index) if index.isValid() else None)

    def leaveEvent(self, ev):
        self._set_hover(None)
        super().leaveEvent(ev)

    def setRows(self, rows, empty_text="Nothing to show yet"):
        self._empty = empty_text
        if len(rows) == self._model.rowCount() and rows:
            # Same shape (typical for live updates): rewrite in place, no relayout.
            for row, (primary, secondary, value, payload) in enumerate(rows):
                item = self._model.item(row)
                item.setData(primary, ROLE_PRIMARY)
                item.setData(secondary, ROLE_SECONDARY)
                item.setData(float(value), ROLE_VALUE)
                self._payloads[row] = payload
            self.viewport().update()
            return
        selected = self.selectedPayload()
        self._model.clear()
        self._payloads = []
        for primary, secondary, value, payload in rows:
            item = QStandardItem()
            item.setEditable(False)
            item.setData(primary, ROLE_PRIMARY)
            item.setData(secondary, ROLE_SECONDARY)
            item.setData(float(value), ROLE_VALUE)
            item.setData(len(self._payloads), ROLE_ROW)
            self._payloads.append(payload)
            self._model.appendRow(item)
        if selected is not None:
            self.selectPayload(selected)
        self.viewport().update()

    def selectedPayload(self):
        sel = self.selectionModel().selectedIndexes() if self.selectionModel() else []
        return self.payload(sel[0]) if sel else None

    def selectPayload(self, key):
        for row, payload in enumerate(self._payloads):
            if payload == key:
                self.setCurrentIndex(self._model.index(row, 0))
                return True
        self.clearSelection()
        return False

    def setLinked(self, key):
        if key != self.linked_key:
            self.linked_key = key
            if key is not None:
                for row, payload in enumerate(self._payloads):
                    if payload == key:
                        self.scrollTo(self._model.index(row, 0))
                        break
            self.viewport().update()

    def paintEvent(self, ev):
        super().paintEvent(ev)
        if self._model.rowCount() == 0:
            p = QPainter(self.viewport())
            f = QFont(self.font())
            f.setPixelSize(12)
            p.setFont(f)
            p.setPen(QColor(theme.MUTED))
            p.drawText(QRectF(self.viewport().rect()).adjusted(16, 28, -16, -16),
                       Qt.AlignHCenter | Qt.AlignTop | Qt.TextWordWrap, self._empty)


class DetailPanel(Card):
    """Inspector for the last sound: ratios, cents, just-intonation match, dissonance."""

    replay = Signal()

    KEYS = ("Cents", "12-TET", "Just ratio", "Dissonance", "Shared partials")

    def __init__(self, parent=None):
        super().__init__("inspector", parent)
        self.kind = QLabel()
        self.kind.setObjectName("detailKind")
        self.header.addWidget(self.kind, 0, Qt.AlignVCenter)
        self._last = None

        self.stack = QStackedWidget()
        empty = QLabel("Click a plot, a result or a \u25b6 button to inspect the sound here.")
        empty.setObjectName("emptyText")
        empty.setWordWrap(True)
        empty.setAlignment(Qt.AlignCenter)
        self.stack.addWidget(empty)

        page = QWidget()
        col = QVBoxLayout(page)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(8)
        self.big = QLabel()
        self.big.setFont(mono_font(15, bold=True))
        self.big.setTextInteractionFlags(Qt.TextSelectableByMouse)
        col.addWidget(self.big)
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(5)
        self.values = {}
        for row, key in enumerate(self.KEYS):
            k = QLabel(key)
            k.setObjectName("detailKey")
            grid.addWidget(k, row, 0, Qt.AlignLeft | Qt.AlignVCenter)
            v = QLabel()
            v.setFont(mono_font(9))
            v.setTextFormat(Qt.RichText)
            v.setTextInteractionFlags(Qt.TextSelectableByMouse)
            if key == "Dissonance":
                cell = QHBoxLayout()
                cell.setSpacing(8)
                cell.addWidget(v, 0)
                self.bar = DissBar(70, 5)
                cell.addWidget(self.bar, 0, Qt.AlignVCenter)
                cell.addStretch(1)
                grid.addLayout(cell, row, 1)
            else:
                grid.addWidget(v, row, 1)
            self.values[key] = v
        grid.setColumnStretch(1, 1)
        col.addLayout(grid)
        self.play = Button("Play again", "ph.play-fill", kind="play", height=30,
                           tooltip="Replay this sound  (Space)")
        self.play.clicked.connect(self.replay.emit)
        col.addWidget(self.play, 0, Qt.AlignLeft)
        self.stack.addWidget(page)
        self.body.addWidget(self.stack)
        self.setMinimumHeight(240)

    def _fill(self, kind, big, cents, tet, just, diss, shared):
        self.kind.setText(kind)
        self.big.setText(big)
        self.values["Cents"].setText(cents)
        self.values["12-TET"].setText(tet)
        self.values["Just ratio"].setText(just)
        if diss is None:
            self.values["Dissonance"].setText(f"<span style='color:{theme.MUTED}'>\u2014</span>")
            self.bar.setValue(0.0)
        else:
            self.values["Dissonance"].setText(
                f"<span style='color:{diss_color(diss).name()}'>{diss:.3f}</span>")
            self.bar.setValue(diss)
        self.values["Shared partials"].setText(
            f"<span style='color:{theme.MUTED}'>\u2014</span>" if shared is None else str(shared))
        self.stack.setCurrentIndex(1)

    @staticmethod
    def _just(ratio):
        jr = just_ratio(ratio)
        if jr is None or abs(jr[2]) > 12:
            return f"<span style='color:{theme.MUTED}'>none within 12\u00a2</span>"
        return f"{jr[0]}/{jr[1]} &nbsp;<span style='color:{theme.MUTED}'>{cents_text(jr[2])}</span>"

    def show_interval(self, ratio, diss, shared):
        self._last = ("show_interval", ratio, diss, shared)
        self._fill("INTERVAL", f"1 : {format_ratio(ratio, fixed=True)}",
                   f"{ratio_to_cents(ratio):.1f}\u00a2",
                   ratio_to_interval_name(ratio), self._just(ratio), diss, shared)

    def show_triad(self, rb, rc, diss, shared):
        self._last = ("show_triad", rb, rc, diss, shared)
        prop = triad_proportion(rb, rc)
        if prop:
            just = (f"{prop[0]} : {prop[1]} : {prop[2]} &nbsp;<span style='color:{theme.MUTED}'>"
                    f"{cents_text(prop[3])}, {cents_text(prop[4])}</span>")
        else:
            just = f"<span style='color:{theme.MUTED}'>no small whole-number chord</span>"
        self._fill("TRIAD",
                   f"1 : {format_ratio(rb, fixed=True)} : {format_ratio(rc, fixed=True)}",
                   f"{ratio_to_cents(rb):.0f}\u00a2 \u00b7 {ratio_to_cents(rc):.0f}\u00a2",
                   f"{ratio_to_interval_name(rb)} \u00b7 {ratio_to_interval_name(rc)}",
                   just, diss, shared)

    def show_note(self, ratio):
        self._last = ("show_note", ratio)
        self._fill("NOTE", f"A \u00d7 {format_ratio(ratio, fixed=True)}",
                   f"{ratio_to_cents(ratio):.1f}\u00a2",
                   ratio_to_interval_name(ratio), self._just(ratio), None, None)

    def show_voice(self, letter, source):
        self._last = ("show_voice", letter, source)
        self._fill(f"VOICE {letter}", f"{letter} \u00d7 1.000", "0\u00a2", "unison",
                   f"<span style='color:{theme.MUTED}'>{source}</span>", None, None)

    def refresh(self):
        """Re-render with the current palette."""
        if self._last is not None:
            getattr(self, self._last[0])(*self._last[1:])
