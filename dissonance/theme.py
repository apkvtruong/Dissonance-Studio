"""Colour palettes, the stylesheet and small drawing helpers.

apply_palette() rebinds the colour names (BLUE, TEXT, ...), so other modules
read them as ``theme.BLUE`` rather than importing them.
"""

from __future__ import annotations

import ctypes
import sys
import tempfile
from pathlib import Path

import numpy as np

from PySide6.QtCore import QPointF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPalette, QPen

import pyqtgraph as pg

try:
    import qtawesome as qta
except Exception:  # pragma: no cover - icons fall back to text glyphs
    qta = None


DARK_PALETTE = dict(
    BASE="#11111b", MANTLE="#181825", SURFACE="#1e1e2e",
    PANEL="#313244", LINE="#26263a", BORDER="#45475a", TEXT="#cdd6f4",
    SUBTEXT="#a6adc8", MUTED="#6c7086", BLUE="#89b4fa",
    YELLOW="#f9e2af", GREEN="#a6e3a1", RED="#f38ba8",
    CMAP="magma", PLOT_LW=2.0, GRID_ALPHA=0.12,
    MARKER_EDGE="#ffffff", TICK_LEVEL=2,
    VOICE_A="#5aa9ff", VOICE_B="#ff8a3d", VOICE_C="#3ddc97",
)

# Okabe-Ito colourblind-safe accents on soft greys; figure exports still render on white.
PAPER_PALETTE = dict(
    BASE="#e1e3e7", MANTLE="#ebecef", SURFACE="#f2f3f5",
    PANEL="#cdd0d6", LINE="#d2d5da", BORDER="#868b94", TEXT="#24262b",
    SUBTEXT="#3a3d44", MUTED="#686d75", BLUE="#0072b2",
    YELLOW="#d55e00", GREEN="#009e73", RED="#b22222",
    CMAP="viridis", PLOT_LW=1.6, GRID_ALPHA=0.25,
    MARKER_EDGE="#24262b", TICK_LEVEL=0,
    VOICE_A="#0072b2", VOICE_B="#d55e00", VOICE_C="#009e73",
)

# Declared explicitly so static analysis sees them; apply_palette() rebinds them.
BASE = DARK_PALETTE["BASE"]
MANTLE = DARK_PALETTE["MANTLE"]
SURFACE = DARK_PALETTE["SURFACE"]
PANEL = DARK_PALETTE["PANEL"]
LINE = DARK_PALETTE["LINE"]
BORDER = DARK_PALETTE["BORDER"]
TEXT = DARK_PALETTE["TEXT"]
SUBTEXT = DARK_PALETTE["SUBTEXT"]
MUTED = DARK_PALETTE["MUTED"]
BLUE = DARK_PALETTE["BLUE"]
YELLOW = DARK_PALETTE["YELLOW"]
GREEN = DARK_PALETTE["GREEN"]
RED = DARK_PALETTE["RED"]
CMAP = DARK_PALETTE["CMAP"]
PLOT_LW = DARK_PALETTE["PLOT_LW"]
GRID_ALPHA = DARK_PALETTE["GRID_ALPHA"]
MARKER_EDGE = DARK_PALETTE["MARKER_EDGE"]
TICK_LEVEL = DARK_PALETTE["TICK_LEVEL"]

# Blue / orange / green: the most separable Okabe-Ito triple, colour-blind safe.
VOICE_COLORS = {k: DARK_PALETTE[f"VOICE_{k}"] for k in "ABC"}
CURRENT_PALETTE = DARK_PALETTE


def apply_palette(palette):
    """Rebind the module-level colour names; widgets then re-read them."""
    global CURRENT_PALETTE
    CURRENT_PALETTE = palette
    globals().update(palette)
    VOICE_COLORS.update({k: palette[f"VOICE_{k}"] for k in "ABC"})


def is_dark():
    return CURRENT_PALETTE is DARK_PALETTE


QSS = """
* {{ outline: none; }}

QWidget {{
    color: {TEXT};
}}
QMainWindow, QDialog {{ background: {BASE}; }}
QLabel, QCheckBox, QStackedWidget, #plain {{ background: transparent; }}

#cardTitle  {{ font-size: 10px; font-weight: 700; color: {MUTED}; letter-spacing: 1.6px; }}
#fieldLabel {{ font-size: 11px; color: {SUBTEXT}; font-weight: 600; }}
#hint       {{ font-size: 11px; color: {MUTED}; }}
#statusText {{ font-size: 12px; color: {SUBTEXT}; }}
#emptyText  {{ font-size: 12px; color: {MUTED}; padding: 18px; }}
#errorText  {{ font-size: 11px; color: {RED}; }}
#appTitle   {{ font-size: 15px; font-weight: 700; color: {TEXT}; }}
#viewTitle  {{ font-size: 13px; font-weight: 700; color: {TEXT}; }}
#detailKey  {{ font-size: 11px; color: {MUTED}; }}
#detailKind {{ font-size: 10px; font-weight: 700; color: {BLUE}; letter-spacing: 1.6px; }}
#vsep       {{ background: {PANEL}; }}
#pianoHz    {{ font-family: "Cascadia Mono", "Consolas", monospace; font-size: 13px;
               font-weight: 600; color: {TEXT}; }}
#pianoHover {{ font-family: "Cascadia Mono", "Consolas", monospace; font-size: 11px;
               color: {SUBTEXT}; }}

#card {{
    background: {MANTLE};
    border: 1px solid {LINE};
    border-radius: 14px;
}}

QLineEdit, QComboBox, QDoubleSpinBox, QSpinBox {{
    background: {SURFACE};
    border: 1px solid {PANEL};
    border-radius: 8px;
    padding: 5px 9px;
    color: {TEXT};
    selection-background-color: {BLUE};
    selection-color: {BASE};
}}
QLineEdit:hover, QComboBox:hover, QDoubleSpinBox:hover, QSpinBox:hover {{ border-color: {BORDER}; }}
QLineEdit:focus, QComboBox:focus, QDoubleSpinBox:focus, QSpinBox:focus {{ border-color: {BLUE}; }}
QLineEdit[invalid="true"] {{ border-color: {RED}; }}

/* Drawn here rather than by the platform style, whose box vanished into the dark cards. */
QCheckBox {{ spacing: 8px; }}
QCheckBox:disabled {{ color: {MUTED}; }}
QCheckBox::indicator {{
    width: 14px; height: 14px;
    border: 2px solid {MUTED};
    border-radius: 5px;
    background: {SURFACE};
}}
QCheckBox::indicator:hover {{ border-color: {SUBTEXT}; }}
QCheckBox::indicator:focus {{ border-color: {BLUE}; }}
QCheckBox::indicator:checked {{
    border-color: {BLUE}; background: {BLUE}; image: url("__CHECK__");
}}
QCheckBox::indicator:checked:hover {{ border-color: {BLUE_HOVER}; background: {BLUE_HOVER}; }}
QCheckBox::indicator:checked:focus {{ border-color: {TEXT}; }}
QCheckBox::indicator:disabled {{ border-color: {BORDER}; background: transparent; }}
QCheckBox::indicator:checked:disabled {{
    border-color: {PANEL}; background: {PANEL}; image: url("__CHECK_DISABLED__");
}}

QComboBox::drop-down {{ border: none; width: 24px; background: transparent; }}
QComboBox::down-arrow {{
    image: url("__CHEVRON__");
    width: 14px; height: 14px; margin-right: 8px;
}}
QComboBox::down-arrow:hover {{ image: url("__CHEVRON_HOVER__"); }}
QComboBox QAbstractItemView {{
    background: {SURFACE};
    border: 1px solid {PANEL};
    border-radius: 8px;
    padding: 4px;
    selection-background-color: {PANEL};
    selection-color: {BLUE};
    outline: none;
}}

QPushButton {{
    background: {SURFACE};
    border: 1px solid {PANEL};
    border-radius: 8px;
    padding: 5px 12px;
    color: {TEXT};
}}
QPushButton:hover  {{ background: {PANEL}; border-color: {BORDER}; }}
QPushButton:pressed {{ background: {BORDER}; }}

QScrollArea {{ border: none; background: transparent; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px 2px 2px 0; }}
QScrollBar::handle:vertical {{ background: {PANEL}; border-radius: 4px; min-height: 36px; }}
QScrollBar::handle:vertical:hover {{ background: {BORDER}; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 0 2px 2px 2px; }}
QScrollBar::handle:horizontal {{ background: {PANEL}; border-radius: 4px; min-width: 36px; }}
QScrollBar::handle:horizontal:hover {{ background: {BORDER}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

QListView {{ background: transparent; border: none; }}

QSlider {{ background: transparent; }}
QSlider::groove:horizontal {{ height: 4px; background: {PANEL}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {BLUE}; border-radius: 2px; }}
QSlider::handle:horizontal {{
    background: {TEXT}; width: 12px; height: 12px; margin: -4px 0; border-radius: 6px;
}}
QSlider::handle:horizontal:hover {{ background: {BLUE}; }}

QSplitter::handle {{ background: transparent; }}
QSplitter::handle:hover {{ background: {PANEL}; }}

QToolTip {{
    background: {SURFACE}; color: {TEXT}; border: 1px solid {PANEL};
    padding: 6px 8px; border-radius: 6px;
}}
"""


def _stroke_png(name, color, width, points):
    """Render a round-capped polyline in *color* to a temp PNG; returns a QSS-friendly path.
    The colour is in *name* so a theme switch can't reuse a cached icon."""
    path = Path(tempfile.gettempdir()) / name
    img = QImage(28, 28, QImage.Format_ARGB32)
    img.fill(Qt.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    pen = QPen(QColor(color))
    pen.setWidthF(width)
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    p.setPen(pen)
    p.drawPolyline(points)
    p.end()
    img.save(str(path))
    return path.as_posix()


def _chevron(color, hover=False):
    """The combo box arrow (see _stroke_png)."""
    name = f"dissonance_chevron_{color.lstrip('#')}_{'hover' if hover else 'idle'}.png"
    return _stroke_png(name, color, 3.0, [QPointF(8, 11), QPointF(14, 18), QPointF(20, 11)])


def _check_mark(color):
    """The check box indicator's tick (see _stroke_png)."""
    return _stroke_png(f"dissonance_check_{color.lstrip('#')}.png", color, 4.0,
                       [QPointF(6, 14.5), QPointF(11.5, 20), QPointF(22, 8)])


def build_qss(palette=None):
    pal = dict(palette or CURRENT_PALETTE)
    pal["BLUE_HOVER"] = QColor(pal["BLUE"]).lighter(112).name()
    return (QSS.format(**pal)
               .replace("__CHEVRON__", _chevron(pal["SUBTEXT"]))
               .replace("__CHEVRON_HOVER__", _chevron(pal["BLUE"], hover=True))
               .replace("__CHECK_DISABLED__", _check_mark(pal["MUTED"]))
               .replace("__CHECK__", _check_mark(pal["BASE"])))


_FONTS = {}


def mono_font(size=12, bold=False):
    # Font matching (exactMatch) is slow, and list rows ask for these on every paint.
    f = _FONTS.get((size, bold))
    if f is None:
        f = QFont("Cascadia Mono")
        if not f.exactMatch():
            f = QFont("Consolas")
        f.setPointSize(size)
        f.setBold(bold)
        _FONTS[(size, bold)] = f
    return QFont(f)


def mix(a, b, t):
    """Linear blend of two colours (t = 0 gives a, 1 gives b)."""
    a, b = QColor(a), QColor(b)
    t = min(max(float(t), 0.0), 1.0)
    return QColor.fromRgbF(a.redF() + (b.redF() - a.redF()) * t,
                           a.greenF() + (b.greenF() - a.greenF()) * t,
                           a.blueF() + (b.blueF() - a.blueF()) * t,
                           a.alphaF() + (b.alphaF() - a.alphaF()) * t)


def with_alpha(color, alpha):
    c = QColor(color)
    c.setAlphaF(float(np.clip(alpha, 0.0, 1.0)))
    return c


def diss_color(value):
    """Green (consonant) -> yellow -> red (dissonant)."""
    v = float(np.clip(value, 0.0, 1.0))
    if v <= 0.45:
        return mix(GREEN, YELLOW, v / 0.45)
    return mix(YELLOW, RED, (v - 0.45) / 0.55)


GLYPHS = {"ph.play-fill": "\u25b6", "ph.pause-fill": "\u275a\u275a", "ph.stop-fill": "\u25a0",
          "ph.x": "\u2715", "ph.sun": "\u263c", "ph.moon": "\u263e", "ph.check-circle": "\u2713",
          "ph.warning-circle": "!", "ph.info": "i",
          "ph.caret-left": "\u2039", "ph.caret-right": "\u203a"}
_ICON_CACHE = {}


def icon_pixmap(name, color, size, dpr=1.0):
    """A qtawesome icon rendered at *size* logical px, cached per colour."""
    if qta is None or not name:
        return None
    key = (name, QColor(color).name(QColor.HexArgb), size, round(dpr, 2))
    pm = _ICON_CACHE.get(key)
    if pm is None:
        try:
            pm = qta.icon(name, color=QColor(color)).pixmap(QSize(size, size), dpr)
        except Exception:
            pm = None
        _ICON_CACHE[key] = pm
    return pm


def draw_icon(p, name, color, rect, size):
    """Draw icon *name* centred in *rect*; falls back to a text glyph."""
    pm = icon_pixmap(name, color, size, p.device().devicePixelRatioF())
    if pm is not None and not pm.isNull():
        x = rect.center().x() - size / 2
        y = rect.center().y() - size / 2
        p.drawPixmap(QPointF(round(x), round(y)), pm)
        return
    glyph = GLYPHS.get(name)
    if glyph:
        p.setPen(QColor(color))
        p.drawText(rect, Qt.AlignCenter, glyph)


def style_title_bar(window):
    """Colour the native Windows title bar to match the theme (Windows 11; dark mode on 10)."""
    if sys.platform != "win32":
        return
    try:
        hwnd = ctypes.c_void_p(int(window.winId()))
        dwm = ctypes.windll.dwmapi

        def put(attr, value):
            v = ctypes.c_int(value)
            dwm.DwmSetWindowAttribute(hwnd, ctypes.c_uint(attr), ctypes.byref(v),
                                      ctypes.sizeof(v))

        def colorref(hex_color):
            c = QColor(hex_color)
            return c.red() | (c.green() << 8) | (c.blue() << 16)

        put(20, 1 if is_dark() else 0)          # DWMWA_USE_IMMERSIVE_DARK_MODE
        put(35, colorref(BASE))                 # DWMWA_CAPTION_COLOR
        put(36, colorref(TEXT))                 # DWMWA_TEXT_COLOR
        put(34, colorref(LINE))                 # DWMWA_BORDER_COLOR
    except Exception:
        pass


def apply_app_theme(app, palette_dict):
    """Switch the whole application over to *palette_dict*."""
    font = QFont(app.font())
    font.setFamilies(["Segoe UI Variable Display", "Segoe UI", "Inter", "sans-serif"])
    font.setPixelSize(13)
    if app.font() != font:
        app.setFont(font)
    apply_palette(palette_dict)
    pg.setConfigOptions(antialias=True, background=MANTLE, foreground=TEXT)

    qp = app.palette()
    for role, color in ((QPalette.Window, BASE), (QPalette.Base, SURFACE),
                        (QPalette.AlternateBase, MANTLE), (QPalette.Text, TEXT),
                        (QPalette.WindowText, TEXT), (QPalette.Button, SURFACE),
                        (QPalette.ButtonText, TEXT), (QPalette.Highlight, BLUE),
                        (QPalette.HighlightedText, BASE), (QPalette.ToolTipBase, SURFACE),
                        (QPalette.ToolTipText, TEXT), (QPalette.PlaceholderText, MUTED)):
        qp.setColor(role, QColor(color))
    app.setPalette(qp)
    app.setStyleSheet(build_qss(palette_dict))
