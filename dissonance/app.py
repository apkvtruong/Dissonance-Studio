"""Application entry point."""

from __future__ import annotations

import ctypes
import sys

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication

from .main_window import MainWindow
from .theme import apply_app_theme, DARK_PALETTE, qta


def main(chord_lists=False):
    """Start the app; *chord_lists* adds the Chords tab (testing build)."""
    # Windows rounds the default 5 ms GIL hand-off up to its ~15 ms timer tick, which starves
    # the compute worker and the audio callback whenever the GUI is busy in Python.
    sys.setswitchinterval(0.0005)
    if sys.platform == "win32":
        # Own taskbar identity, so Windows shows this app's icon rather than Python's.
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("DissonanceStudio")
        except Exception:
            pass
    # pyqtgraph caches compiled shaders globally, so every GL widget must share one context group.
    QApplication.setAttribute(Qt.AA_ShareOpenGLContexts)
    # Styling a dialog's title bar gives it a native window; without this, Qt also makes its
    # siblings (the whole main window) native, which makes every repaint far slower.
    QApplication.setAttribute(Qt.AA_DontCreateNativeWidgetSiblings)
    app = QApplication(sys.argv)
    app.setApplicationName("Dissonance Studio")
    app.setStyle("Fusion")
    apply_app_theme(app, DARK_PALETTE)
    if qta is not None:
        app.setWindowIcon(qta.icon("ph.waves", color=QColor(DARK_PALETTE["BLUE"])))

    window = MainWindow(chord_lists=chord_lists)
    window.showMaximized()
    sys.exit(app.exec())
