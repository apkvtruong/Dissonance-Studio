"""3D dissonance surface (OpenGL), with a placeholder when OpenGL is unavailable."""

from __future__ import annotations

import math
import time

import numpy as np

from PySide6.QtCore import (QAbstractAnimation, QEasingCurve, QEvent, QPointF, QTimer, Qt,
                            Signal)
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QSurfaceFormat, QVector3D, QVector4D
from PySide6.QtWidgets import QLabel, QWidget

import pyqtgraph as pg

try:
    import pyqtgraph.opengl as gl
    HAS_GL = True
except Exception:  # pragma: no cover - depends on local OpenGL support
    gl = None
    HAS_GL = False

from . import theme
from .music import ratio_to_interval_name
from .plots import MarkerMixin, progress_animation, ratio_ticks, theme_cmap, to_unit
from .theme import diss_color, VOICE_COLORS, with_alpha


def raw_height_ref(z, levels=None):
    """Raw dissonance drawn at the full scene height, for the raw surface (the normalized
    one already spans 0..1): the top of a sweep's fixed *levels*, so every frame shares one
    height scale, else the surface's own peak. Always positive, so a flat or all-zero
    surface still has a usable scale."""
    candidates = [] if levels is None else [levels[1]]
    candidates.append(np.max(z) if np.size(z) else 0.0)
    for v in candidates:
        v = float(v)
        if math.isfinite(v) and v > 0.0:
            return v
    return 1.0


def raw_ticks(lo, hi, target=5):
    """Round values across [lo, hi] at any magnitude (plots.nice_ticks rounds to six decimals,
    which would flatten a raw surface whose values are far below 1)."""
    lo, hi = float(lo), float(hi)
    if not (math.isfinite(lo) and math.isfinite(hi)):
        return []
    span = hi - lo
    if span <= 0:
        return [lo]
    mag = 10.0 ** math.floor(math.log10(span / target))
    step = 0.0
    for m in (1, 2, 2.5, 5, 10):
        step = m * mag
        if span / step <= target + 1:
            break
    if not step > 0:
        return [lo]
    first, last = math.ceil(lo / step - 1e-9), math.floor(hi / step + 1e-9)
    return [float(f"{k * step:.12g}") for k in range(first, last + 1)]


def format_raw(v, digits=5):
    """A raw dissonance in a few significant digits, so a tiny nonzero value never reads 0."""
    s = f"{float(v) + 0.0:.{digits}g}"
    if "e" in s:
        mantissa, exponent = s.split("e")
        s = f"{mantissa}e{int(exponent)}"
    return s


if HAS_GL:

    from pyqtgraph.opengl import MeshData as _MeshData

    def _vertex_normals(self, indexed=None):
        """MeshData.vertexNormals without its Python loop per vertex (seconds on a 260x260 grid).

        Same result: each vertex normal is the normalised sum of its faces' normals.
        """
        if self._vertexNormals is None:
            face_norms = self.faceNormals()
            idx = self.faces().ravel().astype(np.intp)
            n = self._vertexes.shape[0]
            acc = np.column_stack([np.bincount(idx, weights=np.repeat(face_norms[:, c], 3),
                                               minlength=n) for c in range(3)])
            length = np.sqrt((acc ** 2).sum(axis=1, keepdims=True))
            with np.errstate(invalid="ignore", divide="ignore"):
                acc = np.where(length > 0, acc / length, 0.0)
            self._vertexNormals = acc.astype(np.float32)
        if indexed is None:
            return self._vertexNormals
        if indexed == "faces":
            return self._vertexNormals[self.faces()]
        raise Exception("Invalid indexing mode. Accepts: None, 'faces'")

    _MeshData.vertexNormals = _vertex_normals

    SURFACE_CAMERA = dict(distance=4.2, elevation=40.0, azimuth=68.0)
    # On-screen only: the look-at offset a middle-button drag would give, as
    # (right, down) in world units. Exports set their own centre and crop.
    SURFACE_PAN = (-0.08, 0.3)

    class _SurfaceMarkerOverlay(QWidget):
        def __init__(self, parent):
            super().__init__(parent)
            self.setAttribute(Qt.WA_TransparentForMouseEvents)
            self.setAttribute(Qt.WA_TranslucentBackground)
            self.dots = []
            self.probe = self.hover = self.play = None
            self.ring_size, self.ring_alpha, self.play_alpha = 22.0, 0.95, 0.0
            self.hide()

        def set_markers(self, dots, probe, hover, play, ring_size, ring_alpha, play_alpha):
            self.dots, self.probe = dots, probe
            self.hover, self.play = hover, play
            self.ring_size = ring_size
            self.ring_alpha = ring_alpha
            self.play_alpha = play_alpha
            self.setVisible(bool(dots) or probe is not None or hover is not None
                            or (play is not None and play_alpha > 0.01))
            self.update()

        def set_ring(self, ring_size, ring_alpha):
            self.ring_size = ring_size
            self.ring_alpha = ring_alpha
            self.update()

        def paintEvent(self, ev):
            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            scale = self.devicePixelRatioF()
            painter.setPen(QPen(QColor("#ffffff"), 1.4 / scale))
            painter.setBrush(QColor(theme.YELLOW))
            radius = 6.3 / scale
            for point in self.dots:
                painter.drawEllipse(point, radius, radius)
            if self.hover is not None:
                painter.setBrush(Qt.NoBrush)
                pen_width = 2.4 / scale
                painter.setPen(QPen(with_alpha(theme.BLUE, self.ring_alpha), pen_width))
                radius = (self.ring_size / scale - pen_width) / 2.0
                painter.drawEllipse(self.hover, radius, radius)
            if self.probe is not None:
                painter.setPen(Qt.NoPen)
                painter.setBrush(theme.BLUE)
                radius = 7.5 / scale
                painter.drawEllipse(self.probe, radius, radius)
            if self.play is not None and self.play_alpha > 0.01:
                painter.setPen(Qt.NoPen)
                painter.setBrush(with_alpha(theme.GREEN, self.play_alpha))
                radius = 7.5 / scale
                painter.drawEllipse(self.play, radius, radius)
            painter.end()

    def _pan_center(distance, elevation, azimuth):
        """Look-at point GLViewWidget.pan(..., 'view-upright') would give for SURFACE_PAN."""
        el, az = math.radians(elevation), math.radians(azimuth)
        cam = QVector3D(distance * math.cos(el) * math.cos(az),
                        distance * math.cos(el) * math.sin(az), distance * math.sin(el))
        look = -cam
        up = QVector3D(0, 0, 1)
        right = QVector3D.crossProduct(up, look).normalized()
        down = QVector3D.crossProduct(right, up).normalized()
        dx, dy = SURFACE_PAN
        return right * dx + down * dy

    class SurfaceView(MarkerMixin, gl.GLViewWidget):
        """OpenGL dissonance surface with ray-cast click-to-play and a hover probe."""

        picked = Signal(float, float)
        hoveredTriad = Signal(object)

        Z_SCALE = 1.1
        REF_LINES = 24
        SNAP_PX = 12

        def __init__(self, parent=None):
            super().__init__(parent)
            fmt = QSurfaceFormat(self.format())
            fmt.setSamples(4)
            self.setFormat(fmt)
            self.setCameraPosition(**SURFACE_CAMERA)
            self.opts['fov'] = 50
            self.opts['center'] = pg.Vector(_pan_center(**SURFACE_CAMERA))

            self._grid = gl.GLGridItem()
            self._grid.setSize(2.0, 2.0)
            self._grid.setSpacing(0.2, 0.2)
            self.addItem(self._grid)
            # Back walls with a line per dissonance tick, so heights can be read off.
            self._walls = gl.GLLinePlotItem(pos=self._wall_lines(), mode='lines', width=1.0,
                                            antialias=True)
            self.addItem(self._walls)

            self._surface = None
            # The pinned reference surface (faint wireframe) and its data in reference units.
            self._ref_surface = None
            self._ref_data = None
            self._vs_ref = False
            self._text = []
            self._press = None
            self._x = self._y = self._z = None
            self._sx = self._sy = None
            # _zs_raw is the surface in height units (dissonance / _href); _href is 1 unless
            # the surface is raw, where raw_height_ref maps it back onto the 0..1 scale.
            self._zs = self._zs_raw = None
            self._last_set = 0.0
            self._lo, self._hi = 0.0, 1.0
            self._raw, self._href, self._vscale = False, 1.0, 1.0
            self._wall_key = self.Z_TICKS[1:]
            self.lit = False
            self._hover_pos = None
            self._probe_ratio = None
            self._tri = (np.array([]), np.array([]))
            self._tri_pts = np.zeros((0, 3), dtype=np.float32)
            self._dot_positions = []
            self._dot_positions_dirty = True

            self._marker_overlay = _SurfaceMarkerOverlay(self)
            self._marker_overlay.setGeometry(self.rect())
            self._marker_overlay.raise_()
            self._readout = QLabel(self)
            self._readout.setAttribute(Qt.WA_TransparentForMouseEvents)
            self._readout.setTextFormat(Qt.RichText)
            self._readout.hide()

            self._hover_timer = QTimer(self)
            self._hover_timer.setSingleShot(True)
            self._hover_timer.setTimerType(Qt.PreciseTimer)
            self._hover_timer.setInterval(8)
            self._hover_timer.timeout.connect(self._probe)

            self._morph = progress_animation(self, 320, self._morph_step, QEasingCurve.OutCubic)
            self._morph_from = self._morph_to = None

            self._cam = progress_animation(self, 650, self._cam_step, QEasingCurve.InOutCubic)
            self._cam_from = self._cam_to = None

            self._init_markers(self.hoveredTriad)

            self.setMouseTracking(True)
            self.apply_palette()

        def apply_palette(self):
            """Re-read the active palette; call setData again to recolour the triad markers."""
            self.setBackgroundColor(QColor(theme.MANTLE))
            g = QColor(theme.BORDER)
            g.setAlpha(110)
            self._grid.setColor(g)
            self._walls.setData(color=with_alpha(theme.BORDER, 0.35).getRgbF())
            self._cmap = theme_cmap()
            for t in self._text:
                t.setData(color=QColor(theme.TEXT if t.is_title else theme.SUBTEXT))
            if self._ref_data is not None:
                self._refresh_reference()
            self._readout.setStyleSheet(
                f"QLabel {{ background: {with_alpha(theme.SURFACE, 0.94).name(QColor.HexArgb)};"
                f" border: 1px solid {theme.PANEL}; border-radius: 6px; padding: 5px 8px; }}")
            self._refresh_markers()
            if self._zs_raw is not None:
                self._show_z(self._zs_raw)

        # ── data ───────────────────────────────────────────────────────────

        def setData(self, x, y, z, tri_x, tri_y, tri_z, animate=False, coarse=False,
                    levels=None, raw_dissonance=False, value_scale=1.0, vs_reference=False):
            """*levels* fixes the colour range (a running sweep); by default it spans *z*.

            With *raw_dissonance*, *z*, *tri_z* and *levels* are raw values: the surface is
            drawn at the usual height (see raw_height_ref) and the height axis and hover
            show the raw numbers. *value_scale* (raw / normalized) only tints the hover.

            With *vs_reference* the values are measured against a pinned reference's peak
            (1.0): the height axis then reaches at least 1 and grows to hold a surface above it.
            """
            self._vs_ref = bool(vs_reference)
            raw = bool(raw_dissonance) or self._vs_ref
            href = raw_height_ref(z, levels) if raw else 1.0
            if self._vs_ref:
                href = max(1.0, href, float(np.max(z)))
                value_scale = href
            # Dragging a partial refreshes the surface many times a second; a lighter mesh keeps up.
            step = max(1, -(-len(x) // 90)) if coarse else max(1, len(x) // 140)
            xs, ys = x[::step], y[::step]
            zs = z[::step, ::step] / href if raw else z[::step, ::step]
            zs = np.ascontiguousarray(zs, dtype=np.float32)
            same = (self._zs_raw is not None and self._zs_raw.shape == zs.shape
                    and raw == self._raw
                    and np.allclose(self._sx, xs) and np.allclose(self._sy, ys))
            # Updates arriving faster than a morph (dragging a partial) just replace the mesh.
            now = time.monotonic()
            animate = animate and now - self._last_set > 0.25
            self._last_set = now
            self._x, self._y, self._z = x, y, z
            self._sx, self._sy = xs, ys
            self._raw, self._href = raw, href
            self._vscale = (float(value_scale) if math.isfinite(value_scale) and value_scale > 0
                            else 1.0)
            lo, hi = (tuple(levels) if levels is not None
                      else (float(z.min()), float(z.max())))
            self._lo, self._hi = (lo / href, hi / href) if raw else (lo, hi)
            if animate and same:
                self._morph_from, self._morph_to = self._zs_raw.copy(), zs
                self._morph.stop()
                self._morph.start()
            else:
                self._morph.stop()
                self._show_z(zs)

            if len(tri_x):
                pts = np.column_stack([
                    to_unit(np.asarray(tri_x), x),
                    to_unit(np.asarray(tri_y), y),
                    self._scene_z(np.asarray(tri_z)) + 0.012,
                ]).astype(np.float32)
                self._tri = (np.asarray(tri_x), np.asarray(tri_y))
                self._tri_pts = pts
            else:
                self._tri = (np.array([]), np.array([]))
                self._tri_pts = np.zeros((0, 3), dtype=np.float32)
            self._dot_positions_dirty = True
            self._refresh_height_axis()
            self._rebuild_labels(x, y)
            self._refresh_reference()
            self._refresh_markers()

        def setReference(self, x, y, z):
            """Show the pinned surface (*z* in reference units, on its own *x* and *y*) as a
            faint wireframe over the live one; None clears it."""
            self._ref_data = None if z is None else (np.asarray(x), np.asarray(y),
                                                     np.asarray(z, dtype=float))
            self._refresh_reference()

        def _refresh_reference(self):
            if self._ref_data is None or self._sx is None:
                if self._ref_surface is not None:
                    self._ref_surface.setVisible(False)
                return
            x, y, z = self._ref_data
            # A display mesh of about REF_LINES lines each way, however fine the data is.
            ki, kj = max(1, len(x) // self.REF_LINES), max(1, len(y) // self.REF_LINES)
            x, y, z = x[::ki], y[::kj], z[::ki, ::kj]
            nx = to_unit(x, self._x).astype(np.float32)
            ny = to_unit(y, self._y).astype(np.float32)
            zs = (z * self.Z_SCALE / self._href).astype(np.float32)
            gx, gy = np.meshgrid(nx, ny, indexing="ij")
            pts = np.stack([gx, gy, zs], axis=-1)
            # Each grid edge as one segment, for GL 'lines' mode.
            seg = np.concatenate([
                np.stack([pts[:-1, :], pts[1:, :]], axis=2).reshape(-1, 3),
                np.stack([pts[:, :-1], pts[:, 1:]], axis=2).reshape(-1, 3)])
            color = with_alpha(theme.TEXT, 0.45).getRgbF()
            if self._ref_surface is None:
                self._ref_surface = gl.GLLinePlotItem(pos=seg, color=color, mode='lines',
                                                      width=1.0, antialias=True,
                                                      glOptions='translucent')
                self._ref_surface.setDepthValue(5)
                self.addItem(self._ref_surface)
            else:
                self._ref_surface.setData(pos=seg, color=color)
            self._ref_surface.setVisible(True)

        def _scene_z(self, d):
            """Scene height of dissonance *d* (raw in raw mode)."""
            return (d / self._href if self._raw else d) * self.Z_SCALE

        def _show_z(self, zs):
            self._zs_raw = zs
            self._zs = zs * self.Z_SCALE
            colors = self._cmap.map((zs - self._lo) / max(self._hi - self._lo, 1e-9), mode='float')
            colors = np.ascontiguousarray(colors.reshape(-1, 4).astype(np.float32))
            nx = to_unit(self._sx, self._x).astype(np.float32)
            ny = to_unit(self._sy, self._y).astype(np.float32)
            if self._surface is None:
                self._surface = gl.GLSurfacePlotItem(
                    x=nx, y=ny, z=self._zs, colors=colors,
                    shader='shaded' if self.lit else None, smooth=True, glOptions='opaque')
                self.addItem(self._surface)
            else:
                self._surface.setData(x=nx, y=ny, z=self._zs, colors=colors)

        def setLit(self, on):
            self.lit = bool(on)
            if self._surface is not None:
                self._surface.setShader('shaded' if self.lit else None)

        def _morph_step(self, t):
            if self._morph_from is None:
                return
            t = float(t)
            self._show_z(self._morph_from + (self._morph_to - self._morph_from) * t)

        Z_TICKS = (0.0, 0.25, 0.5, 0.75, 1.0)

        @classmethod
        def _wall_lines(cls, ticks=None):
            """Segments of the two back walls (x = -1 and y = -1) and their vertical edges,
            with a line at each of *ticks* (fractions of the full height)."""
            top = cls.Z_SCALE
            seg = []
            for z in (cls.Z_TICKS[1:] if ticks is None else ticks):
                z *= top
                seg += [(-1, -1, z), (1, -1, z), (-1, -1, z), (-1, 1, z)]
            for x, y in ((-1, -1), (1, -1), (-1, 1)):
                seg += [(x, y, 0), (x, y, top)]
            return np.array(seg, dtype=np.float32)

        def _height_ticks(self):
            """(fraction of the full height, label) for each height tick above the floor."""
            if not self._raw:
                return [(z, f"{z:g}") for z in self.Z_TICKS[1:]]
            return [(v / self._href, format_raw(v))
                    for v in raw_ticks(0.0, self._href, 4) if v > 0]

        def _refresh_height_axis(self):
            """Move the wall lines to the height ticks (raw ticks follow the data)."""
            key = tuple(f for f, _ in self._height_ticks())
            if key != self._wall_key:
                self._wall_key = key
                self._walls.setData(pos=self._wall_lines(key))

        def _rebuild_labels(self, x, y):
            if not hasattr(gl, 'GLTextItem'):
                return
            items = []          # (position, text, is_title)
            # Floor ticks go on the front edges (the camera starts on the +x, +y side), so
            # the surface never stands between them and the edge they label.
            for v in ratio_ticks(x[0], x[-1], 3):
                items.append(((float(to_unit([v], x)[0]), 1.1, 0.0), f"{v:g}", False))
            for v in ratio_ticks(y[0], y[-1], 3):
                items.append(((1.1, float(to_unit([v], y)[0]), 0.0), f"{v:g}", False))
            for z, text in self._height_ticks():     # 0 is the floor, where the C axis starts
                items.append(((1.06, -1.06, z * self.Z_SCALE), text, False))
            items += [((-0.3, 1.34, 0.0), "Voice B Ratio (B / A)", True),
                      ((1.6, 0.05, 0.0), "Voice C Ratio (C / A)", True),
                      ((1.06, -1.06, self.Z_SCALE + 0.18),
                       "Sensory Dissonance (\u00d7 reference peak)" if self._vs_ref
                       else "Sensory Dissonance (Raw)" if self._raw else "Sensory Dissonance",
                       True)]
            tick_font, title_font = QFont("Segoe UI", 8), QFont("Segoe UI", 9)
            for k, (pos, text, title) in enumerate(items):
                pos = np.array(pos, dtype=np.float32)
                color = QColor(theme.TEXT if title else theme.SUBTEXT)
                font = title_font if title else tick_font
                if k < len(self._text):
                    self._text[k].setData(pos=pos, text=text, color=color, font=font)
                    self._text[k].setVisible(True)
                else:
                    t = gl.GLTextItem(pos=pos, text=text, color=color, font=font)
                    self.addItem(t)
                    self._text.append(t)
                self._text[k].is_title = title
            for t in self._text[len(items):]:
                t.setVisible(False)

        # ── markers ────────────────────────────────────────────────────────

        def _point(self, bx, cy):
            if self._z is None:
                return None
            tri_x, tri_y = self._tri
            matches = np.flatnonzero((np.isclose(tri_x, bx, rtol=0, atol=1e-9)
                                      & np.isclose(tri_y, cy, rtol=0, atol=1e-9)))
            if matches.size:
                return self._tri_pts[matches[:1]].copy()

            def bracket(axis, value):
                if len(axis) == 1:
                    return 0, 0, 0.0
                hi = int(np.clip(np.searchsorted(axis, value, side="right"), 1, len(axis) - 1))
                lo = hi - 1
                span = axis[hi] - axis[lo]
                return lo, hi, float(np.clip((value - axis[lo]) / span, 0.0, 1.0))

            x0, x1, tx = bracket(self._sx, bx)
            y0, y1, ty = bracket(self._sy, cy)
            z00, z10 = self._zs[x0, y0], self._zs[x1, y0]
            z01, z11 = self._zs[x0, y1], self._zs[x1, y1]
            height = ((1 - tx) * (1 - ty) * z00 + tx * (1 - ty) * z10
                      + (1 - tx) * ty * z01 + tx * ty * z11)
            return np.array([[float(to_unit([bx], self._x)[0]), float(to_unit([cy], self._y)[0]),
                              float(height) + 0.014]],
                            dtype=np.float32)

        def _refresh_markers(self):
            target = self._snap if self._snap is not None else self._hl
            mvp = self._view_projection()
            if self._dot_positions_dirty:
                self._dot_positions = ([self._project_point(point, mvp)
                                        for point in self._tri_pts]
                                       if mvp is not None else [])
                self._dot_positions = [point for point in self._dot_positions
                                       if point is not None]
                self._dot_positions_dirty = False
            probe = (self._screen_point(*self._probe_ratio, mvp=mvp)
                     if self._probe_ratio is not None else None)
            hover = self._screen_point(*target, mvp=mvp) if target is not None else None
            if hover is not None:
                if self._pulse.state() != QAbstractAnimation.Running:
                    self._pulse.start()
            else:
                self._pulse.stop()
            play = (self._screen_point(*self._playing, mvp=mvp)
                    if self._playing is not None else None)
            self._marker_overlay.set_markers(
                self._dot_positions, probe, hover, play, getattr(self, "_ring_size", 22.0),
                getattr(self, "_ring_alpha", 0.9), self._play_alpha.value)

        def _view_projection(self):
            if self.width() <= 0 or self.height() <= 0:
                return None
            viewport = self.getViewport()
            return self.projectionMatrix(viewport, viewport) * self.viewMatrix()

        def _project_point(self, point, mvp):
            v = mvp.map(QVector4D(*(float(c) for c in point), 1.0))
            if v.w() <= 0:
                return None
            return QPointF((v.x() / v.w() + 1.0) * 0.5 * self.width(),
                           (1.0 - v.y() / v.w()) * 0.5 * self.height())

        def _screen_point(self, bx, cy, mvp=None):
            pt = self._point(bx, cy)
            if pt is None:
                return None
            mvp = self._view_projection() if mvp is None else mvp
            return None if mvp is None else self._project_point(pt[0], mvp)

        def _pulse_step(self, t):
            s = math.sin(math.pi * float(t))
            self._ring_size = 22 + 8 * s
            self._ring_alpha = 0.95 - 0.5 * s
            self._marker_overlay.set_ring(self._ring_size, self._ring_alpha)

        def _style_playing(self):
            self._refresh_markers()

        # ── picking and hover ──────────────────────────────────────────────

        def mousePressEvent(self, ev):
            self._press = ev.position()
            super().mousePressEvent(ev)

        def mouseReleaseEvent(self, ev):
            super().mouseReleaseEvent(ev)
            if self._press is None or ev.button() != Qt.LeftButton:
                self._press = None
                return
            delta = ev.position() - self._press
            self._press = None
            if abs(delta.x()) > 4 or abs(delta.y()) > 4:
                self._hide_probe()
                return
            snap = self._nearest_triad(ev.position())
            if snap is not None:
                self.picked.emit(*snap)
                return
            hit = self._raycast(ev.position().x(), ev.position().y())
            if hit is not None:
                self.picked.emit(hit[0], hit[1])

        def mouseMoveEvent(self, ev):
            super().mouseMoveEvent(ev)
            if ev.buttons() == Qt.NoButton:
                self._hover_pos = ev.position()
                if not self._hover_timer.isActive():
                    self._hover_timer.start()
            else:
                if self._probe_ratio is not None or self._snap is not None:
                    self._hide_probe()
                self._dot_positions_dirty = True
                self._refresh_markers()

        def resizeEvent(self, ev):
            super().resizeEvent(ev)
            overlay = getattr(self, "_marker_overlay", None)
            if overlay is not None:
                overlay.setGeometry(self.rect())
                self._dot_positions_dirty = True
                self._refresh_markers()

        def leaveEvent(self, ev):
            self._hover_pos = None
            self._hide_probe()
            super().leaveEvent(ev)

        def _hide_probe(self):
            self._probe_ratio = None
            self._readout.hide()
            self._set_snap(None)
            self._refresh_markers()

        def _nearest_triad(self, pos):
            """The best triad whose marker is within SNAP_PX of widget point *pos*."""
            if not len(self._tri_pts):
                return None
            mvp = self._view_projection()
            if mvp is None:
                return None
            best, best_d = None, float(self.SNAP_PX)
            for k in range(len(self._tri_pts)):
                projected = self._project_point(self._tri_pts[k], mvp)
                if projected is None:
                    continue
                d = math.hypot(projected.x() - pos.x(), projected.y() - pos.y())
                if d <= best_d:
                    best, best_d = (float(self._tri[0][k]), float(self._tri[1][k])), d
            return best

        def _probe(self):
            pos = self._hover_pos
            snap = self._nearest_triad(pos) if pos is not None else None
            hit = snap if snap is not None else (
                self._raycast(pos.x(), pos.y()) if pos is not None else None)
            if hit is None:
                self._hide_probe()
                return
            bx, cy = hit
            self._probe_ratio = (bx, cy)
            if snap != self._snap:
                self._set_snap(snap)
            else:
                self._refresh_markers()
            d = float(self._z[int(np.argmin(np.abs(self._x - bx))),
                              int(np.argmin(np.abs(self._y - cy)))])
            # Raw readouts show significant digits (a tiny value must not read 0.000); the
            # colour still follows the normalized value.
            shown, tint = (format_raw(d), d / self._vscale) if self._raw else (f"{d:.3f}", d)
            readout = (
                f"<div style='font-family:Consolas;font-size:11px;line-height:140%'>"
                f"<b style='color:{VOICE_COLORS['B']}'>B {bx:.3f}</b> &nbsp;"
                f"<b style='color:{VOICE_COLORS['C']}'>C {cy:.3f}</b><br>"
                f"<span style='color:{theme.SUBTEXT}'>{ratio_to_interval_name(bx)} \u00b7 "
                f"{ratio_to_interval_name(cy)}</span><br>"
                f"<span style='color:{diss_color(tint).name()}'>diss {shown}</span></div>")
            if self._readout.text() != readout:
                self._readout.setText(readout)
                self._readout.adjustSize()
            x = pos.x() + 16
            y = pos.y() - self._readout.height() - 10
            if x + self._readout.width() > self.width() - 6:
                x = pos.x() - self._readout.width() - 16
            if y < 6:
                y = pos.y() + 18
            self._readout.move(int(x), int(y))
            if not self._readout.isVisible():
                self._readout.show()
                self._readout.raise_()

        def _raycast(self, px, py):
            """(B ratio, C ratio) of the surface under widget point (px, py), or None."""
            hit = self._surface_hit(px, py)
            return None if hit is None else hit[1]

        def _ray(self, px, py):
            """(origin, unit direction, length) of the view ray through (px, py), or None."""
            w, h = self.width(), self.height()
            if w <= 0 or h <= 0:
                return None
            ndc_x = 2.0 * px / w - 1.0
            ndc_y = 1.0 - 2.0 * py / h
            try:
                viewport = self.getViewport()
                proj = self.projectionMatrix(viewport, viewport)
                mvp = proj * self.viewMatrix()
                inv, ok = mvp.inverted()
            except Exception:
                return None
            if not ok:
                return None

            def unproject(z):
                v = inv.map(QVector4D(ndc_x, ndc_y, z, 1.0))
                if v.w() == 0:
                    return None
                return np.array([v.x() / v.w(), v.y() / v.w(), v.z() / v.w()])

            a = unproject(-1.0)
            b = unproject(1.0)
            if a is None or b is None:
                return None
            direction = b - a
            length = float(np.linalg.norm(direction))
            if length <= 0:
                return None
            return a, direction / length, length

        def _surface_hit(self, px, py):
            """(scene point, (B ratio, C ratio)) where the ray first meets the surface."""
            if self._zs is None:
                return None
            ray = self._ray(px, py)
            if ray is None:
                return None
            a, direction, length = ray

            # Clip the ray to the surface's bounding box so the march stays fine
            zmax = float(self._zs.max())
            lo = np.array([-1.0, -1.0, -0.05])
            hi = np.array([1.0, 1.0, zmax + 0.05])
            with np.errstate(divide='ignore', invalid='ignore'):
                inv_d = 1.0 / direction
                t_lo = (lo - a) * inv_d
                t_hi = (hi - a) * inv_d
            t_lo = np.nan_to_num(t_lo, nan=-np.inf)
            t_hi = np.nan_to_num(t_hi, nan=np.inf)
            t_near = float(np.max(np.minimum(t_lo, t_hi)))
            t_far = float(np.min(np.maximum(t_lo, t_hi)))
            t_near = max(t_near, 0.0)
            t_far = min(t_far, length)
            if t_far <= t_near:
                return None

            ts = np.linspace(t_near, t_far, 2048)[:, None]
            pts = a[None, :] + direction[None, :] * ts

            sx, sy = self._sx, self._sy
            gx = (pts[:, 0] + 1.0) * 0.5 * (self._x[-1] - self._x[0]) + self._x[0]
            gy = (pts[:, 1] + 1.0) * 0.5 * (self._y[-1] - self._y[0]) + self._y[0]

            inside = ((pts[:, 0] >= -1.0) & (pts[:, 0] <= 1.0) &
                      (pts[:, 1] >= -1.0) & (pts[:, 1] <= 1.0))
            if not inside.any():
                return None

            ix = np.clip(np.searchsorted(sx, gx), 0, len(sx) - 1)
            iy = np.clip(np.searchsorted(sy, gy), 0, len(sy) - 1)
            surf = self._zs[ix, iy]
            below = inside & (pts[:, 2] <= surf)
            if not below.any():
                return None
            i = int(np.argmax(below))
            return pts[i], (float(np.clip(gx[i], self._x[0], self._x[-1])),
                            float(np.clip(gy[i], self._y[0], self._y[-1])))

        # ── camera ─────────────────────────────────────────────────────────

        def _zoom_anchor(self, px, py):
            """Scene point to zoom about: the surface under the mouse, or else where the
            mouse ray crosses the plane through the view centre that faces the camera,
            so the zoom follows the mouse over empty background too."""
            hit = self._surface_hit(px, py)
            if hit is not None:
                return hit[0]
            ray = self._ray(px, py)
            if ray is None:
                return None
            a, d, _ = ray
            c = self.opts['center']
            centre = np.array([c.x(), c.y(), c.z()])
            cam = self.cameraPosition()
            normal = np.array([cam.x(), cam.y(), cam.z()]) - centre
            denom = float(np.dot(d, normal))
            if abs(denom) < 1e-12:
                return None
            t = float(np.dot(centre - a, normal)) / denom
            return a + d * t if t > 0 else None

        def wheelEvent(self, ev):
            # Mouse wheel, two-finger trackpad scroll, and trackpad pinch (which Windows
            # sends as Ctrl + scroll) all zoom towards the cursor.
            dx, dy = ev.angleDelta().x(), ev.angleDelta().y()
            delta = dy if abs(dy) >= abs(dx) else dx
            if delta:
                pos = ev.position()
                self._zoom_at(pos.x(), pos.y(), 0.999 ** delta)
            ev.accept()

        def event(self, ev):
            # A pinch delivered as a native gesture rather than as Ctrl + scroll.
            if (ev.type() == QEvent.NativeGesture
                    and ev.gestureType() == Qt.ZoomNativeGesture):
                pos = ev.position()
                self._zoom_at(pos.x(), pos.y(), 1.0 / max(1.0 + ev.value(), 0.05))
                return True
            return super().event(ev)

        def _zoom_at(self, px, py, factor):
            """Scale the camera distance by *factor* (below 1 zooms in) about (px, py)."""
            d_max = SURFACE_CAMERA['distance']
            d_old = float(self.opts['distance'])
            d_new = min(d_old * factor, d_max)
            if d_new == d_old:
                return
            center = np.array([self.opts['center'].x(), self.opts['center'].y(),
                               self.opts['center'].z()])
            if d_new < d_old:
                # Zoom in about the point under the mouse: scaling the camera and its
                # look-at point towards it together keeps that point where it is on screen.
                anchor = self._zoom_anchor(px, py)
                if anchor is not None:
                    center = anchor + (center - anchor) * (d_new / d_old)
            else:
                # Zoom out back towards the default framing, reaching it at the default
                # distance, so a full zoom-out never leaves the surface off to one side.
                h = _pan_center(**SURFACE_CAMERA)
                home = np.array([h.x(), h.y(), h.z()])
                keep = (d_max - d_new) / (d_max - d_old) if d_old < d_max else 0.0
                center = home + (center - home) * keep
            self.opts['distance'] = d_new
            self.opts['center'] = pg.Vector(*center)
            self._dot_positions_dirty = True
            self.update()
            self._refresh_markers()
            self._hover_timer.start()

        def resetView(self, animate=True):
            target = dict(SURFACE_CAMERA)
            center = _pan_center(**target)
            if not animate or not self.isVisible():
                self._cam.stop()
                self.setCameraPosition(**target)
                self.opts['center'] = pg.Vector(center)
                self._dot_positions_dirty = True
                self.update()
                self._refresh_markers()
                return
            start_az = float(self.opts['azimuth'])
            # Take the short way round.
            d_az = ((target['azimuth'] - start_az + 180.0) % 360.0) - 180.0
            self._cam_from = (float(self.opts['distance']), float(self.opts['elevation']),
                              start_az, QVector3D(self.opts['center']))
            self._cam_to = (target['distance'], target['elevation'], start_az + d_az, center)
            self._cam.stop()
            self._cam.start()

        def _cam_step(self, t):
            if self._cam_from is None:
                return
            t = float(t)
            (d0, e0, a0, c0), (d1, e1, a1, c1) = self._cam_from, self._cam_to
            self.opts['distance'] = d0 + (d1 - d0) * t
            self.opts['elevation'] = e0 + (e1 - e0) * t
            self.opts['azimuth'] = a0 + (a1 - a0) * t
            self.opts['center'] = pg.Vector(c0 + (c1 - c0) * t)
            self._dot_positions_dirty = True
            self.update()
            self._refresh_markers()

else:  # pragma: no cover - fallback when OpenGL is unavailable

    class SurfaceView(QLabel):
        picked = Signal(float, float)
        hoveredTriad = Signal(object)

        def __init__(self, parent=None):
            super().__init__("3D surface unavailable \u2014 PyOpenGL could not be "
                             "initialised on this machine.", parent)
            self.setAlignment(Qt.AlignCenter)
            self.setObjectName("emptyText")

        def setData(self, *args, **kwargs):
            pass

        def setReference(self, x, y, z):
            pass

        def apply_palette(self):
            pass

        def resetView(self, animate=True):
            pass

        def setHighlight(self, bc):
            pass

        def setPlaying(self, bc):
            pass

        lit = False

        def setLit(self, on):
            pass
