"""3D dissonance surface (OpenGL), with a placeholder when OpenGL is unavailable."""

from __future__ import annotations

import math
import time

import numpy as np

from PySide6.QtCore import (QAbstractAnimation, QEasingCurve, QTimer, QVariantAnimation, Qt,
                            Signal)
from PySide6.QtGui import QColor, QFont, QSurfaceFormat, QVector3D, QVector4D
from PySide6.QtWidgets import QLabel

import pyqtgraph as pg

try:
    import pyqtgraph.opengl as gl
    HAS_GL = True
except Exception:  # pragma: no cover - depends on local OpenGL support
    gl = None
    HAS_GL = False

from . import theme
from .music import ratio_to_interval_name
from .plots import theme_cmap, to_unit
from .theme import diss_color, VOICE_COLORS, with_alpha
from .widgets import Tween


if HAS_GL:

    from OpenGL import GL as _GL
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

    # Markers are drawn without depth testing so a consonant valley stays
    # visible even when a taller ridge sits between it and the camera.
    ALWAYS_ON_TOP = {
        _GL.GL_DEPTH_TEST: False,
        _GL.GL_BLEND: True,
        _GL.GL_ALPHA_TEST: False,
        _GL.GL_CULL_FACE: False,
        'glBlendFunc': (_GL.GL_SRC_ALPHA, _GL.GL_ONE_MINUS_SRC_ALPHA),
    }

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

    class SurfaceView(gl.GLViewWidget):
        """OpenGL dissonance surface with ray-cast click-to-play and a hover probe."""

        picked = Signal(float, float)
        hoveredTriad = Signal(object)

        Z_SCALE = 1.1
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
            self._dots = None
            self._text = []
            self._press = None
            self._x = self._y = self._z = None
            self._sx = self._sy = None
            self._zs = self._zs_raw = None
            self._last_set = 0.0
            self._lo, self._hi = 0.0, 1.0
            self._cmap = theme_cmap()
            self.lit = False
            self._hl = None
            self._playing = None
            self._hover_pos = None
            self._tri = (np.array([]), np.array([]))
            self._tri_pts = np.zeros((0, 3), dtype=np.float32)
            self._snap = self._press_snap = None

            self._marks = {}
            for key, size in (("probe", 10.0), ("hl", 18.0), ("play", 16.0)):
                item = gl.GLScatterPlotItem(pos=np.zeros((1, 3), dtype=np.float32), size=size,
                                            color=(1, 1, 1, 1), pxMode=True)
                item.setGLOptions(ALWAYS_ON_TOP)
                item.setDepthValue(20)
                item.setVisible(False)
                self.addItem(item)
                self._marks[key] = item

            self._readout = QLabel(self)
            self._readout.setAttribute(Qt.WA_TransparentForMouseEvents)
            self._readout.setTextFormat(Qt.RichText)
            self._readout.hide()

            self._hover_timer = QTimer(self)
            self._hover_timer.setSingleShot(True)
            self._hover_timer.setInterval(16)
            self._hover_timer.timeout.connect(self._probe)

            self._morph = QVariantAnimation(self)
            self._morph.setDuration(180)
            self._morph.setEasingCurve(QEasingCurve.OutCubic)
            self._morph.setStartValue(0.0)
            self._morph.setEndValue(1.0)
            self._morph.valueChanged.connect(self._morph_step)
            self._morph_from = self._morph_to = None

            self._cam = QVariantAnimation(self)
            self._cam.setDuration(650)
            self._cam.setEasingCurve(QEasingCurve.InOutCubic)
            self._cam.setStartValue(0.0)
            self._cam.setEndValue(1.0)
            self._cam.valueChanged.connect(self._cam_step)
            self._cam_from = self._cam_to = None

            self._pulse = QVariantAnimation(self)
            self._pulse.setDuration(1100)
            self._pulse.setStartValue(0.0)
            self._pulse.setEndValue(1.0)
            self._pulse.setLoopCount(-1)
            self._pulse.valueChanged.connect(self._pulse_step)
            self._play_alpha = Tween(self, 0.0, 300, self._style_playing)

            self.setMouseTracking(True)
            self.apply_palette()

        def apply_palette(self):
            """Background/grid/colormap only; call setData again to recolour."""
            self.setBackgroundColor(QColor(theme.MANTLE))
            g = QColor(theme.BORDER)
            g.setAlpha(110)
            self._grid.setColor(g)
            self._walls.setData(color=with_alpha(theme.BORDER, 0.35).getRgbF())
            self._cmap = theme_cmap()
            for t in self._text:
                t.setData(color=QColor(theme.TEXT if getattr(t, "is_title", False)
                                       else theme.SUBTEXT))
            self._readout.setStyleSheet(
                f"QLabel {{ background: {with_alpha(theme.SURFACE, 0.94).name(QColor.HexArgb)};"
                f" border: 1px solid {theme.PANEL}; border-radius: 6px; padding: 5px 8px; }}")
            self._marks["probe"].setData(color=QColor(theme.TEXT).getRgbF())
            self._marks["hl"].setData(color=with_alpha(theme.BLUE, 0.9).getRgbF())
            self._style_playing()
            if self._zs_raw is not None:
                self._show_z(self._zs_raw)

        # ── data ───────────────────────────────────────────────────────────

        def setData(self, x, y, z, tri_x, tri_y, tri_z, animate=False, coarse=False):
            # Dragging a partial refreshes the surface many times a second; a lighter mesh keeps up.
            step = max(1, -(-len(x) // 90)) if coarse else max(1, len(x) // 140)
            xs, ys = x[::step], y[::step]
            zs = np.ascontiguousarray(z[::step, ::step], dtype=np.float32)
            same = (self._zs_raw is not None and self._zs_raw.shape == zs.shape
                    and np.allclose(self._sx, xs) and np.allclose(self._sy, ys))
            # Updates arriving faster than a morph (dragging a partial) just replace the mesh.
            now = time.monotonic()
            animate = animate and now - self._last_set > 0.25
            self._last_set = now
            self._x, self._y, self._z = x, y, z
            self._sx, self._sy = xs, ys
            self._lo, self._hi = float(z.min()), float(z.max())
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
                    np.asarray(tri_z) * self.Z_SCALE + 0.012,
                ]).astype(np.float32)
                self._tri = (np.asarray(tri_x), np.asarray(tri_y))
                self._tri_pts = pts
                c = np.array(QColor(theme.YELLOW).getRgbF(), dtype=np.float32)
                if self._dots is None:
                    self._dots = gl.GLScatterPlotItem(pos=pts, size=14.0, pxMode=True,
                                                      color=np.tile(c, (len(pts), 1)))
                    self._dots.setGLOptions(ALWAYS_ON_TOP)
                    self._dots.setDepthValue(10)
                    self.addItem(self._dots)
                else:
                    self._dots.setData(pos=pts, color=np.tile(c, (len(pts), 1)))
                self._dots.setVisible(True)
            else:
                self._tri = (np.array([]), np.array([]))
                self._tri_pts = np.zeros((0, 3), dtype=np.float32)
                if self._dots is not None:
                    self._dots.setVisible(False)
            self._rebuild_labels(x, y)
            self._refresh_markers()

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
        def _wall_lines(cls):
            """Segments of the two back walls (x = -1 and y = -1) and their vertical edges."""
            top = cls.Z_SCALE
            seg = []
            for z in cls.Z_TICKS[1:]:
                z *= top
                seg += [(-1, -1, z), (1, -1, z), (-1, -1, z), (-1, 1, z)]
            for x, y in ((-1, -1), (1, -1), (-1, 1)):
                seg += [(x, y, 0), (x, y, top)]
            return np.array(seg, dtype=np.float32)

        @staticmethod
        def _ratio_ticks(lo, hi):
            """Round ratios across [lo, hi], about five of them."""
            raw = (hi - lo) / 5
            step = next((s for s in (0.05, 0.1, 0.2, 0.25, 0.5, 1.0, 2.0) if s >= raw), 5.0)
            first = math.ceil(lo / step - 1e-9) * step
            return np.arange(first, hi + 1e-9, step)

        def _rebuild_labels(self, x, y):
            if not hasattr(gl, 'GLTextItem'):
                return
            items = []          # (position, text, is_title)
            # Floor ticks go on the front edges (the camera starts on the +x, +y side), so
            # the surface never stands between them and the edge they label.
            for v in self._ratio_ticks(x[0], x[-1]):
                items.append(((float(to_unit([v], x)[0]), 1.1, 0.0), f"{v:g}", False))
            for v in self._ratio_ticks(y[0], y[-1]):
                items.append(((1.1, float(to_unit([v], y)[0]), 0.0), f"{v:g}", False))
            for z in self.Z_TICKS[1:]:     # 0 is the floor, where the C axis starts
                items.append(((1.06, -1.06, z * self.Z_SCALE), f"{z:g}", False))
            items += [((-0.3, 1.34, 0.0), "Voice B Ratio (B / A)", True),
                      ((1.6, 0.05, 0.0), "Voice C Ratio (C / A)", True),
                      ((1.06, -1.06, self.Z_SCALE + 0.18), "Sensory Dissonance", True)]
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
            bi = int(np.argmin(np.abs(self._x - bx)))
            ci = int(np.argmin(np.abs(self._y - cy)))
            return np.array([[float(to_unit([bx], self._x)[0]), float(to_unit([cy], self._y)[0]),
                              float(self._z[bi, ci]) * self.Z_SCALE + 0.014]], dtype=np.float32)

        def setHighlight(self, bc):
            self._hl = bc
            self._refresh_markers()

        def setPlaying(self, bc):
            if bc is None:
                self._play_alpha.to(0.0, 420)
                return
            self._playing = bc
            self._refresh_markers()
            self._play_alpha.to(1.0, 120)

        def _refresh_markers(self):
            hl = self._marks["hl"]
            target = self._snap if self._snap is not None else self._hl
            pt = self._point(*target) if target is not None else None
            if pt is not None:
                hl.setData(pos=pt)
                hl.setVisible(True)
                if self._pulse.state() != QAbstractAnimation.Running:
                    self._pulse.start()
            else:
                hl.setVisible(False)
                self._pulse.stop()
            if self._playing is not None:
                pt = self._point(*self._playing)
                if pt is not None:
                    self._marks["play"].setData(pos=pt)

        def _pulse_step(self, t):
            s = math.sin(math.pi * float(t))
            self._marks["hl"].setData(size=16 + 10 * s,
                                      color=with_alpha(theme.BLUE, 0.95 - 0.5 * s).getRgbF())

        def _style_playing(self):
            a = self._play_alpha.value
            item = self._marks["play"]
            on = a > 0.01 and self._playing is not None
            item.setVisible(on)
            if on:
                item.setData(color=with_alpha(theme.GREEN, a).getRgbF())

        # ── picking and hover ──────────────────────────────────────────────

        def mousePressEvent(self, ev):
            self._press = ev.position()
            self._press_snap = self._snap
            self._hide_probe()
            super().mousePressEvent(ev)

        def mouseReleaseEvent(self, ev):
            super().mouseReleaseEvent(ev)
            if self._press is None or ev.button() != Qt.LeftButton:
                self._press = None
                return
            delta = ev.position() - self._press
            self._press = None
            if abs(delta.x()) > 4 or abs(delta.y()) > 4:
                return
            if self._press_snap is not None:
                self.picked.emit(*self._press_snap)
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

        def leaveEvent(self, ev):
            self._hover_pos = None
            self._hide_probe()
            super().leaveEvent(ev)

        def _hide_probe(self):
            self._marks["probe"].setVisible(False)
            self._readout.hide()
            self._set_snap(None)

        def _set_snap(self, snap):
            if snap != self._snap:
                self._snap = snap
                self.hoveredTriad.emit(snap)
                self._refresh_markers()

        def _nearest_triad(self, pos):
            """The best triad whose marker is within SNAP_PX of widget point *pos*."""
            if not len(self._tri_pts):
                return None
            w, h = self.width(), self.height()
            viewport = self.getViewport()
            mvp = self.projectionMatrix(viewport, viewport) * self.viewMatrix()
            best, best_d = None, float(self.SNAP_PX)
            for k, (gx, gy, gz) in enumerate(self._tri_pts):
                v = mvp.map(QVector4D(float(gx), float(gy), float(gz), 1.0))
                if v.w() <= 0:
                    continue
                sx = (v.x() / v.w() + 1.0) * 0.5 * w
                sy = (1.0 - v.y() / v.w()) * 0.5 * h
                d = math.hypot(sx - pos.x(), sy - pos.y())
                if d <= best_d:
                    best, best_d = (float(self._tri[0][k]), float(self._tri[1][k])), d
            return best

        def _probe(self):
            pos = self._hover_pos
            snap = self._nearest_triad(pos) if pos is not None else None
            self._set_snap(snap)
            hit = snap if snap is not None else (
                self._raycast(pos.x(), pos.y()) if pos is not None else None)
            if hit is None:
                self._hide_probe()
                return
            bx, cy = hit
            self._marks["probe"].setData(pos=self._point(bx, cy))
            self._marks["probe"].setVisible(True)
            d = float(self._z[int(np.argmin(np.abs(self._x - bx))),
                              int(np.argmin(np.abs(self._y - cy)))])
            self._readout.setText(
                f"<div style='font-family:Consolas;font-size:11px;line-height:140%'>"
                f"<b style='color:{VOICE_COLORS['B']}'>B {bx:.3f}</b> &nbsp;"
                f"<b style='color:{VOICE_COLORS['C']}'>C {cy:.3f}</b><br>"
                f"<span style='color:{theme.SUBTEXT}'>{ratio_to_interval_name(bx)} \u00b7 "
                f"{ratio_to_interval_name(cy)}</span><br>"
                f"<span style='color:{diss_color(d).name()}'>diss {d:.3f}</span></div>")
            self._readout.adjustSize()
            x = pos.x() + 16
            y = pos.y() - self._readout.height() - 10
            if x + self._readout.width() > self.width() - 6:
                x = pos.x() - self._readout.width() - 16
            if y < 6:
                y = pos.y() + 18
            self._readout.move(int(x), int(y))
            self._readout.show()
            self._readout.raise_()

        def _raycast(self, px, py):
            if self._zs is None:
                return None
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
            direction /= length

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
            return float(np.clip(gx[i], self._x[0], self._x[-1])), \
                float(np.clip(gy[i], self._y[0], self._y[-1]))

        # ── camera ─────────────────────────────────────────────────────────

        def resetView(self, animate=True):
            target = dict(SURFACE_CAMERA)
            center = _pan_center(**target)
            if not animate or not self.isVisible():
                self._cam.stop()
                self.setCameraPosition(**target)
                self.opts['center'] = pg.Vector(center)
                self.update()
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
            self.update()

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
