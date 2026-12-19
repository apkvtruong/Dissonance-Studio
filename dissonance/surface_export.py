"""Publication export of the 3D surface."""

from __future__ import annotations

from functools import partial

import numpy as np

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (QColor, QFontMetricsF, QImage, QLinearGradient, QPainter,
                           QPen, QPixmap, QTextDocument, QVector4D)
from PySide6.QtWidgets import QApplication, QLabel

import pyqtgraph as pg

from .animation import add_caption, caption_height
from .export import (FIG_CMAPS, FIG_FONTS, FIG_LABEL_MODES, figure_font, FigureEditor,
                     leader_line, paint_image, SCREEN_DPI, triad_figure_label, write_device)
from .plots import nice_ticks, ratio_ticks, to_unit
from .surface import format_raw, gl, HAS_GL, raw_height_ref, raw_ticks

if HAS_GL:
    from PySide6 import QtOpenGL
    from OpenGL import GL as _GL


SURFACE_DEFAULTS = dict(
    title="", xlabel="Voice B Ratio (B / A)", ylabel="Voice C Ratio (C / A)",
    zlabel="Sensory Dissonance", cbar="Sensory Dissonance (Normalized)",
    font="Times New Roman", size=9.0, axis=0.8, cmap="viridis", shading=False,
    floor=True, zaxis=True, colorbar=True, markers=True, labels="None",
    hide_axes=False, zscale=1.1, azimuth=68.0, elevation=40.0, distance=4.2,
    width=6.0, height=4.5, dpi=600, fmt="pdf",
)
SURFACE_CAMERA_KEYS = ("azimuth", "elevation", "distance")


def _html_doc(html, font):
    doc = QTextDocument()
    doc.setDocumentMargin(0)
    doc.setDefaultFont(font)
    doc.setHtml(f"<span style='color:#000000'>{html}</span>")
    return doc


def _text_at(p, html, font, cx, cy, angle=0.0):
    """Draw rich text centred on (cx, cy), optionally rotated; returns its size."""
    doc = _html_doc(html, font)
    size = doc.size()
    p.save()
    p.translate(cx, cy)
    p.rotate(angle)
    p.translate(-size.width() / 2, -size.height() / 2)
    doc.drawContents(p)
    p.restore()
    return size


class SurfaceRenderer:
    """Offscreen GL scene for print: raster surface, vector annotations on top.

    GL text is painted straight onto the widget and never reaches an offscreen
    render, so every label is drawn afterwards with QPainter.
    """

    STEPS = 220

    def __init__(self, data):
        self.data = data
        self.view = gl.GLViewWidget()
        self.view.setAttribute(Qt.WA_DontShowOnScreen, True)
        self.view.resize(320, 240)
        self.view.show()
        QApplication.processEvents()
        self.view.setBackgroundColor(QColor("#ffffff"))
        # Wider than the on-screen 50 deg so the whole surface is always in frame; a
        # field-of-view change only scales the image, and it's cropped to fit anyway.
        self.view.opts['fov'] = 90
        self._key = None
        self._items = []
        self._snap = (None, None)
        self._ink = {}
        self._href = None

    def set_data(self, data):
        """Draw *data* from now on; caches are kept while the surface itself is unchanged."""
        same = (data.get("z_3d") is self.data.get("z_3d")
                and data.get("levels") == self.data.get("levels")
                and (bool(data.get("raw_dissonance")), bool(data.get("reference_scaled")))
                == (bool(self.data.get("raw_dissonance")),
                    bool(self.data.get("reference_scaled"))))
        self.data = data
        self._href = None
        if not same:
            self._key = None
            self._snap = (None, None)
            self._ink = {}

    @property
    def raw(self):
        """Whether the surface needs its own height scale and number format: raw dissonance,
        or reference-relative values reaching past 1."""
        return bool(self.data.get("raw_dissonance") or self.data.get("reference_scaled"))

    def height_ref(self):
        """Dissonance drawn at the full scene height: 1 for a normalized surface, and for a
        raw one the reference that brings its heights onto the same scale."""
        if not self.raw:
            return 1.0
        if self._href is None:
            self._href = raw_height_ref(self.data["z_3d"], self.data.get("levels"))
            if not self.data.get("raw_dissonance"):
                # Reference-relative: a frame may top the sweep's sampled levels.
                self._href = max(1.0, self._href, float(np.max(self.data["z_3d"])))
        return self._href

    def levels(self):
        """Colour range: fixed across a sweep's frames, else the surface's own."""
        levels = self.data.get("levels")
        z = self.data["z_3d"]
        return tuple(levels) if levels is not None else (float(z.min()), float(z.max()))

    def close(self):
        self.view.close()
        self.view.deleteLater()

    unit = staticmethod(to_unit)

    def _sync(self, st):
        key = (st["cmap"], st["shading"], st["floor"], round(st["zscale"], 4))
        if key != self._key:
            self._key = key
            for item in self._items:
                self.view.removeItem(item)
            self._items = []
            x, y, z = self.data["x_3d"], self.data["y_3d"], self.data["z_3d"]
            step = max(1, len(x) // self.STEPS)
            xs, ys = x[::step], y[::step]
            zs = z[::step, ::step]
            lo, hi = self.levels()
            if self.raw:
                # Heights and colours are worked out on the normalized scale.
                href = self.height_ref()
                zs, lo, hi = zs / href, lo / href, hi / href
            zs = np.ascontiguousarray(zs, dtype=np.float32)
            colors = pg.colormap.get(st["cmap"]).map(
                (zs - lo) / max(hi - lo, 1e-9), mode='float')
            surface = gl.GLSurfacePlotItem(
                x=self.unit(xs, x).astype(np.float32),
                y=self.unit(ys, y).astype(np.float32),
                z=zs * np.float32(st["zscale"]),
                colors=np.ascontiguousarray(colors.reshape(-1, 4).astype(np.float32)),
                shader='shaded' if st["shading"] else None,
                smooth=True, glOptions='opaque')
            self._items.append(surface)
            if st["floor"]:
                grid = gl.GLGridItem()
                grid.setSize(2.0, 2.0)
                grid.setSpacing(0.2, 0.2)
                grid.setColor(QColor(0, 0, 0, 70))
                self._items.append(grid)
            for item in self._items:
                self.view.addItem(item)
        self.view.setCameraPosition(distance=st["distance"], elevation=st["elevation"],
                                    azimuth=st["azimuth"])
        # Aim at mid-height so the surface, not the floor, is centred in frame.
        self.view.opts['center'] = pg.Vector(0, 0, 0.4 * st["zscale"])

    def _style_key(self, st):
        return (st["cmap"], st["shading"], st["floor"], st["zscale"],
                st["azimuth"], st["elevation"], st["distance"])

    def ink_box(self, st, aspect, data=None):
        """Fractions (x0, y0, x1, y1) of a full render that the surface occupies
        (the surface of *data*, if given, else the current one)."""
        if data is not None and data is not self.data:
            saved = self.data
            self.set_data(data)
            try:
                return self.ink_box(st, aspect)
            finally:
                self.set_data(saved)
        key = ("ink", self._style_key(st), round(aspect, 4))
        if self._ink.get(key) is None:
            self._sync(st)
            w = 960
            h = max(1, round(w / aspect))
            a = np.ascontiguousarray(self.view.renderToArray((w, h)))[:, :, :3]
            mask = (a < 245).any(axis=2)
            rows, cols = np.nonzero(mask.any(axis=1))[0], np.nonzero(mask.any(axis=0))[0]
            if not len(rows):
                box = (0.0, 0.0, 1.0, 1.0)
            else:
                # One probe pixel of slack each way so antialiased edges aren't clipped.
                box = (max(cols[0] - 1, 0) / w, max(rows[0] - 1, 0) / h,
                       min(cols[-1] + 2, w) / w, min(rows[-1] + 2, h) / h)
            self._ink = {key: box}
        return self._ink[key]

    def crop(self, st, W, H, x0, y0, cw, ch, supersample=False):
        """Render only the (x0, y0, cw, ch) window of a virtual W x H frame."""
        ss = 2 if supersample and cw * ch <= 12e6 else 1
        key = (self._style_key(st), W, H, x0, y0, cw, ch, ss)
        if self._snap[0] == key:
            return self._snap[1]
        self._sync(st)
        arr = self._render_region(W * ss, H * ss, x0 * ss, y0 * ss, cw * ss, ch * ss)
        img = QImage(arr.data, cw * ss, ch * ss, QImage.Format_ARGB32).copy()
        if ss > 1:
            img = img.scaled(cw, ch, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
        self._snap = (key, img)
        return img

    def _render_region(self, W, H, x0, y0, cw, ch, tex=1024, pad=256):
        # Same tiling as GLViewWidget.renderToArray, restricted to a sub-window.
        view = self.view
        view.makeCurrent()
        fbo = QtOpenGL.QOpenGLFramebufferObject(
            tex, tex, QtOpenGL.QOpenGLFramebufferObject.Attachment.CombinedDepthStencil,
            _GL.GL_TEXTURE_2D)
        out = np.full((ch, cw, 4), 255, dtype=np.ubyte)
        data = np.empty((tex, tex, 4), dtype=np.ubyte)
        try:
            for x in range(x0 - pad, x0 + cw - pad, tex - 2 * pad):
                for y in range(y0 - pad, y0 + ch - pad, tex - 2 * pad):
                    x2 = min(x + tex, x0 + cw + pad)
                    y2 = min(y + tex, y0 + ch + pad)
                    w2, h2 = x2 - x, y2 - y
                    fbo.bind()
                    _GL.glViewport(0, 0, w2, h2)
                    view.paint(region=(x, H - y - h2, w2, h2), viewport=(0, 0, W, H))
                    fbo.bind()
                    _GL.glReadPixels(0, 0, tex, tex, _GL.GL_BGRA, _GL.GL_UNSIGNED_BYTE, data)
                    flip = data[::-1]
                    out[y + pad - y0:y2 - pad - y0, x + pad - x0:x2 - pad - x0] = \
                        flip[-(h2 - pad):-pad, pad:w2 - pad]
        finally:
            fbo.release()
        return out

    def projector(self, st, w, h):
        """Map GL scene points to pixel positions in a w x h render."""
        self._sync(st)
        mvp = self.view.projectionMatrix((0, 0, w, h), (0, 0, w, h)) * self.view.viewMatrix()

        def project(px, py, pz):
            v = mvp.map(QVector4D(px, py, pz, 1.0))
            if v.w() <= 0:
                return None
            return QPointF((v.x() / v.w() + 1) * 0.5 * w, (1 - v.y() / v.w()) * 0.5 * h)

        return project


def paint_surface_figure(p, renderer, st, W, H, ppi, img_scale=1.0, final=False, lock=None):
    """Lay out title, surface and colour bar on a W x H px canvas at *ppi*.

    *lock* (a dict) holds an animation's layout still: the first frame stores it there
    and later frames reuse it. Its optional 'samples' (other frames' data) widen the
    surface's box to cover them too.
    """
    data = renderer.data
    pt = ppi / 72.0
    font = partial(figure_font, st, pt)
    black = QColor("#000000")
    axis_pen = QPen(black, st["axis"] * pt)
    tick_len, gap, m = 3.5 * pt, 2.5 * pt, 5 * pt
    tick_font = font()
    fm = QFontMetricsF(tick_font)
    p.fillRect(QRectF(0, 0, W, H), QColor("#ffffff"))

    top = m
    if st["title"].strip():
        title_h = _html_doc(st["title"], font(1.15)).size().height()
        _text_at(p, st["title"], font(1.15), W / 2, m + title_h / 2)
        top += title_h + m

    z = data["z_3d"]
    lo, hi = renderer.levels()
    raw, href = renderer.raw, renderer.height_ref()
    hide_axes = st.get("hide_axes", False)
    show_colorbar = st["colorbar"] and not hide_axes
    # Raw numbers can be far from 1, so they get their own ticks and significant-digit text.
    fmt = format_raw if raw else (lambda v: f"{v:g}")
    bar_w = 0.0
    if show_colorbar:
        bar_ticks = raw_ticks(lo, hi, 5) if raw else nice_ticks(lo, hi, 5)
        label_w = max(fm.horizontalAdvance(fmt(v)) for v in bar_ticks)
        bar_w = 9 * pt + tick_len + gap + label_w + m
        if st["cbar"].strip():
            bar_w += _html_doc(st["cbar"], font()).size().height() + gap

    bar_block = bar_w - m if show_colorbar else 0.0
    sep = 4 * gap if show_colorbar else 0.0
    area = QRectF(m, top, W - 2 * m - bar_block - sep, H - top - m)
    aspect = area.width() / max(area.height(), 1.0)
    if lock is not None and "box" in lock:
        box = lock["box"]
    else:
        box = renderer.ink_box(st, aspect)
        if lock is not None:
            for other in lock.get("samples", ()):
                b = renderer.ink_box(st, aspect, other)
                box = (min(box[0], b[0]), min(box[1], b[1]), max(box[2], b[2]),
                       max(box[3], b[3]))
            lock["box"] = box
    fx0, fy0, fx1, fy1 = box
    fw, fh = fx1 - fx0, fy1 - fy0

    def layout(T):
        """Fit the surface's bounding box into T: (box on page, virtual W, H, projector)."""
        Wv = min(T.width() / fw, T.height() * aspect / fh)
        Hv = Wv / aspect
        D = QRectF(0, 0, Wv * fw, Hv * fh)
        D.moveCenter(T.center())
        project = renderer.projector(st, Wv, Hv)
        off = D.topLeft() - QPointF(fx0 * Wv, fy0 * Hv)

        def P(gx, gy, gz):
            q = project(gx, gy, gz)
            return None if q is None else q + off

        return D, Wv, Hv, P

    def unit_dir(a, b):
        d = b - a
        n = (d.x() ** 2 + d.y() ** 2) ** 0.5 or 1.0
        return QPointF(d.x() / n, d.y() / n)

    th = fm.height()
    floor_axes = () if hide_axes else (
        ("x", data["x_3d"], st["xlabel"]),
        ("y", data["y_3d"], st["ylabel"]),
    )

    def scene(p, L, image, mark):
        """Surface, axes and markers laid out by *L*; *mark(rect)* records extent."""
        D, _, _, P = L
        if image is not None:
            p.drawImage(D, image)
        mark(D)
        p.setPen(axis_pen)
        p.setFont(tick_font)
        drawn = []

        def label(rect, flags, text):
            # Where two axes meet at a corner their end labels can collide; keep the first.
            if any(rect.intersects(r) for r in drawn):
                return
            drawn.append(rect)
            p.drawText(rect, flags, text)
            mark(rect)

        def title(html, cx, cy, angle):
            size = _text_at(p, html, font(), cx, cy, angle)
            r = np.radians(angle)
            hw = abs(np.cos(r)) * size.width() / 2 + abs(np.sin(r)) * size.height() / 2
            hh = abs(np.sin(r)) * size.width() / 2 + abs(np.cos(r)) * size.height() / 2
            mark(QRectF(cx - hw, cy - hh, 2 * hw, 2 * hh))

        # Floor axes: draw each along whichever edge sits nearer the viewer.
        centre = P(0, 0, 0) if not hide_axes else None
        used = {}
        picks = {}
        if not hide_axes:
            for along in ("x", "y"):
                edges = []
                for e in (-1.0, 1.0):
                    a = P(-1, e, 0) if along == "x" else P(e, -1, 0)
                    b = P(1, e, 0) if along == "x" else P(e, 1, 0)
                    if a is not None and b is not None:
                        edges.append(((a.y() + b.y()) / 2, e, a, b))
                if edges:
                    picks[along] = max(edges, key=lambda t: t[0])
        for along, values, axis_title in floor_axes:
            if along not in picks or centre is None:
                continue
            _, e, a, b = picks[along]
            used[along] = e
            # Where the two floor axes meet, both ticks would cross; skip them there.
            other = picks.get("y" if along == "x" else "x")
            corner = other[1] if other is not None else None
            p.setPen(axis_pen)
            p.drawLine(a, b)
            mid = (a + b) / 2
            out = unit_dir(centre, mid)
            extent = 0.0
            for v in ratio_ticks(float(values[0]), float(values[-1]), 5):
                u = float(renderer.unit([v], values)[0])
                if corner is not None and abs(u - corner) < 1e-6:
                    continue
                q = P(u, e, 0) if along == "x" else P(e, u, 0)
                if q is None:
                    continue
                p.drawLine(q, q + out * tick_len)
                text = f"{v:g}"
                tw = fm.horizontalAdvance(text)
                half = abs(out.x()) * tw / 2 + abs(out.y()) * th / 2
                c = q + out * (tick_len + gap + half)
                label(QRectF(c.x() - tw / 2, c.y() - th / 2, tw, th), Qt.AlignCenter, text)
                extent = max(extent, 2 * half)
            if axis_title.strip():
                angle = np.degrees(np.arctan2(b.y() - a.y(), b.x() - a.x()))
                if angle > 90:
                    angle -= 180
                elif angle <= -90:
                    angle += 180
                title_h = _html_doc(axis_title, font()).size().height()
                c = mid + out * (tick_len + gap + extent + gap + title_h / 2)
                title(axis_title, c.x(), c.y(), angle)

        # Vertical dissonance axis on the leftmost side corner: never the front corner
        # both floor axes meet at, never the back one where it would cross the surface.
        if not hide_axes and st["zaxis"] and centre is not None:
            ex, ey = used.get("x", -1.0), used.get("y", -1.0)
            sides = [(P(c[0], c[1], 0), c) for c in ((ey, -ex), (-ey, ex))]
            sides = [s for s in sides if s[0] is not None]
            cx, cy = min(sides, key=lambda s: s[0].x())[1] if sides else (ey, -ex)
            base, tip = P(cx, cy, 0), P(cx, cy, st["zscale"])
            if base is not None and tip is not None:
                side = -1.0 if base.x() <= centre.x() else 1.0
                p.setPen(axis_pen)
                p.drawLine(base, tip)
                widest = 0.0
                for v in (raw_ticks(0.0, href, 5) if raw else nice_ticks(0.0, 1.0, 5)):
                    q = P(cx, cy, v / href * st["zscale"])
                    if q is None:
                        continue
                    p.drawLine(q, q + QPointF(side * tick_len, 0))
                    if v == 0:
                        continue  # the floor corner already carries a floor-axis label
                    text = fmt(v)
                    tw = fm.horizontalAdvance(text)
                    widest = max(widest, tw)
                    x0 = q.x() - tick_len - gap - tw if side < 0 else q.x() + tick_len + gap
                    label(QRectF(x0, q.y() - th / 2, tw, th),
                          (Qt.AlignRight if side < 0 else Qt.AlignLeft) | Qt.AlignVCenter, text)
                if st["zlabel"].strip():
                    title_h = _html_doc(st["zlabel"], font()).size().height()
                    reach = tick_len + gap + widest + gap + title_h / 2
                    x = (min(base.x(), tip.x()) - reach) if side < 0 else (max(base.x(), tip.x()) + reach)
                    title(st["zlabel"], x, (base.y() + tip.y()) / 2, -90)

        # Best triads, drawn on top like the on-screen view.
        tx, ty = data["tri_vis"][0], data["tri_vis"][1]
        if (st["markers"] or st["labels"] != "None") and len(tx):
            bi = [int(np.argmin(np.abs(data["x_3d"] - b))) for b in tx]
            ci = [int(np.argmin(np.abs(data["y_3d"] - c))) for c in ty]
            ub = renderer.unit(tx, data["x_3d"])
            uc = renderer.unit(ty, data["y_3d"])
            label_font = font(0.75)
            rad = 2.5 * pt
            pts = [P(float(ub[k]), float(uc[k]), float(z[bi[k], ci[k]]) / href * st["zscale"])
                   for k in range(len(tx))]
            dots = [QRectF(q.x() - rad, q.y() - rad, 2 * rad, 2 * rad)
                    if q is not None and st["markers"] else None for q in pts]
            # Place the labels first: how each marker looks depends on whether it got one.
            # Up-right first, then the other corners; never over another label, another
            # triad's marker or an axis label. Triads come best first, so any left out
            # are the less consonant ones.
            boxes = [None] * len(pts)
            if st["labels"] != "None":
                for k, q in enumerate(pts):
                    if q is None:
                        continue
                    text = triad_figure_label(tx[k], ty[k], st["labels"], newline="<br>")
                    doc = _html_doc(text, label_font)
                    s = doc.size()
                    w_, h_, gap_ = s.width(), s.height(), 3 * pt
                    spots = [QRectF(q.x() + gap_, q.y() - h_ - 2 * pt, w_, h_),
                             QRectF(q.x() - gap_ - w_, q.y() - h_ - 2 * pt, w_, h_),
                             QRectF(q.x() + gap_, q.y() + 2 * pt, w_, h_),
                             QRectF(q.x() - gap_ - w_, q.y() + 2 * pt, w_, h_)]
                    blocks = drawn + [d for j, d in enumerate(dots) if d is not None and j != k]
                    box = next((b for b in spots
                                if not any(b.adjusted(-pt, 0, pt, 0).intersects(r)
                                           for r in blocks)), None)
                    if box is not None:
                        drawn.append(box.adjusted(-pt, 0, pt, 0))
                        boxes[k] = (box, doc)
            # When some labels didn't fit, unlabelled markers shrink and fade, so it's
            # clear which markers the labels belong to.
            partial = st["labels"] != "None" and any(
                b is None for b, q in zip(boxes, pts) if q is not None)
            if st["markers"]:
                for k, q in enumerate(pts):
                    if q is None:
                        continue
                    full = not partial or boxes[k] is not None
                    p.setPen(QPen(black, 0.5 * pt))
                    p.setBrush(QColor("#ffffff") if full else QColor(255, 255, 255, 90))
                    p.drawEllipse(q, rad if full else 0.7 * rad, rad if full else 0.7 * rad)
                    p.setBrush(Qt.NoBrush)
            for k, q in enumerate(pts):
                if boxes[k] is None:
                    continue
                box, doc = boxes[k]
                if partial and st["markers"]:
                    ends = leader_line(q, box, rad)
                    if ends is not None:
                        p.setPen(QPen(QColor("#ffffff"), 0.5 * pt))
                        p.drawLine(*ends)
                p.fillRect(box.adjusted(-pt, 0, pt, 0), QColor(255, 255, 255, 215))
                mark(box.adjusted(-pt, 0, pt, 0))
                p.save()
                p.translate(box.topLeft())
                doc.drawContents(p)
                p.restore()

    probe = QImage(1, 1, QImage.Format_ARGB32)

    def measure(L):
        rects = []
        pp = QPainter(probe)
        try:
            scene(pp, L, None, rects.append)
        finally:
            pp.end()
        out = QRectF(rects[0])
        for r in rects[1:]:
            out = out.united(r)
        return out

    # Labels overhang the surface by roughly fixed amounts; shrink the target by
    # that overhang so surface + labels fill the area, then re-check once.
    if lock is not None and "T" in lock:
        T, C = lock["T"], lock["C"]
        L = layout(T)
    else:
        T = QRectF(area)
        for _ in range(2):
            L = layout(T)
            D, C = L[0], measure(L)
            T = area.adjusted(D.left() - C.left(), D.top() - C.top(),
                              D.right() - C.right(), D.bottom() - C.bottom())
            if T.width() < 0.3 * area.width() or T.height() < 0.3 * area.height():
                T = QRectF(area)
                break
        L = layout(T)
        C = measure(L)
        if lock is not None:
            lock["T"], lock["C"] = QRectF(T), QRectF(C)
    D, Wv, Hv, _ = L

    group = C.width() + sep + bar_block
    shift_x = m + max(0.0, (W - 2 * m - group) / 2) - C.left()
    shift_y = top + max(0.0, (H - m - top - C.height()) / 2) - C.top()

    s = img_scale
    Wr, Hr = max(1, round(Wv * s)), max(1, round(Hv * s))
    image = renderer.crop(st, Wr, Hr, int(fx0 * Wr), int(fy0 * Hr),
                          max(1, round(fw * Wr)), max(1, round(fh * Hr)), supersample=final)
    p.save()
    p.translate(shift_x, shift_y)
    scene(p, L, image, lambda r: None)
    p.restore()

    if show_colorbar:
        bar = QRectF(C.right() + shift_x + sep, D.top() + shift_y + D.height() * 0.1,
                     9 * pt, D.height() * 0.8)
        cmap = pg.colormap.get(st["cmap"])
        grad = QLinearGradient(bar.bottomLeft(), bar.topLeft())
        for t, c in zip(np.linspace(0, 1, 33), cmap.map(np.linspace(0, 1, 33), mode='qcolor')):
            grad.setColorAt(float(t), c)
        p.fillRect(bar, grad)
        p.setPen(axis_pen)
        p.setFont(tick_font)
        p.drawRect(bar)
        widest = 0.0
        span = (hi - lo if hi > lo else 1.0) if raw else max(hi - lo, 1e-12)
        for v in bar_ticks:
            yv = bar.bottom() - (v - lo) / span * bar.height()
            p.drawLine(QPointF(bar.right(), yv), QPointF(bar.right() + tick_len, yv))
            text = fmt(v)
            tw = fm.horizontalAdvance(text)
            widest = max(widest, tw)
            p.drawText(QRectF(bar.right() + tick_len + gap, yv - th / 2, tw, th),
                       Qt.AlignLeft | Qt.AlignVCenter, text)
        if st["cbar"].strip():
            title_h = _html_doc(st["cbar"], font()).size().height()
            x = bar.right() + tick_len + gap + widest + gap + title_h / 2
            _text_at(p, st["cbar"], font(), x, bar.center().y(), -90)


def render_surface_figure(renderer, st, path):
    fmt = st["fmt"]
    dpi = float(st["dpi"])
    ppi = dpi if fmt == "png" else SCREEN_DPI
    W, H = round(st["width"] * ppi), round(st["height"] * ppi)
    write_device(path, fmt, W, H, ppi, st,
                  lambda p: paint_surface_figure(p, renderer, st, W, H, ppi, dpi / ppi,
                                                 final=True))


class SurfaceEditor(FigureEditor):
    """Figure editor for the 3D surface: a snapshot at the on-screen angle,
    with every label, the colour bar and the styling editable on top."""

    def __init__(self, renderer, data, state, parent=None, **sweep):
        """*sweep* holds FigureEditor's animation arguments (sweep_setup, sweep, ...)."""
        self._renderer = renderer
        self._preview = None
        self._lock = None
        super().__init__("surface", data, state, parent, **sweep)

    def _build_form(self, form, section):
        text_card = section("TEXT")
        form.addRow("Title", self._line("title"))
        form.addRow("B axis", self._line("xlabel"))
        form.addRow("C axis", self._line("ylabel"))
        form.addRow("Height axis", self._line("zlabel"))
        form.addRow("Colour bar", self._line("cbar"))
        self._rich_text_tip(form)

        self._opening_cards = (text_card, section("STYLE"))
        form.addRow("Font", self._combo("font", FIG_FONTS))
        form.addRow("Font size (pt)", self._num("size", 5, 24, 0.5, 1))
        form.addRow("Axes (pt)", self._num("axis", 0.1, 4, 0.1, 2))
        form.addRow("Colour map", self._combo("cmap", FIG_CMAPS))
        form.addRow("Surface", self._combo("shading", [("Flat", False), ("Shaded", True)]))
        form.addRow(self._check("floor", "Floor grid"))
        form.addRow(self._check("zaxis", "Dissonance axis"))
        form.addRow(self._check("colorbar", "Colour bar"))
        form.addRow(self._check("hide_axes", "Hide axes and labels"))
        form.addRow(self._check("markers", "Mark best triads"))
        form.addRow("Triad labels", self._combo("labels", [(m, m) for m in FIG_LABEL_MODES]))
        angle = QLabel("The view angle is taken from the Surface tab — rotate "
                       "it there before opening this editor.")
        angle.setObjectName("hint")
        angle.setWordWrap(True)
        form.addRow(angle)

        self._output_rows(form, section, "Resolution (dpi)")
        note = QLabel("PDF/SVG keep text and axes as vectors; the surface is "
                      "embedded at this resolution.")
        note.setObjectName("hint")
        note.setWordWrap(True)
        form.addRow(note)
        if self._has_anim:
            self._animation_rows(form, section)

    def _rebuild(self):
        if self._preview is None:
            self._preview = QLabel()
            self.canvas.setWidget(self._preview)
        st = self.state
        self._renderer.set_data(self._preview_data())
        W, H = round(st["width"] * SCREEN_DPI), round(st["height"] * SCREEN_DPI)
        # Render at the screen's physical pixel density so scaled displays stay sharp.
        dpr = self.devicePixelRatioF()
        w, h = round(W * dpr), round(H * dpr)
        image = paint_image(w, h, lambda p: paint_surface_figure(
            p, self._renderer, st, w, h, SCREEN_DPI * dpr, final=True), smooth=False)
        image.setDevicePixelRatio(dpr)

        def show():
            self._preview.setPixmap(QPixmap.fromImage(image))
            self._preview.setFixedSize(W, H)

        self._swap_preview(show)
        self._show_size()

    def _write(self, path):
        self._renderer.set_data(self._preview_data())
        render_surface_figure(self._renderer, self.state, path)

    def _prepare_frames(self):
        # One layout for every frame, sized to fit the surface across the whole sweep.
        sw = self.anim.sweep
        self._lock = {"samples": [self.anim.frame("surface", t)
                                  for t in np.linspace(0.0, sw.duration, 5)]}

    def _finish_frames(self):
        self._lock = None
        self._renderer.set_data(self._preview_data())

    def _frame_image(self, data, st, ppi, text):
        cap = caption_height(st, ppi, text)
        W, H = round(st["width"] * ppi), round(st["height"] * ppi) - cap
        self._renderer.set_data(data)
        image = paint_image(W, H, lambda p: paint_surface_figure(
            p, self._renderer, st, W, H, ppi, final=True, lock=self._lock), smooth=False)
        return add_caption(image, st, ppi, text, cap)
