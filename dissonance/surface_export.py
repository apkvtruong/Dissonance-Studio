"""Publication export of the 3D surface."""

from __future__ import annotations

import numpy as np

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (QColor, QFont, QFontMetricsF, QImage, QLinearGradient, QPainter,
                           QPen, QPixmap, QTextDocument, QVector4D)
from PySide6.QtWidgets import QApplication, QLabel

import pyqtgraph as pg

from .export import (FIG_CMAPS, FIG_FONTS, FIG_LABEL_MODES, FigureEditor,
                     nice_ticks as _nice_ticks, SCREEN_DPI, triad_figure_label, write_device)
from .plots import to_unit
from .surface import gl, HAS_GL

if HAS_GL:
    from PySide6 import QtOpenGL
    from OpenGL import GL as _GL


SURFACE_DEFAULTS = dict(
    title="", xlabel="Voice B Ratio (B / A)", ylabel="Voice C Ratio (C / A)",
    zlabel="Sensory Dissonance", cbar="Sensory Dissonance (Normalized)",
    font="Times New Roman", size=9.0, axis=0.8, cmap="viridis", shading=False,
    floor=True, zaxis=True, colorbar=True, markers=True, labels="None",
    zscale=1.1, azimuth=68.0, elevation=40.0, distance=4.2,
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
            zs = np.ascontiguousarray(z[::step, ::step], dtype=np.float32)
            lo, hi = float(z.min()), float(z.max())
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

    def ink_box(self, st, aspect):
        """Fractions (x0, y0, x1, y1) of a full render that the surface occupies."""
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


def paint_surface_figure(p, renderer, st, W, H, ppi, img_scale=1.0, final=False):
    """Lay out title, surface and colour bar on a W x H px canvas at *ppi*."""
    data = renderer.data
    pt = ppi / 72.0
    fam = st["font"]

    def font(scale=1.0):
        f = QFont(fam)
        f.setPixelSize(max(1, round(st["size"] * scale * pt)))
        return f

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
    lo, hi = float(z.min()), float(z.max())
    bar_w = 0.0
    if st["colorbar"]:
        bar_ticks = _nice_ticks(lo, hi, 5)
        label_w = max(fm.horizontalAdvance(f"{v:g}") for v in bar_ticks)
        bar_w = 9 * pt + tick_len + gap + label_w + m
        if st["cbar"].strip():
            bar_w += _html_doc(st["cbar"], font()).size().height() + gap

    bar_block = bar_w - m if st["colorbar"] else 0.0
    sep = 4 * gap if st["colorbar"] else 0.0
    area = QRectF(m, top, W - 2 * m - bar_block - sep, H - top - m)
    aspect = area.width() / max(area.height(), 1.0)
    fx0, fy0, fx1, fy1 = renderer.ink_box(st, aspect)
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
        centre = P(0, 0, 0)
        used = {}
        picks = {}
        for along in ("x", "y"):
            edges = []
            for e in (-1.0, 1.0):
                a = P(-1, e, 0) if along == "x" else P(e, -1, 0)
                b = P(1, e, 0) if along == "x" else P(e, 1, 0)
                if a is not None and b is not None:
                    edges.append(((a.y() + b.y()) / 2, e, a, b))
            if edges:
                picks[along] = max(edges, key=lambda t: t[0])
        for along, values, axis_title in (("x", data["x_3d"], st["xlabel"]),
                                          ("y", data["y_3d"], st["ylabel"])):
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
            for v in _nice_ticks(float(values[0]), float(values[-1]), 5):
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
        if st["zaxis"] and centre is not None:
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
                for v in _nice_ticks(0.0, 1.0, 5):
                    q = P(cx, cy, v * st["zscale"])
                    if q is None:
                        continue
                    p.drawLine(q, q + QPointF(side * tick_len, 0))
                    if v == 0:
                        continue  # the floor corner already carries a floor-axis label
                    text = f"{v:g}"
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
            for k in range(len(tx)):
                q = P(float(ub[k]), float(uc[k]), float(z[bi[k], ci[k]]) * st["zscale"])
                if q is None:
                    continue
                if st["markers"]:
                    p.setPen(QPen(black, 0.5 * pt))
                    p.setBrush(QColor("#ffffff"))
                    r = 2.5 * pt
                    p.drawEllipse(q, r, r)
                    p.setBrush(Qt.NoBrush)
                if st["labels"] != "None":
                    text = triad_figure_label(tx[k], ty[k], st["labels"], newline="<br>")
                    doc = _html_doc(text, label_font)
                    s = doc.size()
                    box = QRectF(q.x() + 3 * pt, q.y() - s.height() - 2 * pt, s.width(), s.height())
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
    T = QRectF(area)
    for _ in range(2):
        D = layout(T)[0]
        C = measure(layout(T))
        T = area.adjusted(D.left() - C.left(), D.top() - C.top(),
                          D.right() - C.right(), D.bottom() - C.bottom())
        if T.width() < 0.3 * area.width() or T.height() < 0.3 * area.height():
            T = QRectF(area)
            break
    L = layout(T)
    D, Wv, Hv, _ = L
    C = measure(L)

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

    if st["colorbar"]:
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
        for v in _nice_ticks(lo, hi, 5):
            yv = bar.bottom() - (v - lo) / max(hi - lo, 1e-12) * bar.height()
            p.drawLine(QPointF(bar.right(), yv), QPointF(bar.right() + tick_len, yv))
            text = f"{v:g}"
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

    def __init__(self, renderer, data, state, parent=None):
        self._renderer = renderer
        self._preview = None
        super().__init__("surface", data, state, parent)

    def _build_form(self, form, section):
        section("TEXT")
        form.addRow("Title", self._line("title"))
        form.addRow("B axis", self._line("xlabel"))
        form.addRow("C axis", self._line("ylabel"))
        form.addRow("Height axis", self._line("zlabel"))
        form.addRow("Colour bar", self._line("cbar"))
        self._rich_text_tip(form)

        section("STYLE")
        form.addRow("Font", self._combo("font", FIG_FONTS))
        form.addRow("Font size (pt)", self._num("size", 5, 24, 0.5, 1))
        form.addRow("Axes (pt)", self._num("axis", 0.1, 4, 0.1, 2))
        form.addRow("Colour map", self._combo("cmap", FIG_CMAPS))
        form.addRow("Surface", self._combo("shading", [("Flat", False), ("Shaded", True)]))
        form.addRow(self._check("floor", "Floor grid"))
        form.addRow(self._check("zaxis", "Dissonance axis"))
        form.addRow(self._check("colorbar", "Colour bar"))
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

    def _rebuild(self):
        if self._preview is None:
            self._preview = QLabel()
            self.canvas.setWidget(self._preview)
        st = self.state
        W, H = round(st["width"] * SCREEN_DPI), round(st["height"] * SCREEN_DPI)
        # Render at the screen's physical pixel density so scaled displays stay sharp.
        dpr = self.devicePixelRatioF()
        image = QImage(round(W * dpr), round(H * dpr), QImage.Format_ARGB32)
        image.fill(QColor("#ffffff"))
        p = QPainter(image)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        try:
            paint_surface_figure(p, self._renderer, st, image.width(), image.height(),
                                 SCREEN_DPI * dpr, final=True)
        finally:
            p.end()
        image.setDevicePixelRatio(dpr)
        self._preview.setPixmap(QPixmap.fromImage(image))
        self._preview.setFixedSize(W, H)
        self.msg.setText(f"Actual size preview \u00b7 {st['width']:g} \u00d7 {st['height']:g} in")

    def _write(self, path):
        render_surface_figure(self._renderer, self.state, path)
