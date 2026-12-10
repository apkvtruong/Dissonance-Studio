"""Writing sweep animations: frame captions, GIF (Pillow) and MP4 (Qt Multimedia)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from PySide6.QtCore import QEventLoop, QRectF, QTimer, QUrl
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QTextDocument


ANIM_FORMATS = [("GIF \u2014 animation", "gif", "GIF animation (*.gif)"),
                ("MP4 \u2014 video (H.264)", "mp4", "MP4 video (*.mp4)")]
ANIM_FPS = (10, 15, 20, 25, 30, 50, 60)
GIF_MAX_FPS = 50        # GIF delays are whole hundredths; viewers slow anything faster
ANIMATION_DEFAULTS = dict(anim_fmt="gif", anim_fps=25, anim_dpi=150.0, anim_bounce=False)


def caption_text(template, sweep, value, t):
    """*template* with {value} (the swept value) and {time} (seconds) filled in."""
    return (template.replace("{value}", sweep.format_value(value))
                    .replace("{time}", f"{t:.2f} s"))


def caption_height(st, ppi, text):
    """Pixels the caption strip below a frame takes (none for an empty caption)."""
    return round(st["size"] * 2.0 * ppi / 72.0) if text.strip() else 0


def add_caption(image, st, ppi, text, height):
    """*image* with a *height* px strip below it holding *text*, centred."""
    if not height:
        return image
    out = QImage(image.width(), image.height() + height, QImage.Format_ARGB32)
    out.fill(QColor("#ffffff"))
    p = QPainter(out)
    try:
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        p.drawImage(0, 0, image)
        doc = QTextDocument()
        doc.setDocumentMargin(0)
        font = QFont(st["font"])
        font.setPixelSize(max(1, round(st["size"] * ppi / 72.0)))
        doc.setDefaultFont(font)
        doc.setHtml(f"<span style='color:#000000'>{text}</span>")
        size = doc.size()
        strip = QRectF(0, image.height(), image.width(), height)
        p.translate(strip.center().x() - size.width() / 2,
                    strip.center().y() - size.height() / 2)
        doc.drawContents(p)
    finally:
        p.end()
    return out


def make_writer(fmt, path, fps, width, height, colors=None):
    """A frame writer for *fmt* ('gif' or 'mp4'); *colors* are RGB rows a GIF's palette
    must cover (the colour map of a heatmap or surface)."""
    if fmt == "gif":
        return GifWriter(path, fps, colors)
    return Mp4Writer(path, fps, width, height)


def gif_durations(n, fps):
    """Frame delays in ms: GIF counts hundredths, so round the running total, not each frame."""
    ends = np.round(np.arange(1, n + 1) * 100.0 / fps)
    return [int(10 * d) for d in np.diff(np.concatenate([[0.0], ends]))]


class GifWriter:
    """Collects frames into one palette, then writes a looping GIF."""

    def __init__(self, path, fps, colors=None):
        try:
            from PIL import Image
        except ImportError as exc:
            raise RuntimeError("GIF export needs Pillow (pip install Pillow)") from exc
        self._Image = Image
        self.path, self.fps = Path(path), min(int(fps), GIF_MAX_FPS)
        self.colors = colors
        self.frames = []
        self.palette = None

    def _pil(self, image):
        img = image.convertToFormat(QImage.Format_RGB888)
        w, h, stride = img.width(), img.height(), img.bytesPerLine()
        data = bytes(img.constBits())[:stride * h]
        return self._Image.frombuffer("RGB", (w, h), data, "raw", "RGB", stride, 1).copy()

    def _make_palette(self, rgb):
        """One palette for every frame, so colours don't flicker: from the first frame,
        plus every colour of the colour map, which later frames may reach."""
        sample = rgb
        if self.colors is not None:
            band = np.asarray(self.colors, dtype=np.uint8)[None, :, :]
            band = np.repeat(np.repeat(band, 12, axis=0), 3, axis=1)
            extra = self._Image.fromarray(np.ascontiguousarray(band), "RGB")
            sample = self._Image.new("RGB", (max(rgb.width, extra.width),
                                             rgb.height + extra.height), (255, 255, 255))
            sample.paste(rgb, (0, 0))
            sample.paste(extra, (0, rgb.height))
        return sample.quantize(colors=256, method=self._Image.Quantize.MEDIANCUT)

    def add(self, image):
        rgb = self._pil(image)
        if self.palette is None:
            self.palette = self._make_palette(rgb)
        # No dithering: the palette already spans the colour map, and dither noise both
        # shimmers between frames and makes the file half as large again.
        self.frames.append(rgb.quantize(palette=self.palette, dither=self._Image.Dither.NONE))

    def finish(self):
        if not self.frames:
            raise RuntimeError("no frames to write")
        self.frames[0].save(self.path, save_all=True, append_images=self.frames[1:],
                            duration=gif_durations(len(self.frames), self.fps), loop=0)
        self.frames = []

    def abort(self):
        self.frames = []


def _wait(signal, ms):
    """Run the event loop until *signal* fires or *ms* pass."""
    loop = QEventLoop()
    signal.connect(loop.quit)
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


class Mp4Writer:
    """Encodes frames to an H.264 MP4 with the FFmpeg backend that ships with Qt."""

    def __init__(self, path, fps, width, height):
        try:
            from PySide6.QtMultimedia import (QMediaCaptureSession, QMediaFormat,
                                              QMediaRecorder, QVideoFrameInput)
        except ImportError as exc:
            raise RuntimeError("MP4 export needs Qt Multimedia") from exc
        self._Recorder = QMediaRecorder
        self.path = Path(path)
        self.fps = int(fps)
        # H.264 needs even dimensions; frames are padded with white to fit.
        self.w, self.h = width + width % 2, height + height % 2
        self.k = 0
        self.error = None
        self.input = QVideoFrameInput()
        self.session = QMediaCaptureSession()
        self.session.setVideoFrameInput(self.input)
        self.recorder = rec = QMediaRecorder()
        self.session.setRecorder(rec)
        fmt = QMediaFormat(QMediaFormat.FileFormat.MPEG4)
        fmt.setVideoCodec(QMediaFormat.VideoCodec.H264)
        rec.setMediaFormat(fmt)
        rec.setOutputLocation(QUrl.fromLocalFile(str(self.path)))
        rec.setVideoResolution(self.w, self.h)
        rec.setVideoFrameRate(self.fps)
        rec.setQuality(QMediaRecorder.Quality.VeryHighQuality)
        rec.errorOccurred.connect(self._on_error)
        rec.record()

    def _on_error(self, _error, text):
        self.error = text or "the video encoder failed"

    def _check(self, deadline, what):
        if self.error:
            raise RuntimeError(self.error)
        if time.monotonic() > deadline:
            raise RuntimeError(f"the video encoder {what}")

    def add(self, image):
        from PySide6.QtMultimedia import QVideoFrame
        if image.width() != self.w or image.height() != self.h:
            canvas = QImage(self.w, self.h, QImage.Format_ARGB32)
            canvas.fill(QColor("#ffffff"))
            p = QPainter(canvas)
            p.drawImage(0, 0, image)
            p.end()
            image = canvas
        frame = QVideoFrame(image.convertToFormat(QImage.Format_ARGB32))
        us = 1_000_000 / self.fps
        frame.setStartTime(round(self.k * us))
        frame.setEndTime(round((self.k + 1) * us))
        deadline = time.monotonic() + 15
        # A full queue refuses the frame until the encoder catches up.
        while not self.input.sendVideoFrame(frame):
            self._check(deadline, "stopped responding")
            _wait(self.input.readyToSendVideoFrame, 50)
        self.k += 1

    def _stop(self, seconds):
        self.recorder.stop()
        deadline = time.monotonic() + seconds
        while self.recorder.recorderState() != self._Recorder.RecorderState.StoppedState:
            self._check(deadline, "didn't finish the file")
            _wait(self.recorder.recorderStateChanged, 50)

    def finish(self):
        self._stop(30)
        if self.error:
            raise RuntimeError(self.error)

    def abort(self):
        try:
            self._stop(5)
        except RuntimeError:
            pass
        try:
            self.path.unlink()
        except OSError:
            pass
