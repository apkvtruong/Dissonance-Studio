"""Partials from a recording: decoding, choosing a range, its spectrum and peak picking.

Pure numpy apart from decode_with_qt(), which borrows Qt Multimedia's decoder for
compressed formats; nothing here builds widgets, so it can be tested on its own.
"""

from __future__ import annotations

import math
import struct
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np


WAV_SUFFIXES = (".wav", ".wave")
# Decoded by Qt Multimedia (its FFmpeg backend), so they depend on the installation.
OTHER_SUFFIXES = (".mp3", ".flac", ".ogg", ".oga", ".opus", ".m4a", ".aac")
FILE_FILTER = ("Audio files (" + " ".join(f"*{s}" for s in WAV_SUFFIXES + OTHER_SUFFIXES)
               + ");;WAV files (*.wav *.wave);;All files (*)")

MIN_SECONDS = 0.05          # shortest recording, and shortest range, worth analysing
MAX_SECONDS = 300.0         # longer recordings load only their start
MAX_ANALYSIS = 10.0         # a longer range analyses only its first seconds
DEFAULT_LENGTH = 0.75       # resolves partials a few Hz apart, short enough to stay steady
ONSET_SKIP = 0.05           # starts this long after the loudest moment, past the attack
PAD = 4                     # zero padding factor of the FFT
LOBE_BINS = 3.0             # a peak must top this many (unpadded) bins either side
NOISE_DB = 12.0             # ...and stand this far above the spectrum's median level
MIN_HZ = 20.0
DEFAULT_THRESHOLD_DB = -40.0
DEFAULT_MAX_PEAKS = 8
MAX_SELECTED = 32           # partials one voice takes from a recording


class RecordingError(Exception):
    """A recording that can't be read or analysed; the message is for the user."""


@dataclass
class Recording:
    samples: np.ndarray     # mono float64, full scale +-1
    rate: int
    name: str = ""
    truncated: bool = False  # only the first MAX_SECONDS were loaded

    @property
    def duration(self):
        return self.samples.size / self.rate


@dataclass(frozen=True)
class Peak:
    freq: float             # Hz, interpolated
    amp: float              # linear amplitude of the sinusoid
    level: float            # dB relative to the strongest peak in the spectrum


@dataclass
class Analysis:
    freqs: np.ndarray       # Hz of each FFT bin
    mags: np.ndarray        # linear amplitude per bin (a sinusoid reads as its amplitude)
    peaks: list             # Peak, ascending frequency, above the threshold
    start: float
    end: float              # end of the analysed span (may be short of the range's)
    clipped: bool = False   # the range was longer than MAX_ANALYSIS


# ── decoding ─────────────────────────────────────────────────────────────────

def _pcm_to_float(raw, width):
    if width == 1:
        return (np.frombuffer(raw, np.uint8).astype(np.float64) - 128.0) / 128.0
    if width == 2:
        return np.frombuffer(raw, "<i2").astype(np.float64) / 32768.0
    if width == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v >= 1 << 23, v - (1 << 24), v)
        return v.astype(np.float64) / float(1 << 23)
    if width == 4:
        return np.frombuffer(raw, "<i4").astype(np.float64) / float(1 << 31)
    raise RecordingError(f"{width * 8}-bit WAV samples aren't supported")


def _mono(values, channels):
    if channels > 1:
        usable = values.size - values.size % channels
        values = values[:usable].reshape(-1, channels).mean(axis=1)
    return np.ascontiguousarray(values, dtype=np.float64)


def _read_wav_chunks(path, max_seconds):
    """WAVs the wave module rejects: IEEE float and WAVE_FORMAT_EXTENSIBLE."""
    with open(path, "rb") as fh:
        head = fh.read(12)
        if len(head) < 12 or head[:4] not in (b"RIFF", b"RF64") or head[8:12] != b"WAVE":
            raise RecordingError("This isn't a WAV file")
        fmt = None
        while True:
            chunk = fh.read(8)
            if len(chunk) < 8:
                break
            cid, size = chunk[:4], struct.unpack("<I", chunk[4:])[0]
            if cid == b"fmt ":
                body = fh.read(size)
                if len(body) < 16:
                    raise RecordingError("The WAV file's format header is damaged")
                tag, channels, rate, _, _, bits = struct.unpack("<HHIIHH", body[:16])
                if tag == 0xFFFE and len(body) >= 26:
                    tag = struct.unpack("<H", body[24:26])[0]   # the subformat GUID's start
                fmt = (tag, channels, rate, bits)
            elif cid == b"data":
                if fmt is None:
                    raise RecordingError("The WAV file has no format header")
                tag, channels, rate, bits = fmt
                if not channels or not rate:
                    raise RecordingError("The WAV file's format header is damaged")
                width = bits // 8
                limit = int(max_seconds * rate) * channels * width
                raw = fh.read(min(size if size not in (0, 0xFFFFFFFF) else limit, limit))
                raw = raw[:len(raw) - len(raw) % (width * channels or 1)]
                if tag == 3 and bits in (32, 64):
                    values = np.frombuffer(raw, "<f4" if bits == 32 else "<f8")
                    values = np.nan_to_num(values.astype(np.float64))
                elif tag == 1:
                    values = _pcm_to_float(raw, width)
                else:
                    raise RecordingError(f"Unsupported WAV encoding (format {tag}, {bits}-bit)")
                truncated = size > limit and size != 0xFFFFFFFF
                return _mono(values, channels), int(rate), truncated
            else:
                fh.seek(size + (size & 1), 1)
    raise RecordingError("The WAV file has no audio data")


def read_wav(path, max_seconds=MAX_SECONDS):
    """(mono samples, sample rate, truncated) of a PCM (8/16/24/32-bit) or float WAV."""
    try:
        with wave.open(str(path), "rb") as fh:
            channels, width, rate = fh.getnchannels(), fh.getsampwidth(), fh.getframerate()
            total = fh.getnframes()
            frames = min(total, int(max_seconds * rate))
            raw = fh.readframes(frames)
        return _mono(_pcm_to_float(raw, width), channels), int(rate), frames < total
    except (wave.Error, RuntimeError):     # RuntimeError: a damaged chunk header
        return _read_wav_chunks(path, max_seconds)
    except EOFError:
        raise RecordingError("The WAV file is empty or cut short") from None


def decode_with_qt(path, max_seconds=MAX_SECONDS, timeout=60.0):
    """(mono samples, rate, truncated) decoded by Qt Multimedia. Needs a running
    QCoreApplication; waits in a local event loop that ignores user input."""
    from PySide6.QtCore import QCoreApplication, QEventLoop, QTimer, QUrl
    try:
        from PySide6.QtMultimedia import QAudioDecoder, QAudioFormat
    except ImportError:
        raise RecordingError("Only WAV files can be read on this system") from None
    if QCoreApplication.instance() is None:
        raise RecordingError("Decoding needs the application to be running")

    decoder = QAudioDecoder()
    if not decoder.isSupported():
        raise RecordingError("Only WAV files can be read on this system")
    chunks, state = [], {"rate": 0, "channels": 1, "frames": 0, "error": None, "full": False,
                      "done": False}
    kinds = {QAudioFormat.UInt8: (np.uint8, 128.0, 128.0),
             QAudioFormat.Int16: ("<i2", 0.0, 32768.0),
             QAudioFormat.Int32: ("<i4", 0.0, 2.0 ** 31),
             QAudioFormat.Float: ("<f4", 0.0, 1.0)}
    loop = QEventLoop()

    def finish():
        state["done"] = True
        loop.quit()

    def ready():
        buf = decoder.read()
        fmt = buf.format()
        kind = kinds.get(fmt.sampleFormat())
        if kind is None or not fmt.channelCount():
            state["error"] = "Unsupported decoded sample format"
            decoder.stop()
            finish()
            return
        dtype, offset, scale = kind
        values = (np.frombuffer(bytes(buf.constData()), dtype).astype(np.float64) - offset) / scale
        state["rate"], state["channels"] = fmt.sampleRate(), fmt.channelCount()
        chunks.append(values)
        state["frames"] += values.size // fmt.channelCount()
        if state["frames"] >= max_seconds * state["rate"]:
            state["full"] = True
            decoder.stop()
            finish()

    def failed(_code):
        state["error"] = decoder.errorString() or "the file couldn't be decoded"
        finish()

    decoder.bufferReady.connect(ready)
    decoder.finished.connect(finish)
    decoder.error.connect(failed)
    decoder.setSource(QUrl.fromLocalFile(str(Path(path).resolve())))
    timer = QTimer()
    timer.setSingleShot(True)
    timer.timeout.connect(lambda: (state.update(error="decoding took too long"), finish()))
    timer.start(int(timeout * 1000))
    decoder.start()
    if not state["done"]:            # a file that can't be opened fails within start()
        loop.exec(QEventLoop.ExcludeUserInputEvents)
    timer.stop()
    decoder.stop()
    if state["error"] and not chunks:
        raise RecordingError(f"Couldn't decode {Path(path).name} ({state['error']})")
    if not chunks or not state["rate"]:
        raise RecordingError(f"{Path(path).name} has no audio")
    samples = _mono(np.concatenate(chunks), state["channels"])
    keep = int(max_seconds * state["rate"])
    return samples[:keep], int(state["rate"]), state["full"]


def load_recording(path, max_seconds=MAX_SECONDS):
    """Recording from an audio file; RecordingError says why it can't be used."""
    path = Path(path)
    name = path.name
    if not path.is_file():
        raise RecordingError(f"Couldn't find {name}")
    try:
        try:
            samples, rate, truncated = read_wav(path, max_seconds)
        except RecordingError as wav_error:
            # Compressed files, and WAV encodings other than PCM and float (ADPCM, ...).
            try:
                samples, rate, truncated = decode_with_qt(path, max_seconds)
            except RecordingError:
                if path.suffix.lower() in WAV_SUFFIXES:
                    raise wav_error from None
                raise
    except RecordingError:
        raise
    except OSError as exc:
        raise RecordingError(f"Couldn't read {name} ({exc.strerror or exc})") from None
    except Exception as exc:      # damaged headers surface as assorted errors
        raise RecordingError(f"Couldn't read {name} ({exc})") from None
    if samples.size == 0:
        raise RecordingError(f"{name} has no audio")
    if samples.size < MIN_SECONDS * rate:
        raise RecordingError(f"{name} is too short to analyse "
                             f"(under {MIN_SECONDS * 1000:.0f} ms)")
    samples = np.nan_to_num(samples)
    if not np.any(samples):
        raise RecordingError(f"{name} is silent")
    return Recording(samples, rate, name, truncated)


# ── range ────────────────────────────────────────────────────────────────────

def _frame_rms(samples, rate, hop=0.01):
    n = max(1, int(hop * rate))
    usable = samples.size - samples.size % n
    if usable == 0:
        return np.sqrt(np.mean(samples ** 2, keepdims=True)), n
    return np.sqrt(np.mean(samples[:usable].reshape(-1, n) ** 2, axis=1)), n


def default_range(samples, rate, length=DEFAULT_LENGTH):
    """(start, end) seconds: from just after the loudest moment (past any silence and
    the attack) for *length* seconds, ending early where the sound has died away."""
    duration = samples.size / rate
    if duration <= length + ONSET_SKIP:
        return 0.0, duration
    rms, hop = _frame_rms(samples, rate)
    loud = int(np.argmax(rms))
    start = (loud + 1) * hop / rate + ONSET_SKIP
    alive = np.nonzero(rms > rms[loud] * 10 ** (-40 / 20))[0]
    last = (alive[-1] + 1) * hop / rate if alive.size else duration
    end = min(start + length, last, duration)
    if end - start < min(length, 0.2):
        end = min(duration, start + length)
        start = max(0.0, end - length)
    return float(start), float(end)


def clamp_range(start, end, duration):
    """The range inside the recording, at least MIN_SECONDS long."""
    span = min(MIN_SECONDS, duration)
    start = float(np.clip(start, 0.0, duration - span))
    end = float(np.clip(end, start + span, duration))
    return start, end


def segment(samples, rate, start, end):
    i0 = max(0, int(round(start * rate)))
    i1 = min(samples.size, int(round(end * rate)))
    return samples[i0:max(i0, i1)]


# ── spectrum and peaks ───────────────────────────────────────────────────────

def spectrum(samples, rate, pad=PAD):
    """(freqs Hz, linear magnitudes) of a Hann-windowed, zero-padded FFT, scaled so a
    sinusoid of amplitude A peaks at about A."""
    x = np.asarray(samples, dtype=np.float64)
    n = x.size
    if n < 4:
        return np.zeros(1), np.zeros(1)
    window = np.hanning(n)
    x = (x - x.mean()) * window
    nfft = 1 << int(math.ceil(math.log2(n * pad)))
    mags = np.abs(np.fft.rfft(x, nfft)) * (2.0 / window.sum())
    return np.fft.rfftfreq(nfft, 1.0 / rate), mags


def find_peaks(freqs, mags, n, threshold_db=DEFAULT_THRESHOLD_DB, fmin=MIN_HZ, fmax=None):
    """Spectral peaks above *threshold_db* (relative to the strongest), ascending.

    *n* is the number of samples analysed: a peak must be the highest point within
    LOBE_BINS of their bins either side, which keeps the window's side lobes out.
    Frequency and amplitude come from a parabola through the log magnitudes."""
    mags = np.asarray(mags, dtype=np.float64)
    if mags.size < 3 or not np.any(mags > 0):
        return []
    df = freqs[1] - freqs[0]
    nyquist = freqs[-1]
    fmax = min(nyquist * 0.98, fmax or nyquist)
    lo, hi = max(1, int(math.ceil(fmin / df))), min(mags.size - 2, int(fmax / df))
    if hi <= lo:
        return []
    m = mags[lo - 1:hi + 2]
    band = m[1:-1]
    top = band.max()
    if top <= 0:
        return []
    floor = max(top * 10 ** (threshold_db / 20),
                float(np.median(band)) * 10 ** (NOISE_DB / 20), 1e-12)
    cand = np.nonzero((band > m[:-2]) & (band >= m[2:]) & (band >= floor))[0] + lo
    reach = max(1, int(round(LOBE_BINS * (mags.size - 1) * 2 / max(n, 1))))
    peaks = []
    tiny = 1e-300
    for i in cand:
        a, b = max(0, i - reach), min(mags.size, i + reach + 1)
        if mags[i] < mags[a:b].max():
            continue
        al, be, ga = np.log(mags[i - 1:i + 2] + tiny)
        den = al - 2 * be + ga
        p = 0.5 * (al - ga) / den if den < 0 else 0.0
        p = float(np.clip(p, -0.5, 0.5))
        amp = math.exp(be - 0.25 * (al - ga) * p)
        peaks.append((freqs[i] + p * df, amp))
    if not peaks:
        return []
    strongest = max(a for _, a in peaks)
    return [Peak(float(f), float(a), 20 * math.log10(a / strongest)) for f, a in peaks]


def analyse(samples, rate, start, end, threshold_db=DEFAULT_THRESHOLD_DB):
    """Spectrum and peaks of [start, end) seconds (only its first MAX_ANALYSIS)."""
    clipped = end - start > MAX_ANALYSIS
    end = min(end, start + MAX_ANALYSIS)
    seg = segment(samples, rate, start, end)
    freqs, mags = spectrum(seg, rate)
    peaks = find_peaks(freqs, mags, seg.size, threshold_db)
    return Analysis(freqs, mags, peaks, float(start), float(end), clipped)


def strongest(peaks, count):
    """Indices of the *count* strongest *peaks*, in the peaks' (frequency) order."""
    order = sorted(range(len(peaks)), key=lambda i: -peaks[i].amp)[:max(0, int(count))]
    return sorted(order)


def nearest_peak(peaks, freq, tolerance=0.005):
    """Index of the peak within *tolerance* (relative) of *freq*, else None."""
    best, gap = None, tolerance
    for i, p in enumerate(peaks):
        d = abs(p.freq - freq) / freq
        if d <= gap:
            best, gap = i, d
    return best


def to_partials(freqs_hz, amps, reference_hz=None):
    """(ratios, amplitudes) by ascending frequency: ratios to *reference_hz* (by
    default the lowest), amplitudes linear with the largest at 1."""
    pairs = sorted(zip((float(f) for f in freqs_hz), (float(a) for a in amps)))
    if not pairs:
        return [], []
    ref = float(reference_hz) if reference_hz else pairs[0][0]
    if ref <= 0:
        raise ValueError("the reference frequency must be above 0")
    loud = max(a for _, a in pairs) or 1.0
    return [f / ref for f, _ in pairs], [a / loud for _, a in pairs]


# ── display and preview helpers ──────────────────────────────────────────────

def waveform_envelope(samples, rate, buckets=1600):
    """(times, lows, highs): the waveform's extent in *buckets* columns, to draw."""
    n = samples.size
    buckets = max(1, min(int(buckets), n))
    edges = np.linspace(0, n, buckets + 1).astype(int)
    lows = np.minimum.reduceat(samples, edges[:-1])
    highs = np.maximum.reduceat(samples, edges[:-1])
    times = (edges[:-1] + edges[1:]) / 2 / rate
    return times, lows, highs


def waveform_lines(samples, rate, start, end, columns=1600):
    """(times, values, connect) to draw the waveform from *start* to *end* s: a vertical
    line per column from its lowest to highest sample, joined in 'pairs', or, once there
    are no more than two samples per column, the samples themselves, joined 'all'."""
    n = samples.size
    i0 = min(max(0, int(math.floor(start * rate))), n)
    i1 = min(n, max(i0, int(math.ceil(end * rate)) + 1))
    seg = samples[i0:i1]
    columns = max(1, int(columns))
    if seg.size <= 2 * columns:
        return np.arange(i0, i1) / rate, seg, 'all'
    t, lo, hi = waveform_envelope(seg, rate, columns)
    return np.repeat(t + i0 / rate, 2), np.column_stack([lo, hi]).ravel(), 'pairs'


def display_spectrum(freqs, mags, fmin=MIN_HZ, fmax=None, points=1800):
    """(Hz, magnitude) on a log-frequency grid, the highest bin in each step so peaks
    keep their height when the spectrum is drawn small."""
    fmax = fmax or freqs[-1]
    keep = (freqs >= fmin) & (freqs <= fmax)
    f, m = freqs[keep], mags[keep]
    if f.size <= points:
        return f, m
    edges = np.geomspace(f[0], f[-1], points + 1)
    idx = np.unique(np.searchsorted(f, edges[:-1]))
    idx = idx[idx < f.size]
    top = np.maximum.reduceat(m, idx)
    pos = np.array([i + int(np.argmax(m[i:j])) for i, j in
                    zip(idx, list(idx[1:]) + [f.size])])
    return f[pos], top


def preview(samples, rate, start, end, out_rate, gain=1.0, fade=0.01):
    """The range resampled to *out_rate*, scaled by *gain*, with short fades, as float32."""
    seg = segment(samples, rate, start, end).astype(np.float64)
    if seg.size == 0:
        return np.zeros(0, np.float32)
    if rate != out_rate:
        n = max(1, int(round(seg.size * out_rate / rate)))
        seg = np.interp(np.arange(n) * (rate / out_rate), np.arange(seg.size), seg)
    k = min(int(fade * out_rate), seg.size // 2)
    if k > 0:
        ramp = np.linspace(0.0, 1.0, k)
        seg[:k] *= ramp
        seg[-k:] *= ramp[::-1]
    return np.clip(seg * gain, -1.0, 1.0).astype(np.float32)
