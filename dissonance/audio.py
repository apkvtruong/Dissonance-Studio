"""Additive synthesis, WAV export and the click-free audio engine."""

from __future__ import annotations

import math
import sys
import threading
import time
import wave

import numpy as np
import sounddevice as sd

from PySide6.QtCore import QObject, QTimer, Signal


SAMPLE_RATE = 44100
DURATION = 1.5


PLAY_STYLES = {
    # name: (attack s, decay time constant of the fundamental in s or None to sustain,
    #        seconds played on a click)
    "Sustain": (0.05, None, DURATION),
    "Pluck": (0.004, 0.55, 3.0),
}
ARPEGGIO_GAP = 0.22
END_FADE = 0.05         # release of a sustained sound, in seconds
DECAY_TAIL = 0.6        # a decaying sound eases to silence over this last stretch


def synthesize_multi(spectra_and_ratios, ref_freq, duration=None, style="Sustain",
                     arpeggio=False):
    """Synthesize voices, each with its own spectrum and pitch ratio.

    *style* picks the envelope (see PLAY_STYLES); *arpeggio* brings the voices in from
    the lowest pitch to the highest, ARPEGGIO_GAP apart.
    """
    attack, decay, default_len = PLAY_STYLES[style]
    duration = default_len if duration is None else duration
    gap = ARPEGGIO_GAP if arpeggio and len(spectra_and_ratios) > 1 else 0.0
    n = int(SAMPLE_RATE * (duration + gap * (len(spectra_and_ratios) - 1)))
    t = np.arange(n) / SAMPLE_RATE

    signal = np.zeros(n)
    order = sorted(range(len(spectra_and_ratios)), key=lambda i: spectra_and_ratios[i][1])
    entry = {voice: slot * gap for slot, voice in enumerate(order)}
    for v, (spectrum, ratio) in enumerate(spectra_and_ratios):
        local = t - entry[v]
        on = local >= 0.0
        lt = np.where(on, local, 0.0)
        onset = np.clip(lt / attack, 0.0, 1.0) * on
        base = ref_freq * ratio
        freq_ratios = np.array(spectrum["freq"])
        amps = np.array(spectrum["amp"])
        gain = max(1.0 / len(freq_ratios), 0.5)
        for fr, amp in zip(freq_ratios, amps):
            env = onset
            if decay is not None:
                env = onset * np.exp(-lt / (decay / max(0.2, 1.0 + 0.35 * (fr - 1.0))))
            signal += gain * amp * env * np.sin(2 * np.pi * base * fr * lt)

    peak = np.max(np.abs(signal))
    if peak > 0:
        signal = signal / peak * 0.7
    if decay is None:
        fade = min(int(END_FADE * SAMPLE_RATE), n // 2)
        if fade > 0:
            signal[-fade:] *= np.linspace(1, 0, fade)
    else:
        # Raised-cosine taper, so a decay never ends on an audible edge.
        fade = min(int(DECAY_TAIL * SAMPLE_RATE), n // 2)
        if fade > 0:
            signal[-fade:] *= 0.5 + 0.5 * np.cos(np.linspace(0.0, np.pi, fade))
    return signal.astype(np.float32)


def write_wav(path, signal, sample_rate=SAMPLE_RATE):
    """Write a mono 24-bit PCM WAV (lossless) from a float signal in [-1, 1]."""
    clipped = np.clip(np.asarray(signal, dtype=np.float64), -1.0, 1.0)
    # 2**23 - 1 keeps +1.0 from wrapping to the most negative code.
    ints = np.rint(clipped * (2 ** 23 - 1)).astype('<i4')
    packed = ints.view(np.uint8).reshape(-1, 4)[:, :3]  # little-endian low 3 bytes
    with wave.open(str(path), 'wb') as fh:
        fh.setnchannels(1)
        fh.setsampwidth(3)
        fh.setframerate(sample_rate)
        fh.writeframes(np.ascontiguousarray(packed).tobytes())


# ═══════════════════════════════════════════════════════════════════════════
#  Audio engine
# ═══════════════════════════════════════════════════════════════════════════

class _Clip:
    """A pre-rendered sound in playback; a negative step fades it out."""

    __slots__ = ("buf", "pos", "gain", "step")

    def __init__(self, buf):
        self.buf = buf
        self.pos = 0
        self.gain = 1.0
        self.step = 0.0

    def fade(self, seconds):
        if self.step == 0.0:
            self.step = -1.0 / max(1.0, seconds * SAMPLE_RATE)


class _Glide:
    """Phase-continuous additive voices whose pitch ratios glide toward a target."""

    TAU = 0.03       # glide time constant: smooth, but still follows the mouse closely
    ATTACK = 0.05    # the same fade-in as synthesize_multi
    RELEASE = 0.06

    def __init__(self, voices, ref_freq):
        fr, amp, owner = [], [], []
        for v, (spec, _) in enumerate(voices):
            f = np.asarray(spec["freq"], dtype=float)
            gain = max(1.0 / len(f), 0.5)
            fr.append(f)
            amp.append(gain * np.asarray(spec["amp"], dtype=float))
            owner.append(np.full(len(f), v))
        self.fr = np.concatenate(fr)
        self.amp = np.concatenate(amp)
        self.owner = np.concatenate(owner)
        self.ref = float(ref_freq)
        self.cur = np.log(np.array([float(r) for _, r in voices]))
        self.target = self.cur.copy()
        self.phase = np.zeros(self.fr.size)
        self.env = 0.0
        self.releasing = False
        self.done = False
        # Match a clicked sound's loudness: synthesize_multi peak-normalises to 0.7.
        t = np.arange(int(0.5 * SAMPLE_RATE)) / SAMPLE_RATE
        f0 = self.ref * np.exp(self.cur)[self.owner] * self.fr
        peak = float(np.max(np.abs(np.sin(2 * np.pi * np.outer(t, f0)) @ self.amp)))
        self.scale = 0.7 / peak if peak > 0 else 0.0

    def set_ratios(self, ratios):
        self.target = np.log(np.asarray(ratios, dtype=float))

    def render(self, n):
        a = 1.0 - math.exp(-n / (SAMPLE_RATE * self.TAU))
        new = self.cur + (self.target - self.cur) * a
        ramp = (np.arange(n) / max(n, 1))[:, None]
        logr = self.cur[None, :] + (new - self.cur)[None, :] * ramp
        inc = (2 * np.pi / SAMPLE_RATE) * self.ref * np.exp(logr)[:, self.owner] * self.fr[None, :]
        ph = self.phase[None, :] + np.cumsum(inc, axis=0) - inc
        self.phase = np.mod(ph[-1] + inc[-1], 2 * np.pi)
        self.cur = new
        step = (-1.0 / (self.RELEASE * SAMPLE_RATE) if self.releasing
                else 1.0 / (self.ATTACK * SAMPLE_RATE))
        env = np.clip(self.env + step * np.arange(1, n + 1), 0.0, 1.0)
        self.env = float(env[-1])
        if self.releasing and self.env <= 0.0:
            self.done = True
        return (np.sin(ph) @ self.amp) * env * self.scale


class AudioEngine(QObject):
    """One output stream: clicked sounds crossfade, glides follow the mouse."""

    activityChanged = Signal(bool)
    level = Signal(float)
    failed = Signal(str)

    XFADE = 0.025
    STOP_FADE = 0.03
    # Close the device after this much silence; an open stream keeps Windows awake.
    IDLE_CLOSE = 8.0

    def __init__(self, parent=None):
        super().__init__(parent)
        self._lock = threading.Lock()
        self._clips = []
        self._glides = []
        self._volume = 1.0
        self._gain = 1.0
        self._stream = None
        self._rms = 0.0
        self._active = False
        self._quiet_since = None
        self._poll = QTimer(self)
        self._poll.setInterval(40)
        self._poll.timeout.connect(self._on_poll)

    # ── public API ─────────────────────────────────────────────────────────

    def play(self, signal):
        if not self._open():
            return False
        clip = _Clip(np.asarray(signal, dtype=np.float64))
        with self._lock:
            for c in self._clips:
                c.fade(self.XFADE)
            for g in self._glides:
                g.releasing = True
            self._clips.append(clip)
        self._quiet_since = None
        return True

    def glide_begin(self, voices, ref_freq):
        if not self._open():
            return False
        glide = _Glide(voices, ref_freq)
        with self._lock:
            for c in self._clips:
                c.fade(self.XFADE)
            for g in self._glides:
                g.releasing = True
            self._glides.append(glide)
        self._quiet_since = None
        return True

    def glide_to(self, ratios):
        with self._lock:
            if self._glides and not self._glides[-1].releasing:
                self._glides[-1].set_ratios(ratios)

    def glide_end(self):
        with self._lock:
            for g in self._glides:
                g.releasing = True

    def stop(self):
        with self._lock:
            for c in self._clips:
                c.step = 0.0
                c.fade(self.STOP_FADE)
            for g in self._glides:
                g.releasing = True

    def set_volume(self, value):
        self._volume = float(np.clip(value, 0.0, 1.0))

    def is_active(self):
        return bool(self._clips or self._glides)

    def close(self):
        self._poll.stop()
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass

    # ── stream ─────────────────────────────────────────────────────────────

    @staticmethod
    def _stream_options():
        opts = []
        if sys.platform == "win32":
            # WASAPI shared mode has a few ms of latency instead of MME's ~90 ms.
            try:
                for api in sd.query_hostapis():
                    dev = api.get("default_output_device", -1)
                    if "WASAPI" in api["name"] and dev is not None and dev >= 0:
                        opts.append(dict(device=dev, latency="low",
                                         extra_settings=sd.WasapiSettings(auto_convert=True)))
            except Exception:
                pass
        return opts + [dict(latency="low"), {}]

    def _open(self):
        if self._stream is not None:
            return True
        last = None
        for kwargs in self._stream_options():
            for channels in (2, 1):
                try:
                    stream = sd.OutputStream(samplerate=SAMPLE_RATE, channels=channels,
                                             dtype="float32", callback=self._callback,
                                             **kwargs)
                    stream.start()
                except Exception as exc:
                    last = exc
                    continue
                self._stream = stream
                self._poll.start()
                return True
        self.failed.emit(f"No audio output available ({last})")
        return False

    def _callback(self, outdata, frames, time_info, status):
        try:
            mix = np.zeros(frames)
            with self._lock:
                keep = []
                for c in self._clips:
                    n = min(frames, c.buf.size - c.pos)
                    if n > 0:
                        seg = c.buf[c.pos:c.pos + n]
                        if c.step:
                            g = np.clip(c.gain + c.step * np.arange(1, n + 1), 0.0, 1.0)
                            mix[:n] += seg * g
                            c.gain = float(g[-1])
                        else:
                            mix[:n] += seg
                        c.pos += n
                    if c.pos < c.buf.size and c.gain > 0.0:
                        keep.append(c)
                self._clips = keep
                for g in self._glides:
                    mix += g.render(frames)
                self._glides = [g for g in self._glides if not g.done]
            v0, v1 = self._gain, self._volume
            mix *= np.linspace(v0, v1, frames) if v0 != v1 else v1
            self._gain = v1
            # Soft knee: only overlapping crossfades ever get near full scale.
            over = np.abs(mix) > 0.8
            if over.any():
                x = mix[over]
                mix[over] = np.sign(x) * (0.8 + 0.2 * np.tanh((np.abs(x) - 0.8) / 0.2))
            outdata[:] = mix[:, None].astype(np.float32)
            self._rms = float(np.sqrt(np.mean(mix * mix))) if frames else 0.0
        except Exception:
            outdata.fill(0)

    def _on_poll(self):
        active = self.is_active()
        if active != self._active:
            self._active = active
            self.activityChanged.emit(active)
        self.level.emit(self._rms if active else 0.0)
        if active:
            self._quiet_since = None
        elif self._quiet_since is None:
            self._quiet_since = time.monotonic()
        elif time.monotonic() - self._quiet_since > self.IDLE_CLOSE:
            self.close()
