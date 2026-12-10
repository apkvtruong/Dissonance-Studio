"""Additive synthesis, WAV export and the click-free audio engine."""

from __future__ import annotations

import math
import sys
import threading
import time
import wave
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import sounddevice as sd

from PySide6.QtCore import QObject, QTimer, Signal


SAMPLE_RATE = 44100
DURATION = 1.5


PLAY_STYLES = {
    # name: (attack s, decay time constant of the fundamental in s or None to sustain,
    #        seconds played on a click)
    "Pluck": (0.004, 0.55, 3.0),            # the first style is the app's default
    "Sustain": (0.05, None, DURATION),
}
ARPEGGIO_GAP = 0.22
END_FADE = 0.05         # release of a sustained sound, in seconds
DECAY_TAIL = 0.6        # a decaying sound eases to silence over this last stretch
MIN_RAMP = 0.002        # shortest envelope stage, so no level change is a step


@dataclass(frozen=True)
class Envelope:
    """A custom ADSR envelope shared by every synthesized sound that uses it.

    While a note is held its level rises linearly from 0 to 1 over *attack* seconds,
    falls linearly to *sustain* (0-1) over *decay* seconds and stays there; on release
    it falls linearly from wherever it is to 0 over *release* seconds. A clicked sound
    lasts *length* seconds, its release included. Stages shorter than MIN_RAMP take
    MIN_RAMP, so a 0 s stage is as abrupt as possible without clicking.
    """

    attack: float = 0.01
    decay: float = 0.3
    sustain: float = 0.6
    release: float = 0.3
    length: float = 1.5

    LIMITS: ClassVar[dict] = dict(attack=(0.0, 10.0), decay=(0.0, 10.0),
                                  sustain=(0.0, 1.0), release=(0.0, 10.0),
                                  length=(0.05, 60.0))

    def __post_init__(self):
        for name, (low, high) in self.LIMITS.items():
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a number")
            value = float(value)
            if not (math.isfinite(value) and low <= value <= high):
                raise ValueError(f"{name} must be between {low:g} and {high:g}")
            object.__setattr__(self, name, value)

    def stages(self):
        """Effective (attack, decay, release) seconds, each at least MIN_RAMP."""
        return (max(self.attack, MIN_RAMP), max(self.decay, MIN_RAMP),
                max(self.release, MIN_RAMP))

    def finite_release(self, length):
        """The release of a sound *length* seconds long: at most half of it."""
        return min(self.stages()[2], length / 2)

    def held(self, t):
        """Level at *t* seconds after the onset (an array) while the note is held."""
        attack, decay, _ = self.stages()
        return np.interp(t, (0.0, attack, attack + decay), (0.0, 1.0, self.sustain),
                         left=0.0, right=self.sustain)

    def levels(self, t, gate=None, release=None):
        """Level at times *t* (seconds after the onset) of a note released *gate*
        seconds after the onset (None: still held), over *release* seconds (by default
        its own release)."""
        t = np.asarray(t, dtype=float)
        env = self.held(t)
        if gate is None:
            return env
        release = self.stages()[2] if release is None else max(float(release), 1e-9)
        start = float(self.held(float(gate)))
        fall = start * np.clip(1.0 - (t - gate) / release, 0.0, 1.0)
        return np.where(t >= gate, fall, env)

    def is_silent_after(self, t):
        """Whether a held note is, and stays, silent from *t* seconds after its onset."""
        attack, decay, _ = self.stages()
        return self.sustain == 0.0 and t >= attack + decay


def style_name(style):
    """A playback style's display name: a PLAY_STYLES name, or Custom for an Envelope."""
    return "Custom" if isinstance(style, Envelope) else str(style)


def synthesize_multi(spectra_and_ratios, ref_freq, duration=None, style="Sustain",
                     arpeggio=False):
    """Synthesize voices, each with its own spectrum and pitch ratio.

    *style* picks the envelope: a PLAY_STYLES name or an Envelope, whose release ends
    the sound; *arpeggio* brings the voices in from the lowest pitch to the highest,
    ARPEGGIO_GAP apart.
    """
    envelope = style if isinstance(style, Envelope) else None
    if envelope is None:
        attack, decay, default_len = PLAY_STYLES[style]
    else:
        attack, decay, default_len = None, None, envelope.length
    duration = default_len if duration is None else duration
    gap = ARPEGGIO_GAP if arpeggio and len(spectra_and_ratios) > 1 else 0.0
    n = int(SAMPLE_RATE * (duration + gap * (len(spectra_and_ratios) - 1)))
    t = np.arange(n) / SAMPLE_RATE
    if envelope is not None:
        # Every voice is released together, reaching 0 on the last sample.
        release = envelope.finite_release(duration)
        gate = (n - 1) / SAMPLE_RATE - release

    signal = np.zeros(n)
    order = sorted(range(len(spectra_and_ratios)), key=lambda i: spectra_and_ratios[i][1])
    entry = {voice: slot * gap for slot, voice in enumerate(order)}
    for v, (spectrum, ratio) in enumerate(spectra_and_ratios):
        local = t - entry[v]
        on = local >= 0.0
        lt = np.where(on, local, 0.0)
        if envelope is None:
            onset = np.clip(lt / attack, 0.0, 1.0) * on
        else:
            onset = envelope.levels(local, gate - entry[v], release)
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
    # A custom envelope's release already ends the sound; the stock styles fade out here.
    if envelope is None and decay is None:
        fade = min(int(END_FADE * SAMPLE_RATE), n // 2)
        if fade > 0:
            signal[-fade:] *= np.linspace(1, 0, fade)
    elif envelope is None:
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
    """Phase-continuous additive voices whose pitch ratios, the frequency ratios and
    amplitudes of their partials, and the fundamental, glide toward a target."""

    TAU = 0.03       # glide time constant: smooth, but still follows the mouse closely
    ATTACK = 0.05    # the same fade-in as a Sustain click
    RELEASE = 0.06

    def __init__(self, voices, ref_freq, loudest=(), envelope=None):
        """*loudest*: other spectra the glide may change to; its level is set so even
        the loudest of them doesn't clip. *envelope*: a custom Envelope, held until
        the glide is released, instead of the plain fade in and out."""
        self.envelope = envelope
        self.pos = 0            # samples rendered, for the envelope
        self.gate = None        # seconds from the onset to the envelope's release
        self.fr, self.amp = self._partials(voices)
        self.owner = np.concatenate([np.full(len(spec["freq"]), v)
                                     for v, (spec, _) in enumerate(voices)])
        self.fr_target, self.amp_target = self.fr.copy(), self.amp.copy()
        self.ref = self.ref_target = float(ref_freq)
        self.cur = np.log(np.array([float(r) for _, r in voices]))
        self.target = self.cur.copy()
        self.phase = np.zeros(self.fr.size)
        self.env = 0.0
        self.releasing = False
        self.done = False
        # Match a clicked sound's loudness: synthesize_multi peak-normalises to 0.7.
        peak = max([self._peak(self.fr, self.amp)]
                   + [self._peak(*self._partials(v)) for v in loudest])
        self.scale = 0.7 / peak if peak > 0 else 0.0

    @staticmethod
    def _partials(voices):
        fr, amp = [], []
        for spec, _ in voices:
            f = np.asarray(spec["freq"], dtype=float)
            fr.append(f)
            amp.append(max(1.0 / len(f), 0.5) * np.asarray(spec["amp"], dtype=float))
        return np.concatenate(fr), np.concatenate(amp)

    def _peak(self, fr, amp):
        if fr.size != self.owner.size:
            return 0.0
        t = np.arange(int(0.5 * SAMPLE_RATE)) / SAMPLE_RATE
        f0 = self.ref * np.exp(self.cur)[self.owner] * fr
        return float(np.max(np.abs(np.sin(2 * np.pi * np.outer(t, f0)) @ amp)))

    def set_ratios(self, ratios):
        self.target = np.log(np.asarray(ratios, dtype=float))

    def set_spectra(self, voices):
        """Glide the partials toward *voices*' spectra; False if their layout differs."""
        fr, amp = self._partials(voices)
        if fr.size != self.fr.size:
            return False
        self.fr_target, self.amp_target = fr, amp
        return True

    def set_ref(self, ref_freq):
        self.ref_target = float(ref_freq)

    def render(self, n):
        a = 1.0 - math.exp(-n / (SAMPLE_RATE * self.TAU))
        new = self.cur + (self.target - self.cur) * a
        ref_new = self.ref + (self.ref_target - self.ref) * a
        fr_new = self.fr + (self.fr_target - self.fr) * a
        amp_new = self.amp + (self.amp_target - self.amp) * a
        ramp = (np.arange(n) / max(n, 1))[:, None]
        logr = self.cur[None, :] + (new - self.cur)[None, :] * ramp
        ref = self.ref + (ref_new - self.ref) * ramp
        dfr, damp = fr_new - self.fr, amp_new - self.amp
        # Unchanged partial frequencies or amplitudes (the usual case) need no matrix.
        fr = self.fr[None, :] + dfr[None, :] * ramp if dfr.any() else self.fr
        inc = ((2 * np.pi / SAMPLE_RATE) * ref * np.exp(logr))[:, self.owner]
        inc *= fr
        ph = np.cumsum(inc, axis=0)
        ph += self.phase
        ph -= inc
        self.phase = np.mod(ph[-1] + inc[-1], 2 * np.pi)
        np.sin(ph, out=ph)
        out = ph @ self.amp
        if damp.any():
            out += (ph @ damp) * ramp[:, 0]
        self.cur, self.fr, self.amp, self.ref = new, fr_new, amp_new, ref_new
        if self.envelope is not None:
            env = self._enveloped(n)
        else:
            step = (-1.0 / (self.RELEASE * SAMPLE_RATE) if self.releasing
                    else 1.0 / (self.ATTACK * SAMPLE_RATE))
            env = np.clip(self.env + step * np.arange(1, n + 1), 0.0, 1.0)
            self.env = float(env[-1])
            if self.releasing and self.env <= 0.0:
                self.done = True
        out *= env
        out *= self.scale
        return out

    def _enveloped(self, n):
        if self.releasing and self.gate is None:
            self.gate = self.pos / SAMPLE_RATE
        t = (self.pos + np.arange(n)) / SAMPLE_RATE
        env = self.envelope.levels(t, self.gate)
        self.pos += n
        self.env = float(env[-1])
        if self.gate is not None and t[-1] - self.gate >= self.envelope.stages()[2]:
            self.done = True
        return env


class _Note:
    """A fixed-pitch streaming instrument voice, independent of clicks and glides."""

    MAX_PARTIALS = 256
    # Rows x partials of the cached per-note basis (2 MB); larger callbacks render directly.
    BASIS_LIMIT = 131072
    DIRECT_BLOCK = 65536   # samples x partials per temporary block in direct rendering

    def __init__(self, spectrum, ratio, ref_freq, style, velocity):
        """*style*: a PLAY_STYLES name, or an Envelope held until release()."""
        self.envelope = style if isinstance(style, Envelope) else None
        if self.envelope is None:
            attack, decay, duration = PLAY_STYLES[style]
        else:
            attack, decay, duration = self.envelope.stages()[0], None, None
        ratio, ref_freq, velocity = float(ratio), float(ref_freq), float(velocity)
        if (not math.isfinite(ratio) or ratio <= 0
                or not math.isfinite(ref_freq) or ref_freq <= 0
                or not math.isfinite(velocity) or not 0.0 <= velocity <= 1.0):
            raise ValueError("Pitch must be finite and positive; velocity must be in [0, 1]")
        fr = np.asarray(spectrum["freq"], dtype=float)
        amp = np.asarray(spectrum["amp"], dtype=float)
        if (fr.ndim != 1 or amp.ndim != 1 or not 0 < fr.size <= self.MAX_PARTIALS
                or fr.shape != amp.shape or not np.isfinite(fr).all()
                or not np.isfinite(amp).all() or (fr <= 0).any() or (amp < 0).any()):
            raise ValueError("Spectrum needs matching finite positive frequencies and "
                             f"nonnegative amplitudes (1–{self.MAX_PARTIALS} partials)")
        base = ratio * ref_freq
        if not math.isfinite(base) or base <= 0:
            raise ValueError("Pitch is out of range")
        audible = (fr < (SAMPLE_RATE / 2) / base) & (amp > 0)
        if not audible.any():
            raise ValueError("Spectrum has no audible partials below Nyquist")
        self.fr = fr[audible]
        self.freq = base * self.fr
        amp = amp[audible]
        # A conservative peak bound avoids a long pre-render and leaves velocity linear.
        amp /= amp.max()
        self.amp = amp * (0.7 * velocity / amp.sum())
        self.omega = 2 * np.pi * self.freq
        self.attack = attack * SAMPLE_RATE
        self.decay = (None if decay is None else
                      np.maximum(0.2, 1.0 + 0.35 * (self.fr - 1.0)) / decay)
        self._basis = None
        self.length = None if decay is None else int(duration * SAMPLE_RATE)
        # Samples of a decaying note's closing taper (as in synthesize_multi); 0 for a sustain.
        self.tail = 0 if decay is None else min(int(DECAY_TAIL * SAMPLE_RATE), self.length // 2)
        self.pos = 0
        self.release_pos = None
        self.release_gain = 1.0
        self.gate = None        # seconds from the onset to a custom envelope's release
        self.done = False

    def release(self):
        if self.release_pos is None:
            self.release_pos = 0
            self.release_gain = min(self.pos / self.attack, 1.0)
            self.gate = self.pos / SAMPLE_RATE

    def level(self):
        """Estimated RMS of the note at its current position, before the volume: the
        power of its decayed partials under the release and tail envelopes. The attack
        counts as complete, so a note not yet rendered already reports its level."""
        if self.done:
            return 0.0
        t = self.pos / SAMPLE_RATE
        if self.envelope is not None:
            if self.gate is None:
                t = max(t, self.envelope.stages()[0])
            env = float(self.envelope.levels(t, self.gate))
            return env * math.sqrt(float(self.amp @ self.amp) / 2)
        amp = self.amp if self.decay is None else self.amp * np.exp(-t * self.decay)
        env = 1.0
        if self.release_pos is not None:
            env = self.release_gain * max(
                0.0, 1.0 - self.release_pos / (END_FADE * SAMPLE_RATE))
        fade = self.tail
        if fade > 1:
            tail = min(max((self.pos - (self.length - fade)) / (fade - 1), 0.0), 1.0)
            env *= 0.5 + 0.5 * math.cos(math.pi * tail)
        return env * math.sqrt(float(amp @ amp) / 2)

    def audible(self, threshold):
        """Whether the note still sounds at *threshold* RMS or more; an unreleased
        stock sustain always does, since it holds until its key is released."""
        if (self.envelope is None and self.decay is None and self.release_pos is None
                and not self.done):
            return True
        return self.level() >= threshold

    def prepare(self, frames):
        """Build the basis for *frames*-sample callbacks ahead of the audio thread."""
        if frames * self.omega.size <= self.BASIS_LIMIT:
            self._basis_rows(frames)

    def _basis_rows(self, frames):
        """Rows k < frames of z**k per partial, z = exp((i w - d) / SR), viewed as
        interleaved real and imaginary parts; built once and reused by every callback."""
        if self._basis is None or self._basis.shape[0] < frames:
            rate = -self.decay if self.decay is not None else 0.0
            rate = rate + 1j * self.omega
            z = np.empty((frames, self.omega.size), dtype=complex)
            z[0] = 1.0
            size = 1
            # Doubling: rows [size, 2 size) are rows [0, size) times z**size, which is
            # computed directly, so rounding grows only with the number of doublings.
            while size < frames:
                m = min(size, frames - size)
                np.multiply(z[:m], np.exp(rate * (size / SAMPLE_RATE)), out=z[size:size + m])
                size += m
            self._basis = z.view(np.float64)
        return self._basis

    def _render_direct(self, t, out):
        """Sum the partials at times *t* into *out*, a block of partials at a time."""
        out[:] = 0.0
        step = max(1, self.DIRECT_BLOCK // t.size)
        for s in range(0, self.omega.size, step):
            block = np.multiply.outer(t, self.omega[s:s + step])
            np.sin(block, out=block)
            if self.decay is not None:
                decay = np.multiply.outer(t, -self.decay[s:s + step])
                block *= np.exp(decay, out=decay)
            out += block @ self.amp[s:s + step]

    def _envelope_levels(self, n):
        """The custom envelope over the next *n* samples (a constant while sustaining);
        marks the note done once it has fallen silent for good."""
        envelope = self.envelope
        attack, decay, release = envelope.stages()
        t0 = self.pos / SAMPLE_RATE
        if self.gate is None and t0 >= attack + decay:
            self.done = envelope.is_silent_after(t0)
            return envelope.sustain
        t = (self.pos + np.arange(n)) / SAMPLE_RATE
        env = envelope.levels(t, self.gate)
        if self.gate is not None and t[-1] - self.gate >= release:
            self.done = True
        return env

    def render(self, frames):
        result = np.zeros(frames)
        n = frames if self.length is None else min(frames, self.length - self.pos)
        if n <= 0:
            self.done = True
            return result
        samples = None
        env = None
        fade = self.tail
        if self.envelope is not None:
            env = self._envelope_levels(n)
        # Past the attack, before any release or tail, the envelope is exactly 1.
        elif (self.release_pos is not None or self.pos < self.attack
                or (fade > 1 and self.pos + n > self.length - fade)):
            samples = self.pos + np.arange(n)
            env = np.clip(samples / self.attack, 0.0, 1.0)
            if self.release_pos is not None:
                release = self.release_pos + np.arange(1, n + 1)
                env = np.minimum(env, self.release_gain *
                                 np.clip(1.0 - release / (END_FADE * SAMPLE_RATE), 0.0, 1.0))
                self.release_pos += n
                self.done = self.release_pos >= END_FADE * SAMPLE_RATE
            if fade > 1:
                tail = np.clip((samples - (self.length - fade)) / (fade - 1), 0.0, 1.0)
                env *= 0.5 + 0.5 * np.cos(np.pi * tail)
        t0 = self.pos / SAMPLE_RATE
        if frames * self.omega.size <= self.BASIS_LIMIT:
            # sin(w(t0 + k/SR)) e^(-d(t0 + k/SR)) = g (Re z**k sin(w t0) + Im z**k cos(w t0))
            # with g = e^(-d t0), so a callback is one product with a cached basis.
            phase = self.omega * t0
            gain = self.amp if self.decay is None else self.amp * np.exp(-t0 * self.decay)
            coef = np.empty(2 * phase.size)
            np.multiply(gain, np.sin(phase), out=coef[0::2])
            np.multiply(gain, np.cos(phase), out=coef[1::2])
            np.matmul(self._basis_rows(frames)[:n], coef, out=result[:n])
        else:
            if samples is None:
                samples = self.pos + np.arange(n)
            self._render_direct(samples / SAMPLE_RATE, result[:n])
        if env is not None:
            result[:n] *= env
        self.pos += n
        if self.length is not None and self.pos >= self.length:
            self.done = True
        return result


class AudioEngine(QObject):
    """One output stream: crossfading clicks, mouse glides and polyphonic notes."""

    activityChanged = Signal(bool)
    level = Signal(float)
    failed = Signal(str)

    XFADE = 0.025
    STOP_FADE = 0.03
    MAX_NOTES = 64
    MAX_NOTE_PARTIALS = 2048
    # Close the device after this much silence; an open stream keeps Windows awake.
    IDLE_CLOSE = 8.0

    def __init__(self, parent=None):
        super().__init__(parent)
        self._lock = threading.Lock()
        self._clips = []
        self._glides = []
        self._notes = []
        self._volume = 1.0
        self._gain = 1.0
        self._stream = None
        self._rms = 0.0
        self._frames = 0        # the last callback's size, to prepare notes for it
        self._active = False
        self._quiet_since = None
        self._poll = QTimer(self)
        self._poll.setInterval(40)
        self._poll.timeout.connect(self._on_poll)

    # ── public API ─────────────────────────────────────────────────────────

    def note_on(self, spectrum, ratio, ref_freq, style="Pluck", velocity=1.0):
        """Start an independent fixed-pitch note; return an opaque handle or None.

        Velocity is normalized MIDI gain in [0, 1]; *style* is a PLAY_STYLES name or an
        Envelope. Limits: 64 notes, 256 partials
        per spectrum, 2048 audible partials in total. Invalid inputs, exhausted
        capacity and unavailable output emit failed; voices are not stolen.
        """
        try:
            note = _Note(spectrum, ratio, ref_freq, style, velocity)
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            self.failed.emit(f"Invalid instrument note ({exc})")
            return None
        if not self._open():
            return None
        if self._frames:
            note.prepare(self._frames)
        with self._lock:
            full = (len(self._notes) >= self.MAX_NOTES
                    or sum(n.freq.size for n in self._notes) + note.freq.size
                    > self.MAX_NOTE_PARTIALS)
            if not full:
                self._notes.append(note)
        if full:
            self.failed.emit(f"Instrument voice limit reached ({self.MAX_NOTES} notes, "
                             f"{self.MAX_NOTE_PARTIALS} partials)")
            return None
        self._quiet_since = None
        return note

    def note_off(self, handle, force=False):
        """Release a held Sustain or custom envelope; Pluck rings naturally unless
        force is True."""
        with self._lock:
            for note in self._notes:
                if note is handle and (force or note.decay is None):
                    note.release()
                    break

    def stop_notes(self):
        """Release all instrument voices, leaving clicked sounds and glides intact."""
        with self._lock:
            for note in self._notes:
                note.release()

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

    def glide_begin(self, voices, ref_freq, loudest=(), envelope=None):
        """Start a held sound that can glide; returns its handle, or None without audio.

        *envelope*: a custom Envelope to shape it, instead of a plain fade in and out."""
        if not self._open():
            return None
        glide = _Glide(voices, ref_freq, loudest, envelope)
        with self._lock:
            for c in self._clips:
                c.fade(self.XFADE)
            for g in self._glides:
                g.releasing = True
            self._glides.append(glide)
        self._quiet_since = None
        return glide

    def glide_to(self, ratios):
        with self._lock:
            if self._glides and not self._glides[-1].releasing:
                self._glides[-1].set_ratios(ratios)

    def glide_spectra(self, glide, voices):
        """Glide *glide*'s partials to *voices*' spectra; False if it has ended or they
        no longer fit it (a voice gained or lost partials)."""
        with self._lock:
            return (glide in self._glides and not glide.releasing
                    and glide.set_spectra(voices))

    def glide_ref(self, glide, ref_freq):
        """Glide *glide*'s fundamental to *ref_freq* Hz; False if it has ended."""
        with self._lock:
            if glide not in self._glides or glide.releasing:
                return False
            glide.set_ref(ref_freq)
            return True

    def glide_release(self, glide):
        with self._lock:
            glide.releasing = True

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
            for note in self._notes:
                note.release()

    def set_volume(self, value):
        self._volume = float(np.clip(value, 0.0, 1.0))

    def is_active(self):
        return bool(self._clips or self._glides or self._notes)

    def close(self):
        self._poll.stop()
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
        with self._lock:
            self._notes.clear()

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
                stream = None
                try:
                    stream = sd.OutputStream(samplerate=SAMPLE_RATE, channels=channels,
                                             dtype="float32", callback=self._callback,
                                             **kwargs)
                    stream.start()
                except Exception as exc:
                    last = exc
                    if stream is not None:
                        try:
                            stream.close()
                        except sd.PortAudioError as cleanup_error:
                            self.failed.emit(
                                f"Couldn't close failed audio output ({cleanup_error})")
                    continue
                self._stream = stream
                self._poll.start()
                return True
        self.failed.emit(f"No audio output available ({last})")
        return False

    def _callback(self, outdata, frames, time_info, status):
        try:
            self._frames = frames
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
                for note in self._notes:
                    mix += note.render(frames)
                self._notes = [note for note in self._notes if not note.done]
            v0, v1 = self._gain, self._volume
            mix *= np.linspace(v0, v1, frames) if v0 != v1 else v1
            self._gain = v1
            # Soft knee for overlapping voices and crossfades.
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
