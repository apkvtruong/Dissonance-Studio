"""Interval names, just ratios, note names and shared partials."""

from __future__ import annotations

import math

import numpy as np


INTERVAL_LABELS = [
    'unison', 'minor 2nd', 'major 2nd', 'minor 3rd', 'major 3rd',
    'perfect 4th', 'tritone', 'perfect 5th', 'minor 6th', 'major 6th',
    'minor 7th', 'major 7th', 'octave'
]


def ratio_to_interval_name(ratio):
    """Label with nearest 12-TET interval and show cents deviation."""
    cents = 1200 * np.log2(ratio)
    nearest_semitone = round(cents / 100)
    deviation_cents = cents - nearest_semitone * 100

    if 0 <= nearest_semitone < len(INTERVAL_LABELS):
        name = INTERVAL_LABELS[nearest_semitone]
    else:
        name = f"{nearest_semitone} semitones"

    if abs(deviation_cents) < 2:
        return name
    elif deviation_cents > 0:
        return f"{name} +{deviation_cents:.0f}\u00a2"
    else:
        return f"{name} {deviation_cents:.0f}\u00a2"


def ratio_to_cents(ratio):
    return 1200 * np.log2(ratio)


RATIO_HELP = "a ratio like 1.5, 3/2 or 702c (cents)"


def parse_ratio(text):
    """A frequency ratio from '1.5', '3/2' or cents ('702c', '702¢', '702 cents').

    Raises ValueError unless the result is a finite ratio above 0.
    """
    t = text.strip().lower().replace("\u00a2", "c")
    try:
        for unit in ("cents", "cent", "c"):
            if t.endswith(unit):
                ratio = 2.0 ** (float(t[:-len(unit)]) / 1200.0)
                break
        else:
            if "/" in t:
                num, den = t.split("/")
                ratio = float(num) / float(den)
            else:
                ratio = float(t)
    except (ZeroDivisionError, OverflowError):
        ratio = math.nan
    if not (math.isfinite(ratio) and ratio > 0):
        raise ValueError(f"{text!r} is not a positive ratio")
    return ratio


def parse_ratios(text):
    """Comma-separated ratios in any parse_ratio form."""
    return [parse_ratio(part) for part in text.split(",")]


NOTE_NAMES = ("C", "C\u266f", "D", "D\u266f", "E", "F", "F\u266f", "G", "G\u266f", "A",
              "A\u266f", "B")
A4_HZ = 440.0
# The 88 keys of a piano, A0 to C8, as MIDI note numbers.
PIANO_LOW, PIANO_HIGH = 21, 108


def midi_to_freq(midi):
    return A4_HZ * 2.0 ** ((midi - 69) / 12.0)


def freq_to_midi(freq):
    return 69.0 + 12.0 * math.log2(freq / A4_HZ)


def note_name(midi):
    """Scientific pitch name of a MIDI note, e.g. 60 -> 'C4'."""
    midi = int(midi)
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


def describe_freq(freq):
    """(nearest MIDI note, its name, cents *freq* is sharp of it), 12-TET at A4 = 440 Hz."""
    m = freq_to_midi(freq)
    n = int(round(m))
    return n, note_name(n), (m - n) * 100.0


def note_text(freq):
    """'C4', or 'D4 +37¢' when *freq* is off the equal-tempered pitch."""
    _, name, cents = describe_freq(freq)
    return name if round(cents) == 0 else f"{name} {cents:+.0f}\u00a2"


def format_hz(freq):
    return f"{freq:.2f}".rstrip("0").rstrip(".")


def just_ratio(ratio, max_den=16, max_num=48, tol_cents=12.0):
    """Simplest p/q near *ratio*: (p, q, cents ratio is sharp of p/q), or None."""
    if not ratio > 0:
        return None
    cents = 1200 * math.log2(ratio)
    cands = []
    for q in range(1, max_den + 1):
        p = round(ratio * q)
        if 1 <= p <= max_num and math.gcd(p, q) == 1:
            cands.append((p, q, cents - 1200 * math.log2(p / q)))
    if not cands:
        return None
    close = [c for c in cands if abs(c[2]) <= tol_cents]
    if close:
        return min(close, key=lambda c: (c[0] * c[1], abs(c[2])))
    return min(cands, key=lambda c: abs(c[2]))


def triad_proportion(rb, rc, max_base=24, tol_cents=12.0):
    """Smallest whole-number chord a:b:c matching 1 : rb : rc, with cents offsets."""
    for a in range(1, max_base + 1):
        b, c = round(a * rb), round(a * rc)
        if b < 1 or c < 1:
            continue
        eb = 1200 * math.log2(rb * a / b)
        ec = 1200 * math.log2(rc * a / c)
        if abs(eb) <= tol_cents and abs(ec) <= tol_cents:
            g = math.gcd(math.gcd(a, b), c)
            return a // g, b // g, c // g, eb, ec
    return None


def cents_text(off):
    return "exact" if abs(off) < 0.05 else f"{off:+.1f}\u00a2"


MATCH_CENTS = 5.0


def shared_partials(voices, ref_freq):
    """Partials of different voices within MATCH_CENTS of each other.

    *voices*: list of (letter, spectrum, ratio). Returns [(freq Hz, height)], where
    height is the louder of the two normalised amplitudes.
    """
    parts = []
    for _, spec, ratio in voices:
        f = ref_freq * ratio * np.asarray(spec["freq"], dtype=float)
        a = np.abs(np.asarray(spec["amp"], dtype=float))
        a = a / a.max() if a.size and a.max() > 0 else a
        parts.append((f, a))
    out = []
    for i in range(len(parts)):
        for j in range(i + 1, len(parts)):
            (fi, ai), (fj, aj) = parts[i], parts[j]
            F1, F2 = (g.ravel() for g in np.meshgrid(fi, fj, indexing='ij'))
            A1, A2 = (g.ravel() for g in np.meshgrid(ai, aj, indexing='ij'))
            cents = 1200 * np.abs(np.log2(F2 / F1))
            for k in np.nonzero((cents < MATCH_CENTS) & (np.minimum(A1, A2) > 0.02))[0]:
                out.append((float(F1[k]), float(max(A1[k], A2[k]))))
    return out
