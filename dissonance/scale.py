"""Scale overlays: the ratios a scale defines, their names, the draft being picked and
the user's saved scales."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .music import freq_to_midi, INTERVAL_LABELS, parse_ratio, ratio_to_interval_name
from .presets import NamedStore

MAX_DEGREES = 128
MAX_NAME = 40
MIN_RATIO, MAX_RATIO = 0.25, 8.0
SAME_CENTS = 0.5            # ratios closer than this are one degree


@dataclass(frozen=True)
class Scale:
    """Degrees as (ratio, label), ascending. Only these ratios exist: nothing repeats
    at the octave."""

    name: str
    degrees: tuple

    @property
    def ratios(self):
        return [r for r, _ in self.degrees]

    def in_range(self, x0, x1):
        return [d for d in self.degrees if x0 <= d[0] <= x1]


def _cents_apart(a, b):
    return abs(1200.0 * math.log2(a / b))


def ratio_text(ratio):
    """'3/2' when the ratio is a simple fraction (denominator up to 64), else a decimal.
    Only float rounding is tolerated: a near miss such as a 12-TET step isn't a fraction."""
    for q in range(1, 65):
        p = round(ratio * q)
        if p >= 1 and abs(1200.0 * math.log2(ratio * q / p)) < 1e-6:
            return f"{p // math.gcd(p, q)}/{q // math.gcd(p, q)}"
    return f"{ratio:.4f}".rstrip("0").rstrip(".")


def default_degree_name(ratio):
    """Interval name for a degree the user didn't name."""
    return ratio_to_interval_name(ratio)


def _scale(name, pairs):
    return Scale(name, tuple(sorted(((float(r), n) for r, n in pairs), key=lambda d: d[0])))


def equal_temperament(n):
    n = int(n)
    if not 1 <= n <= 72:
        raise ValueError("Steps per octave must be between 1 and 72")
    if n == 12:
        names = INTERVAL_LABELS
    else:
        names = ["unison"] + [f"step {k}" for k in range(1, n)] + ["octave"]
    return _scale("12-TET" if n == 12 else f"{n}-TET",
                  [(2.0 ** (k / n), names[k]) for k in range(n + 1)])


MAJOR_STEPS = (0, 2, 4, 5, 7, 9, 11, 12)    # of 12-TET
_JUST_MAJOR = [("1/1", "unison"), ("9/8", "major 2nd"), ("5/4", "major 3rd"),
               ("4/3", "perfect 4th"), ("3/2", "perfect 5th"), ("5/3", "major 6th"),
               ("15/8", "major 7th"), ("2/1", "octave")]
_JUST_CHROMATIC = [("1/1", "unison"), ("16/15", "minor 2nd"), ("9/8", "major 2nd"),
                   ("6/5", "minor 3rd"), ("5/4", "major 3rd"), ("4/3", "perfect 4th"),
                   ("45/32", "tritone"), ("3/2", "perfect 5th"), ("8/5", "minor 6th"),
                   ("5/3", "major 6th"), ("9/5", "minor 7th"), ("15/8", "major 7th"),
                   ("2/1", "octave")]

def equal_major():
    full = equal_temperament(12)
    return _scale("12-TET major", [full.degrees[k] for k in MAJOR_STEPS])


def just_major_5limit():
    return _scale("5-limit just major", [(parse_ratio(r), n) for r, n in _JUST_MAJOR])


def just_chromatic_5limit():
    return _scale("5-limit just", [(parse_ratio(r), n) for r, n in _JUST_CHROMATIC])


just_chromatic = just_chromatic_5limit
just_major = just_major_5limit


def parse_degrees(text):
    """Degrees from text, or (None, reason). Entries are separated by commas or new lines,
    each 'ratio' or 'ratio=name'; a ratio is 1.5, 3/2 or 702c."""
    entries = [e.strip() for e in text.replace("\n", ",").split(",") if e.strip()]
    if not entries:
        return None, "Enter at least one ratio"
    if len(entries) > MAX_DEGREES:
        return None, f"At most {MAX_DEGREES} degrees"
    out = []
    for entry in entries:
        ratio_part, _, name = entry.partition("=")
        try:
            ratio = parse_ratio(ratio_part)
        except ValueError:
            return None, f"\u201c{ratio_part.strip()}\u201d is not a ratio (try 1.5, 3/2 or 702c)"
        if not MIN_RATIO <= ratio <= MAX_RATIO:
            return None, (f"{ratio_part.strip()}: ratios must be between "
                          f"{MIN_RATIO:g} and {MAX_RATIO:g}")
        if any(_cents_apart(ratio, r) < SAME_CENTS for r, _ in out):
            return None, f"{ratio_part.strip()} appears twice"
        name = " ".join(name.split())
        if len(name) > MAX_NAME:
            return None, f"{ratio_part.strip()}: keep the name under {MAX_NAME} characters"
        out.append((ratio, name or default_degree_name(ratio)))
    out.sort(key=lambda d: d[0])
    return tuple(out), None


def format_degrees(degrees):
    """Text parse_degrees reads back: just the ratios (exact fractions, else cents), with
    =name only for a name someone chose. Generated nearest-interval names are left out;
    parse_degrees gives them back."""
    def entry(ratio, name):
        text = ratio_text(ratio)
        if "/" not in text and "." in text:
            text = f"{1200.0 * math.log2(ratio):.4f}c"      # a decimal would lose precision
        name = " ".join(name.replace(",", " ").replace("=", " ").split())
        if name == default_degree_name(ratio):
            name = ""
        return f"{text}={name}" if name else text

    return ", ".join(entry(r, n) for r, n in degrees)


def octave_degrees(scale):
    """Fold octave-equivalent ratios into [1, 2): what built-in scales play and Scala exports."""
    if scale is None or not scale.degrees:
        raise ValueError("Choose a scale with at least one degree")
    out = []
    for ratio, _ in scale.degrees:
        if not math.isfinite(ratio) or ratio <= 0:
            raise ValueError("Scale ratios must be positive finite numbers")
        mantissa, _ = math.frexp(ratio)
        folded = mantissa * 2
        if not any(abs(math.log2(folded / old)) < 1e-10 for old in out):
            out.append(folded)
    return tuple(sorted(out))


def scala_pitches(scale):
    """The .scl pitch lines: the scale folded into one octave that repeats at 2/1.
    Scala's 1/1 is implicit, so it is not listed; fractions stay exact, others are cents."""
    pitches = []
    for ratio in octave_degrees(scale):
        if abs(math.log2(ratio)) < 1e-10:
            continue
        text = ratio_text(ratio)
        pitches.append(text if "/" in text else f"{1200.0 * math.log2(ratio):.6f}")
    pitches.append("2/1")
    return pitches


def scala_text(scale):
    """The scale as a Scala .scl file (see scala_pitches)."""
    pitches = scala_pitches(scale)
    description = " ".join(scale.name.split()) or "Dissonance Studio scale"
    lines = ["! Exported from Dissonance Studio", "!", description,
             f" {len(pitches)}", "!"] + [f" {p}" for p in pitches]
    return "\n".join(lines) + "\n"


def kbm_text(scale, fundamental):
    """A Scala .kbm keyboard mapping for *scale*'s .scl: consecutive keys play consecutive
    degrees, with 1/1 on the MIDI key nearest *fundamental* Hz, tuned to it exactly."""
    if not math.isfinite(fundamental) or fundamental <= 0:
        raise ValueError("Fundamental must be a positive finite frequency")
    root = min(127, max(0, round(freq_to_midi(fundamental))))
    size = len(scala_pitches(scale))
    lines = ["! Exported from Dissonance Studio",
             "! Size of map (0: consecutive keys play consecutive degrees):", "0",
             "! First MIDI note number to retune:", "0",
             "! Last MIDI note number to retune:", "127",
             "! Middle note where the first entry of the mapping is mapped to:", str(root),
             "! Reference note for which frequency is given:", str(root),
             "! Frequency to tune the above note to:", f"{fundamental:.6f}",
             "! Scale degree to consider as formal octave:", str(size),
             "! Mapping (none needed for consecutive keys)."]
    return "\n".join(lines) + "\n"


def toggle_degree(degrees, ratio):
    """*degrees* without the one at *ratio*, or with a new default-named one when there
    is none there. Raises ValueError for a ratio or count the overlay can't hold."""
    for d in degrees:
        if _cents_apart(d[0], ratio) < SAME_CENTS:
            return tuple(x for x in degrees if x is not d)
    if not MIN_RATIO <= ratio <= MAX_RATIO:
        raise ValueError(f"Ratios must be between {MIN_RATIO:g} and {MAX_RATIO:g}")
    if len(degrees) >= MAX_DEGREES:
        raise ValueError(f"At most {MAX_DEGREES} degrees")
    return tuple(sorted(list(degrees) + [(float(ratio), default_degree_name(ratio))],
                        key=lambda d: d[0]))


def layout_name_rows(items, gap=4.0, max_rows=3):
    """Row for each (centre x, width) of *items*, best first: the first row where it
    clears what's there, or None when no row has room."""
    rows = [[] for _ in range(max_rows)]
    out = []
    for cx, w in items:
        lo, hi = cx - w / 2 - gap / 2, cx + w / 2 + gap / 2
        for k, taken in enumerate(rows):
            if all(hi <= a or lo >= b for a, b in taken):
                taken.append((lo, hi))
                out.append(k)
                break
        else:
            out.append(None)
    return out


def place_name_boxes(items, bounds, blocks=(), rows=3, gap=2.0):
    """Where to put name boxes along the top of *bounds* (left, top, right, bottom).

    *items* are (centre x, width, height), best first; *blocks* are boxes to keep clear of.
    Each box takes the first row where it stays inside *bounds* and clears the boxes
    already placed (with *gap* sideways) and *blocks*. Returns a (left, top) per item,
    None for a name that cannot fit.
    """
    bl, bt, br, bb = bounds
    stride = max((h for _, _, h in items), default=0.0)
    taken = [tuple(b) for b in blocks]
    out = []
    for cx, w, h in items:
        spot = None
        if w <= br - bl - 2:
            left = min(max(cx - w / 2, bl + 1), br - 1 - w)
            for row in range(rows):
                top = bt + 1 + row * stride
                if top + h > bb - 1:
                    break
                if not any(left - gap < r and left + w + gap > l and top < b and top + h > t
                           for l, t, r, b in taken):
                    spot = (left, top)
                    taken.append((left, top, left + w, top + h))
                    break
        out.append(spot)
    return out


class ScaleStore(NamedStore):
    """Scales the user saved under a name, kept in scales.json in the app's data folder."""

    FILE, KEY, NOUN = "scales.json", "scales", "scale"

    def _load(self, name, entry):
        degrees = [(float(r), " ".join(str(n).split())) for r, n in entry["degrees"]]
        if degrees and all(math.isfinite(r) and r > 0 for r, _ in degrees):
            return _scale(name, degrees)
        return None

    def _dump(self, scale):
        return dict(degrees=[[r, l] for r, l in scale.degrees])

    def _reserved(self, low):
        return (low in {"off", "custom", "just intonation", "5-limit just", "5-limit just major"}
                or low.endswith(("-tet", "-tet major")))

    def save(self, name, degrees):
        name = name.strip()
        self._put(name, _scale(name, degrees))
