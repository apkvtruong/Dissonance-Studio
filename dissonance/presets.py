"""Built-in spectrum presets, spectrum parsing and the user's saved presets."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

from PySide6.QtCore import QObject, QStandardPaths, Signal


def _root_rolloff(freqs):
    """Amplitude 1/sqrt(ratio): 3 dB less per octave, the default for every preset."""
    return [1 / math.sqrt(f) for f in freqs]


_BAR = [1, 2.758, 5.406, 8.936, 13.35, 18.645]
_BONANG = [1, 1.52, 3.46, 3.92]
_SARON_S = [1, 2.76, 4.72, 5.92]
_SARON_K = [1, 2.39, 2.78, 4.75, 5.08, 5.96]

PRESETS = [
    ("Harmonic", [1, 2, 3, 4, 5, 6], _root_rolloff([1, 2, 3, 4, 5, 6])),
    ("Pan Flute (Odd Harmonics)", [1, 3, 5, 7, 9, 11], _root_rolloff([1, 3, 5, 7, 9, 11])),
    ("Glockenspiel (Ideal Bar)", _BAR, _root_rolloff(_BAR)),
    ("Bonang", _BONANG, _root_rolloff(_BONANG)),
    ("Saron (Swastigitha)", _SARON_S, _root_rolloff(_SARON_S)),
    ("Saron (Kyai Kaduk Manis)", _SARON_K, _root_rolloff(_SARON_K)),
]

_AMPS = ("Amplitudes are a generic 1/\u221an roll-off (n = frequency ratio, 3 dB/octave), "
         "not measured.")

PRESET_NOTES = {
    "Harmonic":
        "Harmonic partials 1\u20136. " + _AMPS,
    "Pan Flute (Odd Harmonics)":
        "Odd partials 1\u201311, as in Sethares' measured pan flute (TTSS Fig. 6.8); "
        "clarinets are similar. " + _AMPS,
    "Glockenspiel (Ideal Bar)":
        "Free\u2013free Euler\u2013Bernoulli bar (mode ratios exact to <0.06%), "
        "like a glockenspiel bar. Real xylophone and marimba bars are undercut to retune "
        "these. " + _AMPS,
    "Bonang":
        "Sethares' generic Javanese bonang kettle (TTSS \u00a710.3.3). Gamelans are "
        "individually tuned, so no spectrum is canonical. " + _AMPS + " Sethares uses "
        "equal amplitudes (\u00a710.5.1).",
    "Saron (Swastigitha)":
        "Sethares' generic saron key for gamelan Swastigitha, the median of its consistent "
        "partials (TTSS \u00a710.3.1). Near an ideal bar but with lower upper partials; he "
        "pairs it with a harmonic tone to explain that gamelan's pelog (Fig. 10.11). "
        + _AMPS,
    "Saron (Kyai Kaduk Manis)":
        "Sethares' generic saron for gamelan Kyai Kaduk Manis (1997), where the partials "
        "near 2.7 and 4.8 split into close pairs, apparently by design (TTSS \u00a710.3.1). "
        "Explains that gamelan's pelog with a harmonic tone (Fig. 10.12). " + _AMPS,
}


def format_partials(values):
    """The comma-separated text the spectrum fields use for a list of numbers."""
    return ", ".join(f"{v:.4g}" for v in values)


def parse_spectrum(freq_text, amp_text):
    """Spectrum dict from the two text fields, or (None, reason)."""
    try:
        freqs = [float(x.strip()) for x in freq_text.split(',')]
        amps = [float(x.strip()) for x in amp_text.split(',')]
    except ValueError:
        return None, "Partials and amplitudes must be comma-separated numbers"
    if not freqs or len(freqs) != len(amps):
        return None, "Partials and amplitudes need the same number of values"
    if not all(math.isfinite(v) for v in freqs + amps):
        return None, "Values must be finite numbers"
    if min(freqs) <= 0:
        return None, "Partial ratios must be greater than 0"
    return {"freq": freqs, "amp": amps}, None


class PresetStore(QObject):
    """Spectra the user saved under a name, kept in presets.json in the app's data folder."""

    changed = Signal()
    MAX_NAME = 40

    def __init__(self, path=None, parent=None):
        super().__init__(parent)
        if path is None:
            folder = QStandardPaths.writableLocation(QStandardPaths.AppDataLocation)
            path = Path(folder or Path.home()) / "presets.json"
        self.path = Path(path)
        self._items = {}            # name -> (freqs, amps), in the order saved
        self.load_error = None
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            for item in data.get("presets", []):
                name = str(item["name"]).strip()
                freqs = [float(x) for x in item["freq"]]
                amps = [float(x) for x in item["amp"]]
                if name and freqs and len(freqs) == len(amps) and min(freqs) > 0:
                    self._items[name] = (freqs, amps)
        except FileNotFoundError:
            pass
        except Exception as exc:
            self.load_error = f"Couldn't read saved presets ({exc})"

    def names(self):
        return list(self._items)

    def get(self, name):
        return self._items.get(name)

    def validate_name(self, name):
        """Why *name* can't be used, or None."""
        name = name.strip()
        if not name:
            return "Give the preset a name"
        if len(name) > self.MAX_NAME:
            return f"Keep the name under {self.MAX_NAME} characters"
        low = name.lower()
        if low in {p[0].lower() for p in PRESETS} | {"custom"} or low.startswith("same as"):
            return f"\u201c{name}\u201d is a built-in name"
        return None

    def save(self, name, freqs, amps):
        items = dict(self._items)
        items[name.strip()] = ([float(f) for f in freqs], [float(a) for a in amps])
        self._write(items)

    def delete(self, name):
        """Remove *name*; returns its (freqs, amps) so it can be restored."""
        items = dict(self._items)
        item = items.pop(name, None)
        if item is not None:
            self._write(items)
        return item

    def _write(self, items):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        payload = {"version": 1, "presets": [dict(name=n, freq=f, amp=a)
                                             for n, (f, a) in items.items()]}
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)
        self._items = items
        self.changed.emit()
