"""Built-in spectrum presets, spectrum parsing and the user's saved presets, on the
NamedStore that saved scales share."""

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


def data_path(path, filename):
    """*path*, or *filename* in the app's data folder when *path* is None."""
    if path is None:
        folder = QStandardPaths.writableLocation(QStandardPaths.AppDataLocation)
        path = Path(folder or Path.home()) / filename
    return Path(path)


def write_json(path, payload, ensure_ascii=True):
    """Write *payload* to *path* as indented JSON, replacing the file in one step."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=ensure_ascii), encoding="utf-8")
    os.replace(tmp, path)


class NamedStore(QObject):
    """Things the user saved under a name, in the order saved, kept as JSON in FILE in the
    app's data folder: {"version": 1, KEY: [{"name": ..., **fields}, ...]}. Subclasses
    read (_load) and write (_dump) an item's fields, add save(), and say which names are
    built in (_reserved); NOUN names the thing in messages."""

    changed = Signal()
    MAX_NAME = 40
    FILE = KEY = NOUN = ""

    def __init__(self, path=None, parent=None):
        super().__init__(parent)
        self.path = data_path(path, self.FILE)
        self._items = {}            # name -> item, in the order saved
        self.load_error = None
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            for entry in data.get(self.KEY, []):
                name = str(entry["name"]).strip()
                item = self._load(name, entry)
                if name and item is not None:
                    self._items[name] = item
        except FileNotFoundError:
            pass
        except Exception as exc:
            self.load_error = f"Couldn't read saved {self.NOUN}s ({exc})"

    def _load(self, name, entry):
        """The item in *entry* (saved as *name*), or None if it isn't usable; may raise
        if *entry* is malformed."""
        raise NotImplementedError

    def _dump(self, item):
        """The fields saved for *item*, after its name."""
        raise NotImplementedError

    def _reserved(self, low):
        """Whether the lower-cased name *low* is one of the built-in names."""
        return False

    def names(self):
        return list(self._items)

    def get(self, name):
        return self._items.get(name)

    def validate_name(self, name):
        """Why *name* can't be used, or None."""
        name = name.strip()
        if not name:
            return f"Give the {self.NOUN} a name"
        if len(name) > self.MAX_NAME:
            return f"Keep the name under {self.MAX_NAME} characters"
        if self._reserved(name.lower()):
            return f"\u201c{name}\u201d is a built-in name"
        return None

    def _put(self, name, item):
        items = dict(self._items)
        items[name] = item
        self._write(items)

    def delete(self, name):
        """Remove *name*; returns its item so it can be restored."""
        items = dict(self._items)
        item = items.pop(name, None)
        if item is not None:
            self._write(items)
        return item

    def _write(self, items):
        write_json(self.path, {"version": 1, self.KEY: [dict(name=n, **self._dump(item))
                                                       for n, item in items.items()]})
        self._items = items
        self.changed.emit()


class PresetStore(NamedStore):
    """Spectra the user saved under a name, kept in presets.json in the app's data folder."""

    FILE, KEY, NOUN = "presets.json", "presets", "preset"

    def _load(self, name, entry):
        freqs = [float(x) for x in entry["freq"]]
        amps = [float(x) for x in entry["amp"]]
        return (freqs, amps) if freqs and len(freqs) == len(amps) and min(freqs) > 0 else None

    def _dump(self, item):
        freqs, amps = item
        return dict(freq=freqs, amp=amps)

    def _reserved(self, low):
        return low in {p[0].lower() for p in PRESETS} | {"custom"} or low.startswith("same as")

    def save(self, name, freqs, amps):
        self._put(name.strip(), ([float(f) for f in freqs], [float(a) for a in amps]))
