"""GUI-thread MIDI input polling, independent of note playback and MIDI Learn."""

from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes
from queue import Empty, SimpleQueue

from PySide6.QtCore import QElapsedTimer, QObject, QTimer, Signal

_MIDI_ERRORS = (OSError, RuntimeError, ImportError, ValueError)


class _MidiInCaps(ctypes.Structure):
    _fields_ = [
        ("wMid", wintypes.WORD), ("wPid", wintypes.WORD),
        ("vDriverVersion", wintypes.UINT), ("szPname", wintypes.WCHAR * 32),
        ("dwSupport", wintypes.DWORD),
    ]


_MidiCallback = getattr(ctypes, "WINFUNCTYPE", ctypes.CFUNCTYPE)(
    None, wintypes.HANDLE, wintypes.UINT,
    ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
)
_MIM_DATA = 0x3C3
_MIM_ERROR = 0x3C5
_MIM_CLOSE = 0x3C2
# A failed native close may leave the driver calling back. Retain the callback
# and port until a successful close, rather than freeing an executable pointer.
_LIVE_NATIVE_PORTS = {}


def _native_error(action, result):
    return OSError(f"WinMM {action} failed (error {result})")


class _WinMMBackend:
    """Minimal native Windows input backend; no RtMidi binary is required."""

    def __init__(self, driver=None):
        if driver is None:
            driver = ctypes.WinDLL("winmm")
            signatures = {
                "midiInGetNumDevs": [],
                "midiInGetDevCapsW": [
                    ctypes.c_size_t, ctypes.POINTER(_MidiInCaps), wintypes.UINT],
                "midiInOpen": [
                    ctypes.POINTER(wintypes.HANDLE), wintypes.UINT,
                    ctypes.c_size_t, ctypes.c_size_t, wintypes.DWORD],
                "midiInStart": [wintypes.HANDLE],
                "midiInStop": [wintypes.HANDLE],
                "midiInReset": [wintypes.HANDLE],
                "midiInClose": [wintypes.HANDLE],
            }
            for name, args in signatures.items():
                function = getattr(driver, name)
                function.argtypes = args
                function.restype = wintypes.UINT
        self._driver = driver

    def _devices(self):
        names = []
        for index in range(self._driver.midiInGetNumDevs()):
            caps = _MidiInCaps()
            result = self._driver.midiInGetDevCapsW(
                index, ctypes.byref(caps), ctypes.sizeof(caps))
            if result:
                raise _native_error("midiInGetDevCapsW", result)
            names.append(caps.szPname)
        return [
            (index, name if names.count(name) == 1 else f"{name} [{index + 1}]")
            for index, name in enumerate(names)
        ]

    def get_input_names(self):
        return [name for _, name in self._devices()]

    def open_input(self, name):
        for index, device_name in self._devices():
            if device_name == name:
                return _WinMMPort(self._driver, index)
        raise OSError(f"MIDI input '{name}' disappeared before it could be opened")


class _WinMMPort:
    def __init__(self, driver, device_id):
        self._driver = driver
        self._queue = SimpleQueue()
        self._handle = wintypes.HANDLE()
        self.closed = True
        self._native_closed = True
        self._callback = _MidiCallback(self._receive)
        result = driver.midiInOpen(
            ctypes.byref(self._handle), device_id,
            ctypes.cast(self._callback, ctypes.c_void_p).value, 0, 0x30000)
        if result:
            raise _native_error("midiInOpen", result)
        self._native_closed = False
        self.closed = False
        _LIVE_NATIVE_PORTS[self._handle.value] = self
        result = driver.midiInStart(self._handle)
        if result:
            error = _native_error("midiInStart", result)
            try:
                self.close()
            except OSError as cleanup_error:
                raise OSError(f"{error}; cleanup: {cleanup_error}") from error
            raise error

    def _receive(self, handle, event, instance, packed, timestamp):
        # This driver thread only queues values; parsing and Qt signals stay
        # on the GUI thread, including malformed-input error reporting.
        if self.closed:
            return
        if event == _MIM_DATA:
            if packed & 0xF0 in (0x80, 0x90, 0xB0):
                self._queue.put(packed)
        elif event == _MIM_ERROR:
            self._queue.put(OSError(f"WinMM received invalid MIDI data: 0x{packed:X}"))
        elif event == _MIM_CLOSE:
            self._queue.put(OSError("WinMM driver unexpectedly closed the input"))

    def iter_pending(self):
        import mido

        while not self.closed:
            try:
                packed = self._queue.get_nowait()
            except Empty:
                return
            if isinstance(packed, OSError):
                raise packed
            yield mido.Message.from_bytes([
                packed & 0xFF, (packed >> 8) & 0xFF, (packed >> 16) & 0xFF])

    def close(self):
        if self._native_closed:
            return
        self.closed = True
        errors = []
        for action in ("midiInStop", "midiInReset", "midiInClose"):
            result = getattr(self._driver, action)(self._handle)
            if result:
                errors.append(str(_native_error(action, result)))
            elif action == "midiInClose":
                self._native_closed = True
                _LIVE_NATIVE_PORTS.pop(self._handle.value, None)
        if errors:
            raise OSError("; ".join(errors))


class MidiInput(QObject):
    """Create and use on the Qt GUI thread; channels retain MIDI's 0-15 numbering.

    ``backend`` may be a mido-compatible backend for hardware-free testing.
    ``close()`` is idempotent and releases the port; the adapter can be reused.
    Windows uses native WinMM; other platforms use mido's RtMidi backend.
    Messages drain every 10ms; device disappearance is checked once per second.
    ``watch_inputs()`` also lists inputs every second while none is connected;
    ``inputsAppeared`` reports the initial inputs and any names absent from the
    previous successful scan. ``close()`` stops watching.
    """

    noteOn = Signal(int, int, int)
    noteOff = Signal(int, int)
    controlChange = Signal(int, int, int)
    failed = Signal(str)
    disconnected = Signal()
    connectedChanged = Signal(str)
    inputsAppeared = Signal(list)

    def __init__(self, parent=None, backend=None):
        super().__init__(parent)
        self._backend = backend
        self._port = None
        self._port_name = ""
        self._watched_inputs: set[str] = set()
        self._watch_timer = QTimer(self)
        self._watch_timer.setInterval(1000)
        self._watch_timer.timeout.connect(self._watch)
        self._timer = QTimer(self)
        self._timer.setInterval(10)
        self._timer.timeout.connect(self._poll)
        self._device_check = QElapsedTimer()
        self._device_check.start()

    @property
    def port_name(self) -> str:
        return self._port_name

    def _input_names(self):
        if self._backend is None:
            if sys.platform == "win32":
                self._backend = _WinMMBackend()
            else:
                import mido

                self._backend = mido.Backend("mido.backends.rtmidi")
        return list(self._backend.get_input_names())

    def ports(self) -> list[str]:
        """List inputs, reporting discovery failures and releasing lost devices."""
        return self._discover_ports() or []

    def _discover_ports(self) -> list[str] | None:
        try:
            names = self._input_names()
        except _MIDI_ERRORS as exc:
            self.disconnect_port()
            guidance = (
                "Check the Windows MIDI device driver and reconnect your device."
                if sys.platform == "win32" else
                "Check that mido and python-rtmidi are installed and "
                "reconnect your MIDI device."
            )
            self.failed.emit(
                f"Cannot list MIDI inputs: {exc}. {guidance}"
            )
            return None
        if self._port is not None and self._port_name not in names:
            name = self._port_name
            self.disconnect_port()
            self.failed.emit(
                f"MIDI input '{name}' disappeared. Reconnect the device "
                "and select its input again."
            )
        return names

    def connect_port(self, name: str) -> bool:
        """Select an exact input name, closing the previous input when switching."""
        if name == self._port_name and self._port is not None:
            self._check_devices()
            self._poll()
            return self._port is not None
        self.disconnect_port()
        names = self.ports()
        if name not in names or not name:
            self.failed.emit(
                f"MIDI input '{name}' is unavailable. Refresh the input list "
                "and select a connected device."
            )
            return False
        try:
            port = self._backend.open_input(name)
        except _MIDI_ERRORS as exc:
            self.failed.emit(
                f"Cannot open MIDI input '{name}': {exc}. Close other apps "
                "using this input, reconnect the device, and try again."
            )
            return False
        self._port = port
        self._port_name = name
        self._device_check.restart()
        self._timer.start()
        self.connectedChanged.emit(name)
        return True

    def disconnect_port(self):
        """Stop polling and release the active port, even if its driver fails."""
        self._timer.stop()
        port, name = self._port, self._port_name
        self._port = None
        self._port_name = ""
        if port is None:
            return
        try:
            port.close()
        except _MIDI_ERRORS as exc:
            self.failed.emit(
                f"Cannot close MIDI input '{name}': {exc}. Reconnect the "
                "device or restart the app before selecting it again."
            )
        finally:
            self.connectedChanged.emit("")
            self.disconnected.emit()

    def close(self):
        self._watch_timer.stop()
        self.disconnect_port()

    def watch_inputs(self):
        """Watch for both existing and newly added MIDI inputs."""
        self._watch_timer.start()

    def _watch(self):
        # While connected, _poll's device check lists the inputs instead.
        if self._port is not None:
            return
        try:
            names = self._input_names()
        except _MIDI_ERRORS:
            # Unrequested polling stays quiet; Refresh and Connect report failures.
            return
        self._announce(names)

    def _announce(self, names):
        if not self._watch_timer.isActive():
            return
        added = [name for name in names if name and name not in self._watched_inputs]
        self._watched_inputs = set(names)
        if added:
            self.inputsAppeared.emit(added)

    def _check_devices(self):
        self._device_check.restart()
        names = self._discover_ports()
        if names is not None:
            self._announce(names)

    def _poll(self):
        if self._port is not None and self._device_check.hasExpired(1000):
            self._check_devices()
        port = self._port
        if port is None:
            return
        try:
            if port.closed:
                raise OSError("the input port was closed by its driver")
            for message in port.iter_pending():
                if message.type == "note_on" and message.velocity:
                    self.noteOn.emit(message.channel, message.note, message.velocity)
                elif message.type == "note_off" or (
                    message.type == "note_on" and message.velocity == 0
                ):
                    self.noteOff.emit(message.channel, message.note)
                elif message.type == "control_change":
                    self.controlChange.emit(
                        message.channel, message.control, message.value
                    )
                # A signal handler may disconnect or switch the selected input.
                if self._port is not port:
                    break
        except _MIDI_ERRORS as exc:
            name = self._port_name
            self.disconnect_port()
            self.failed.emit(
                f"Cannot read MIDI input '{name}': {exc}. Reconnect the "
                "device and select its input again."
            )
