"""Operator keys for a focused Windows terminal or a hidden OpenPI session."""

import ctypes
from ctypes import wintypes
import sys
import threading
import time

from inference_hotkeys import InferenceHotkeys


class _KeyEvent(ctypes.Structure):
    _fields_ = [("down", wintypes.BOOL), ("repeat", wintypes.WORD),
                ("virtual_key", wintypes.WORD), ("scan", wintypes.WORD),
                ("character", wintypes.WCHAR), ("modifiers", wintypes.DWORD)]


class _InputRecord(ctypes.Structure):
    _fields_ = [("kind", wintypes.WORD), ("key", _KeyEvent)]


class TerminalInferenceKeys:
    """Use the existing inference callbacks without registering desktop shortcuts."""

    key_labels = ("B", "E")

    def __init__(self, on_begin, on_end):
        self._callbacks = {ord("B"): on_begin, ord("E"): on_end}
        self._closing = threading.Event()
        self._thread = None
        self._error = None
        self._pressed = set()
        self._last_down = {}

    def start(self):
        if self._thread is not None:
            self.raise_if_failed()
            return
        if sys.platform != "win32" or not sys.stdin.isatty():
            raise RuntimeError("B/E requires the interactive VS Code terminal.")
        self._console = ctypes.WinDLL("kernel32", use_last_error=True)
        self._console.GetStdHandle.argtypes = [wintypes.DWORD]
        self._console.GetStdHandle.restype = wintypes.HANDLE
        self._console.GetConsoleMode.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        self._console.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        self._console.WaitForSingleObject.restype = wintypes.DWORD
        self._console.ReadConsoleInputW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_InputRecord),
                                                    wintypes.DWORD, ctypes.POINTER(wintypes.DWORD)]
        self._handle = self._console.GetStdHandle(-10)
        if not self._console.GetConsoleMode(self._handle, ctypes.byref(wintypes.DWORD())):
            raise ctypes.WinError(ctypes.get_last_error())
        self._thread = threading.Thread(target=self._read, name="openpi-terminal-keys", daemon=True)
        self._thread.start()

    def _read(self):
        records = (_InputRecord * 64)()
        count = wintypes.DWORD()
        try:
            while not self._closing.is_set():
                wait = self._console.WaitForSingleObject(self._handle, 50)
                if wait == 0x102:  # WAIT_TIMEOUT
                    continue
                if wait != 0 or not self._console.ReadConsoleInputW(self._handle, records, len(records),
                                                                   ctypes.byref(count)):
                    raise ctypes.WinError(ctypes.get_last_error())
                keys = [record.key for record in records[:count.value] if record.kind == 1]
                # A terminal paste or key chord can enqueue multiple keydowns together.
                single_press = sum(bool(key.down) for key in keys) == 1
                for key in keys:
                    self._receive(key, single_press=single_press)
        except Exception as error:
            self._error = error

    def _receive(self, key, *, single_press):
        code = key.virtual_key
        if code not in self._callbacks:
            return
        if not key.down:
            self._pressed.discard(code)
            return
        now = time.monotonic()
        recent_down = now - self._last_down.get(code, -float("inf")) < 0.8
        self._last_down[code] = now
        already_pressed = code in self._pressed
        self._pressed.add(code)
        if (not self._closing.is_set() and single_press and key.repeat == 1 and not already_pressed
                and not recent_down and not key.modifiers & 0x1F and key.character.lower() == chr(code).lower()):
            self._callbacks[code]()

    def raise_if_failed(self):
        if self._error is not None:
            raise RuntimeError(f"B/E terminal input failed: {self._error}") from self._error

    def close(self, timeout=2.0):
        self._closing.set()
        if self._thread is not None:
            self._thread.join(timeout)
            if self._thread.is_alive():
                raise TimeoutError("The B/E terminal listener did not stop.")


class GlobalInferenceKeys(InferenceHotkeys):
    """Register only Ctrl+B and Ctrl+E while the hidden session owns the operator keys."""

    control_keys = (ord("B"), ord("E"))
    key_labels = ("Ctrl+B", "Ctrl+E")
