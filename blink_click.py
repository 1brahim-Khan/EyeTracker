"""Detect deliberate bilateral blinks and click without moving the pointer."""

import ctypes
import sys
from ctypes import wintypes


class BlinkDetector:
    def __init__(self, baseline):
        self.baseline = tuple(baseline)
        self.last_frame = None
        self.closed_at = None
        self.ready = False
        self.next_click = 0.0

    def update(self, apertures, now):
        if self.last_frame is None or now - self.last_frame > 0.18:
            self.closed_at = None
            self.ready = False
        self.last_frame = now
        if apertures is None:
            self.closed_at = None
            self.ready = False
            return False

        ratios = [value / reference for value, reference in zip(apertures, self.baseline)]
        if min(ratios) >= 0.75:
            started = self.closed_at
            self.closed_at = None
            self.ready = True
            if started is not None and 0.25 <= now - started <= 0.85 and now >= self.next_click:
                self.next_click = now + 0.75
                return True
        elif self.ready and max(ratios) <= 0.55 and now >= self.next_click:
            self.closed_at = now
            self.ready = False
        elif max(ratios) >= 0.75 and min(ratios) <= 0.55:
            self.closed_at = None
            self.ready = False
        return False


def make_left_click():
    if sys.platform != "win32":
        raise OSError("Blink click is available on Windows.")

    class MouseInput(ctypes.Structure):
        _fields_ = [
            ("dx", wintypes.LONG), ("dy", wintypes.LONG),
            ("mouseData", wintypes.DWORD), ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t),
        ]

    class Input(ctypes.Structure):
        # MOUSEINPUT is the largest member of the native INPUT union.
        _fields_ = [("type", wintypes.DWORD), ("mouse", MouseInput)]

    send_input = ctypes.WinDLL("user32", use_last_error=True).SendInput
    send_input.argtypes = [wintypes.UINT, ctypes.POINTER(Input), ctypes.c_int]
    send_input.restype = wintypes.UINT
    events = (Input * 2)(
        Input(0, MouseInput(dwFlags=0x0002)),  # Left down
        Input(0, MouseInput(dwFlags=0x0004)),  # Left up
    )

    def left_click():
        sent = send_input(2, events, ctypes.sizeof(Input))
        if sent == 1:
            release = events[1]
            send_input(1, ctypes.byref(release), ctypes.sizeof(Input))
        if sent != 2:
            raise OSError("Windows could not send the click.")

    return left_click
