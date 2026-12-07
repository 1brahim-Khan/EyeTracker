"""Windows input for the gaze tracker."""

import ctypes
from ctypes import wintypes


def desktop_controls():
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    get_key = user32.GetAsyncKeyState
    get_key.argtypes = [ctypes.c_int]
    get_key.restype = ctypes.c_short
    move = user32.SetCursorPos
    move.argtypes = [ctypes.c_int, ctypes.c_int]
    move.restype = wintypes.BOOL
    # Match physical display coordinates on Windows displays using scaling.
    user32.SetProcessDPIAware()
    width = user32.GetSystemMetrics(0)
    height = user32.GetSystemMetrics(1)
    down = set()

    def shortcuts():
        held = {key for key in (0x77, 0x78) if get_key(key) & 0x8000}
        pressed = held - down
        down.clear()
        down.update(held)
        return 0x77 in pressed, 0x78 in pressed

    def move_to(point):
        return bool(move(round(point[0] * (width - 1)), round(point[1] * (height - 1))))

    return shortcuts, move_to
