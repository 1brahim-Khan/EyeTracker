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
    get_position = user32.GetCursorPos
    get_position.argtypes = [ctypes.POINTER(wintypes.POINT)]
    get_position.restype = wintypes.BOOL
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

    def move_to(point, response):
        position = wintypes.POINT()
        if not get_position(ctypes.byref(position)):
            return False
        target_x, target_y = point * (width - 1, height - 1)
        dx = target_x - position.x
        dy = target_y - position.y
        return bool(move(round(position.x + dx * response), round(position.y + dy * response)))

    return shortcuts, move_to
