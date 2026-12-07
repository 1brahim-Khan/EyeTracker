"""Windows input for the gaze tracker."""

import ctypes
from ctypes import wintypes


def cursor_axis(position, gaze, extent, margin, response):
    # The model's gaze estimates tend to compress near the screen edges.
    expanded = min(1.0, max(0.0, (gaze - margin) / (1 - 2 * margin)))
    target = round(expanded * (extent - 1))
    distance = target - position
    if distance == 0:
        return target
    # Integer pointer coordinates must keep advancing even at the slowest speed.
    step = max(1, round(abs(distance) * response))
    return position + step if distance > 0 else position - step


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
        x = cursor_axis(position.x, point[0], width, 0.15, response)
        y = cursor_axis(position.y, point[1], height, 0.10, response)
        return bool(move(x, y))

    return shortcuts, move_to
