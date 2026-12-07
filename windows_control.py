"""Windows input for the gaze tracker."""

import ctypes
from ctypes import wintypes


def screen_fraction(gaze, low, high):
    # Preserve the center while giving the top and bottom different reach.
    span = 0.5 - low if gaze < 0.5 else high - 0.5
    offset = max(-1.0, min(1.0, (gaze - 0.5) / span))
    # Gentle response near the center, with full travel near the edges.
    return 0.5 + 0.5 * (0.45 * offset + 0.55 * offset ** 3)


def cursor_axis(position, fraction, extent, response):
    expanded = max(0.0, min(1.0, fraction))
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
    precision_origin = None

    def shortcuts():
        held = {key for key in (0x77, 0x78, 0x76) if get_key(key) & 0x8000}
        pressed = held - down
        down.clear()
        down.update(held)
        return 0x77 in pressed, 0x78 in pressed, 0x76 in pressed

    def reset_precision():
        nonlocal precision_origin
        precision_origin = None

    def move_to(point, response, precision=False):
        nonlocal precision_origin
        position = wintypes.POINT()
        if not get_position(ctypes.byref(position)):
            return False
        if precision:
            if precision_origin is None:
                precision_origin = (point.copy(), position.x, position.y)
            gaze, start_x, start_y = precision_origin
            fx = start_x / max(1, width - 1) + (point[0] - gaze[0]) * 0.28
            fy = start_y / max(1, height - 1) + (point[1] - gaze[1]) * 0.28
        else:
            fx = screen_fraction(point[0], 0.25, 0.75)
            fy = screen_fraction(point[1], 0.26, 0.84)
        x = cursor_axis(position.x, fx, width, response)
        y = cursor_axis(position.y, fy, height, response)
        return bool(move(x, y))

    return shortcuts, move_to, reset_precision
