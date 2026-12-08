"""Desktop gaze preview and optional blink-to-click control."""

import argparse
import math
from pathlib import Path
import sys
import time
from threading import Event, Thread

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision
import numpy as np
import pygame
import torch

from blink_click import BlinkDetector, make_left_click
from dashboard import Dashboard
from fixation import FixationFilter
from gaze_range import RangeCalibration, fit_range, load_range, save_range
from gaze_features import extract_features, eye_apertures
from windows_control import desktop_controls
from live_test import load_model

ROOT = Path(__file__).resolve().parent


class WebcamFrames:
    def __init__(self, capture):
        self.capture = capture
        self.latest = (0, False, None)
        self.stop = Event()
        self.thread = Thread(target=self.read_frames, daemon=True)
        self.thread.start()

    def read_frames(self):
        sequence = 0
        try:
            while not self.stop.is_set():
                ok, frame = self.capture.read()
                sequence += 1
                self.latest = (sequence, ok, frame)
                if not ok:
                    self.stop.wait(.05)
        finally:
            self.capture.release()

    def close(self):
        self.stop.set()
        self.thread.join(timeout=.3)


def open_display(fullscreen):
    if fullscreen:
        return pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
    desktop_width, desktop_height = pygame.display.get_desktop_sizes()[0]
    return pygame.display.set_mode((round(desktop_width * .85), round(desktop_height * .85)),
                                   pygame.RESIZABLE)


def run(camera, windowed=False):
    model, mean, scale = load_model()
    torch.set_num_threads(1)
    options = vision.FaceLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=str(ROOT / "face_landmarker.task")),
        output_facial_transformation_matrixes=True,
        num_faces=1,
    )
    click = make_left_click() if sys.platform == "win32" else None
    shortcuts, move_to, reset_precision = desktop_controls() if click else (lambda: (False, False, False), None, lambda: None)
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(camera, backend)
    if not cap.isOpened() and backend != cv2.CAP_ANY:
        cap.release()
        cap = cv2.VideoCapture(camera)
    frames = None
    try:
        if not cap.isOpened():
            raise RuntimeError("Webcam unavailable. Close other camera apps or try --camera 1.")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        pygame.init()
        pygame.display.set_caption("EyeTracker")
        fullscreen = not windowed
        try:
            screen = open_display(fullscreen)
        except pygame.error:
            if not fullscreen:
                raise
            fullscreen = False
            screen = open_display(False)
        dashboard = Dashboard(screen)
        dashboard.draw(False, None, None, None, False, ("Starting the camera...",),
                       0, click is not None, None, False, "Starting camera", .35)
        frames = WebcamFrames(cap)
        clock = pygame.time.Clock()
        with vision.FaceLandmarker.create_from_options(options) as detector:
            track(frames, detector, model, mean, scale, click, dashboard, clock,
                  shortcuts, move_to, reset_precision, camera, fullscreen)
    finally:
        if frames is None:
            cap.release()
        else:
            frames.close()
        pygame.quit()


def track(frames, detector, model, mean, scale, click, dashboard, clock, shortcuts,
          move_to, reset_precision, camera, fullscreen):
    last_sequence = 0
    last_frame_at = time.monotonic()
    baseline = blink = calibration = smooth = last_open = None
    samples = []
    click_count = 0
    cursor_enabled = False
    precision = False
    fixation = FixationFilter()
    bounds = load_range(camera)
    range_setup = None
    range_message = "F6  Calibrate screen"
    freeze_until = 0
    speed = 0.35
    dragging_speed = False
    last_motion = None
    minimized = False
    first_sample = None
    message = ("Calibrate once to set your", "open-eye baseline.") if click else ("Blink click requires Windows.",)

    while True:
        toggle_cursor, toggle_blink, toggle_precision = shortcuts()
        for event in pygame.event.get():
            key = event.key if event.type == pygame.KEYDOWN else None
            if event.type == pygame.QUIT:
                return
            if range_setup is not None:
                if key == pygame.K_ESCAPE:
                    range_setup = None
                    range_message = "Screen setup canceled"
                continue
            if key == pygame.K_ESCAPE:
                return
            if key == pygame.K_F6 or (
                blink is None and event.type == pygame.MOUSEBUTTONDOWN
                and event.button == 1 and dashboard.range_button.collidepoint(dashboard.pointer(event.pos))
            ):
                range_setup = RangeCalibration(time.monotonic())
                cursor_enabled = precision = False
                blink = calibration = None
                toggle_cursor = toggle_blink = False
                fixation.reset()
                reset_precision()
                continue
            if key == pygame.K_F11:
                fullscreen = not fullscreen
                try:
                    dashboard.window = open_display(fullscreen)
                except pygame.error:
                    fullscreen = False
                    dashboard.window = open_display(False)
            if key == pygame.K_TAB:
                if fullscreen:
                    dashboard.window = open_display(False)
                    fullscreen = False
                minimized = pygame.display.iconify()
            button = dashboard.pointer(event.pos) if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 else None
            # A click emitted by this app must not activate its own controls.
            if blink is not None:
                button = None
            if button is not None and dashboard.takeover.collidepoint(button):
                toggle_cursor = True
            if button is not None and dashboard.speed_slider.inflate(12, 0).collidepoint(button):
                dragging_speed = True
            if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                dragging_speed = False
            if dragging_speed and event.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEMOTION):
                slider = dashboard.speed_slider
                speed = min(1.0, max(0.0, (dashboard.pointer(event.pos)[0] - slider.left) / slider.width))
            if key in (pygame.K_MINUS, pygame.K_EQUALS):
                speed = min(1.0, max(0.0, speed + (0.05 if key == pygame.K_EQUALS else -0.05)))
            if click and calibration is None and (key == pygame.K_c or (
                button is not None and dashboard.calibrate.collidepoint(button)
            )):
                blink = None
                first_sample = None
                calibration = time.monotonic()
                samples.clear()
                message = ("Look straight ahead naturally", "and keep your eyes open.")
            if baseline is not None and calibration is None and (key == pygame.K_b or (
                button is not None and dashboard.toggle.collidepoint(button)
            )):
                toggle_blink = True

        if range_setup is None and toggle_cursor and move_to is not None:
            cursor_enabled = not cursor_enabled
            last_motion = None
            precision = False
            reset_precision()
            fixation.reset()
        if toggle_precision and cursor_enabled:
            precision = not precision
            reset_precision()
            last_motion = None
        if range_setup is None and calibration is None and toggle_blink and baseline is not None:
            blink = BlinkDetector(baseline) if blink is None else None
            message = ("Hold both eyes closed briefly,", "then reopen to click.") if blink else ("Blink clicking is off.",)

        sequence, ok, frame = frames.latest
        now = time.monotonic()
        if sequence != last_sequence:
            last_sequence = sequence
            last_frame_at = now
        elif now - last_frame_at < .25:
            clock.tick(30)
            continue
        else:
            ok = False
        features = apertures = rgb = None
        face = False
        if ok:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = detector.detect(image)
            face = bool(result.face_landmarks)
            features = extract_features(result, rgb.shape[1], rgb.shape[0])
            apertures = features[[2, 7]] if features is not None else eye_apertures(
                result.face_landmarks, rgb.shape[1], rgb.shape[0]
            )
        now = time.monotonic()
        progress = None
        if calibration is not None:
            if apertures is not None and min(apertures) > 0:
                if first_sample is None:
                    first_sample = now
                samples.append(apertures)
            elapsed = now - first_sample if first_sample is not None else 0
            progress = min(elapsed / 2, len(samples) / 12, 1)
            if progress >= 1:
                baseline = np.quantile(samples, 0.65, axis=0)
                message = ("Ready. Enable clicking below.",)
                calibration = progress = None
            elif now - calibration >= 15:
                message = ("Too few usable eye samples.", "Check the camera and retry.")
                calibration = progress = None

        clicked = blink is not None and blink.update(apertures, now)
        if clicked:
            try:
                click()
            except OSError:
                blink = None
                message = ("Windows blocked the click.", "Blink clicking is off.")
            else:
                click_count += 1
                freeze_until = now + .25

        eyes_open = apertures is not None and (
            baseline is None or bool(np.all(apertures > baseline * 0.65))
        )
        valid_point = None
        if features is not None and eyes_open:
            with torch.inference_mode():
                inputs = torch.from_numpy(((features - mean) / scale).astype(np.float32))[None]
                point = model(inputs).numpy()[0]
            if np.isfinite(point).all():
                valid_point = point.copy()
                if smooth is None or now - last_open > 0.3:
                    smooth = point
                else:
                    tau = 0.14 if np.linalg.norm(point - smooth) < 0.12 else 0.07
                    smooth += (1 - math.exp(-(now - last_open) / tau)) * (point - smooth)
                last_open = now
                # Keep the pointer still while blinking, including the click frame.
                target = fixation.update(point, now, precision) if cursor_enabled and calibration is None and now >= freeze_until else None
                if target is not None and not clicked and not dragging_speed:
                    dt = 1 / 30 if last_motion is None else min(now - last_motion, 0.07)
                    last_motion = now
                    response = 1 - math.exp(-dt / (0.50 * (0.12 / 0.50) ** speed))
                    if not move_to(target, response, precision, bounds, dt, speed):
                        cursor_enabled = False
                        message = ("Windows blocked pointer movement.", "Press F8 to retry.")
        elif last_open is not None and now - last_open > 0.3:
            smooth = None

        if range_setup is not None:
            setup = range_setup.observe(valid_point, now)
            if setup == "running":
                if not minimized:
                    dashboard.draw_range(len(range_setup.points), now - range_setup.started, valid_point is not None)
                clock.tick(30)
                continue
            replacement = fit_range(range_setup.points) if setup == "done" else None
            if replacement is not None:
                bounds = replacement
                try:
                    save_range(camera, bounds)
                    range_message = "Screen calibrated  [F6]"
                except OSError:
                    range_message = "Calibrated for this session"
            else:
                range_message = "Setup incomplete  [F6 to retry]"
            range_setup = None

        face_status = "Eyes detected" if apertures is not None else "Looking for eyes" if face else "No face detected" if ok else "No camera frame"
        preview = rgb if calibration is not None or apertures is None else None
        if not minimized:
            dashboard.draw(apertures is not None, smooth, baseline, progress, blink is not None,
                           message, click_count, click is not None, preview, cursor_enabled, face_status, speed, precision, range_message)
        clock.tick(30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--windowed", action="store_true", help="Start in a regular Windows window")
    args = parser.parse_args()
    try:
        run(args.camera, args.windowed)
    except (OSError, RuntimeError) as error:
        parser.exit(1, f"EyeTracker: {error}\n")
