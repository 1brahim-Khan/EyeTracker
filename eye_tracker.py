"""Desktop gaze preview and optional blink-to-click control."""

import argparse
import math
from pathlib import Path
import sys
import time

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision
import numpy as np
import pygame
import torch

from blink_click import BlinkDetector, make_left_click
from fixation import FixationFilter
from gaze_features import extract_features, eye_apertures
from windows_control import desktop_controls
from live_test import load_model

ROOT = Path(__file__).resolve().parent
SIZE = (920, 560)
INK = "#F2F6FF"
MUTED = "#A2ACC2"
MINT = "#79F2CC"
PANEL = "#141C2E"
BORDER = "#2A3750"


class Dashboard:
    def __init__(self, screen):
        self.screen = screen
        self.fonts = {
            "title": pygame.font.SysFont("segoeui", 37, bold=True),
            "heading": pygame.font.SysFont("segoeui", 23, bold=True),
            "body": pygame.font.SysFont("segoeui", 17),
            "small": pygame.font.SysFont("segoeui", 14, bold=True),
        }
        self.calibrate = pygame.Rect(625, 368, 239, 42)
        self.takeover = pygame.Rect(58, 435, 180, 38)
        self.speed_slider = pygame.Rect(262, 446, 294, 28)
        self.toggle = pygame.Rect(625, 420, 239, 42)

    def text(self, content, position, style="body", color=INK):
        self.screen.blit(self.fonts[style].render(content, True, color), position)

    def panel(self, rect, color=PANEL, border=BORDER, radius=16):
        pygame.draw.rect(self.screen, color, rect, border_radius=radius)
        pygame.draw.rect(self.screen, border, rect, width=1, border_radius=radius)

    def draw(self, tracked, point, baseline, progress, armed, message, click_count, supported, camera_preview, cursor_enabled, face_status, speed):
        self.screen.fill("#0B1120")
        pygame.draw.circle(self.screen, MINT, (50, 61), 13, 2)
        pygame.draw.circle(self.screen, MINT, (50, 61), 4)
        self.text("EyeTracker", (76, 33), "title")
        self.text("Live gaze preview and blink controls", (77, 82), color=MUTED)

        self.panel((708, 48, 172, 32), radius=16)
        status_color = MINT if tracked else "#FFC58A"
        pygame.draw.circle(self.screen, status_color, (724, 64), 4)
        self.text(face_status, (737, 54), "small", status_color)

        self.panel((36, 126, 554, 372))
        self.text("Camera preview" if camera_preview is not None else "Gaze preview", (58, 145), "heading")
        description = "Center your face and keep both eyes visible" if camera_preview is not None else "Smoothed estimate across the primary screen"
        self.text(description, (58, 177), color=MUTED)
        plane = pygame.Rect(58, 214, 510, 201)
        self.panel(plane, color="#0D1424", radius=9)
        for fraction in (.25, .5, .75):
            x = plane.left + round(plane.width * fraction)
            y = plane.top + round(plane.height * fraction)
            pygame.draw.line(self.screen, BORDER, (x, plane.top + 7), (x, plane.bottom - 8))
            pygame.draw.line(self.screen, BORDER, (plane.left + 7, y), (plane.right - 8, y))
        if camera_preview is not None:
            height, width = camera_preview.shape[:2]
            scale = min((plane.width - 10) / width, (plane.height - 10) / height)
            preview = cv2.resize(camera_preview, (round(width * scale), round(height * scale)))
            surface = pygame.surfarray.make_surface(preview[:, ::-1].swapaxes(0, 1))
            self.screen.blit(surface, surface.get_rect(center=plane.center))
        if point is not None and camera_preview is None:
            area = plane.inflate(-24, -24)
            xy = (area.x + round(point[0] * area.width), area.y + round(point[1] * area.height))
            pygame.draw.circle(self.screen, "#244B50", xy, 16)
            pygame.draw.circle(self.screen, MINT, xy, 11, 2)
            pygame.draw.circle(self.screen, MINT, xy, 4)

        cursor_label = "Release cursor  [F8]" if cursor_enabled else "Take over cursor  [F8]"
        self.button(self.takeover, cursor_label, supported, cursor_enabled)
        self.text(f"Cursor speed   {round(100 * speed)}%", (262, 425), "small", MUTED)
        slider = self.speed_slider
        mid = slider.centery
        knob = slider.left + round(slider.width * speed)
        pygame.draw.line(self.screen, BORDER, (slider.left, mid), (slider.right, mid), 5)
        pygame.draw.line(self.screen, MINT, (slider.left, mid), (knob, mid), 5)
        pygame.draw.circle(self.screen, MINT, (knob, mid), 7)

        self.panel((608, 126, 272, 372))
        self.text("Blink click", (625, 145), "heading")
        status = "Enabled" if armed else "Off"
        self.text(f"{status}  /  {click_count} clicks", (625, 178), "small", MINT if armed else MUTED)
        self.text("A deliberate blink left-clicks at", (625, 218), color=MUTED)
        self.text("the current mouse position.", (625, 241), color=MUTED)
        for i, line in enumerate(message):
            self.text(line, (625, 284 + i * 22))
        if progress is not None:
            pygame.draw.rect(self.screen, BORDER, (625, 342, 239, 5), border_radius=3)
            pygame.draw.rect(self.screen, MINT, (625, 342, round(239 * progress), 5), border_radius=3)
        label = "Recalibrate  [C]" if baseline is not None else "Calibrate eyes  [C]"
        self.button(self.calibrate, label, supported and progress is None and not armed)
        label = "Press B to disable" if armed else "Enable clicking  [B]"
        self.button(self.toggle, label, supported and baseline is not None and progress is None, armed)
        cursor = "on" if cursor_enabled else "off"
        self.text(f"F8  Cursor {cursor}     F9  Blink click     F11  Full screen     Tab  Minimize     Esc  Quit",
                  (37, 518), "small", MUTED)
        pygame.display.flip()

    def button(self, rect, label, enabled, active=False):
        hovered = enabled and not active and rect.collidepoint(pygame.mouse.get_pos())
        color = "#A5F9DF" if hovered and not active else MINT
        if not enabled or active:
            color = "#24334B" if hovered else "#1D293F"
        self.panel(rect, color=color, border=color, radius=8)
        ink = "#0B2025" if enabled and not active else INK if enabled else MUTED
        surface = self.fonts["small"].render(label, True, ink)
        self.screen.blit(surface, surface.get_rect(center=rect.center))


def run(camera):
    model, mean, scale = load_model()
    torch.set_num_threads(1)
    options = vision.FaceLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=str(ROOT / "face_landmarker.task")),
        output_facial_transformation_matrixes=True,
        num_faces=1,
    )
    click = make_left_click() if sys.platform == "win32" else None
    shortcuts, move_to = desktop_controls() if click else (lambda: (False, False), None)
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(camera, backend)
    if not cap.isOpened() and backend != cv2.CAP_ANY:
        cap.release()
        cap = cv2.VideoCapture(camera)
    try:
        if not cap.isOpened():
            raise RuntimeError("Webcam unavailable. Close other camera apps or try --camera 1.")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        pygame.init()
        pygame.display.set_caption("EyeTracker")
        dashboard = Dashboard(pygame.display.set_mode(SIZE, pygame.SCALED | pygame.FULLSCREEN))
        clock = pygame.time.Clock()
        with vision.FaceLandmarker.create_from_options(options) as detector:
            track(cap, detector, model, mean, scale, click, dashboard, clock, shortcuts, move_to)
    finally:
        cap.release()
        pygame.quit()


def track(cap, detector, model, mean, scale, click, dashboard, clock, shortcuts, move_to):
    baseline = blink = calibration = smooth = last_open = None
    samples = []
    click_count = 0
    cursor_enabled = False
    fixation = FixationFilter()
    speed = 0.5
    dragging_speed = False
    last_motion = None
    fullscreen = True
    minimized = False
    first_sample = None
    message = ("Calibrate once to set your", "open-eye baseline.") if click else ("Blink click requires Windows.",)

    while True:
        toggle_cursor, toggle_blink = shortcuts()
        for event in pygame.event.get():
            key = event.key if event.type == pygame.KEYDOWN else None
            if event.type == pygame.QUIT or key == pygame.K_ESCAPE:
                return
            if event.type == pygame.WINDOWMINIMIZED:
                minimized = True
                dragging_speed = False
            elif event.type == pygame.WINDOWRESTORED:
                minimized = False
            if key == pygame.K_F11:
                fullscreen = not fullscreen
                flags = pygame.SCALED | (pygame.FULLSCREEN if fullscreen else 0)
                dashboard.screen = pygame.display.set_mode(SIZE, flags)
            if key == pygame.K_TAB:
                if fullscreen:
                    dashboard.screen = pygame.display.set_mode(SIZE, pygame.SCALED)
                    fullscreen = False
                minimized = pygame.display.iconify()
            button = event.pos if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 else None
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
                speed = min(1.0, max(0.0, (event.pos[0] - slider.left) / slider.width))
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

        if toggle_cursor and move_to is not None:
            cursor_enabled = not cursor_enabled
            last_motion = None
            fixation.reset()
        if calibration is None and toggle_blink and baseline is not None:
            blink = BlinkDetector(baseline) if blink is None else None
            message = ("Hold both eyes closed briefly,", "then reopen to click.") if blink else ("Blink clicking is off.",)

        ok, frame = cap.read()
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

        eyes_open = apertures is not None and (
            baseline is None or bool(np.all(apertures > baseline * 0.65))
        )
        if features is not None and eyes_open:
            with torch.inference_mode():
                inputs = torch.from_numpy(((features - mean) / scale).astype(np.float32))[None]
                point = model(inputs).numpy()[0]
            if np.isfinite(point).all():
                if smooth is None or now - last_open > 0.3:
                    smooth = point
                else:
                    tau = 0.14 if np.linalg.norm(point - smooth) < 0.12 else 0.07
                    smooth += (1 - math.exp(-(now - last_open) / tau)) * (point - smooth)
                last_open = now
                # Keep the pointer still while blinking, including the click frame.
                target = fixation.update(point, now) if cursor_enabled and calibration is None else None
                if target is not None and not clicked and not dragging_speed:
                    dt = 1 / 30 if last_motion is None else min(now - last_motion, 0.07)
                    last_motion = now
                    response = 1 - math.exp(-dt / (0.38 * (0.07 / 0.38) ** speed))
                    if not move_to(target, response):
                        cursor_enabled = False
                        message = ("Windows blocked pointer movement.", "Press F8 to retry.")
        elif last_open is not None and now - last_open > 0.3:
            smooth = None

        face_status = "Eyes detected" if apertures is not None else "Looking for eyes" if face else "No face detected" if ok else "No camera frame"
        preview = rgb if calibration is not None or apertures is None else None
        if not minimized:
            dashboard.draw(apertures is not None, smooth, baseline, progress, blink is not None,
                           message, click_count, click is not None, preview, cursor_enabled, face_status, speed)
        clock.tick(30)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    args = parser.parse_args()
    try:
        run(args.camera)
    except (OSError, RuntimeError) as error:
        parser.exit(1, f"EyeTracker: {error}\n")
