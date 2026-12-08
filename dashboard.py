"""Native Pygame dashboard for EyeTracker."""

import cv2
import numpy as np
import pygame

from gaze_range import TARGETS

SIZE = (1000, 620)
INK = "#1B1930"
MUTED = "#625F75"
ACCENT = "#5838D1"
BORDER = "#E6E1EF"
WHITE = "#FFFFFF"


class Dashboard:
    def __init__(self, screen):
        self.window = screen
        self.screen = pygame.Surface(SIZE).convert(screen)
        self.fonts = {
            "title": pygame.font.SysFont("segoeui", 36, bold=True),
            "heading": pygame.font.SysFont("segoeui", 23, bold=True),
            "body": pygame.font.SysFont("segoeui", 16),
            "small": pygame.font.SysFont("segoeui", 14, bold=True),
            "code": pygame.font.SysFont("consolas", 14, bold=True),
        }
        self.plane = pygame.Rect(48, 201, 536, 322)
        self.range_button = pygame.Rect(342, 151, 241, 32)
        self.takeover = pygame.Rect(648, 235, 304, 44)
        self.speed_slider = pygame.Rect(656, 310, 288, 25)
        self.calibrate = pygame.Rect(648, 482, 148, 42)
        self.toggle = pygame.Rect(804, 482, 148, 42)
        self.preview_background = self.make_prism_background()
        self.gaze_background = self.preview_background.copy()
        for y in range(18, self.plane.height - 17, 17):
            for x in range(18, self.plane.width - 17, 17):
                pygame.draw.circle(self.gaze_background, "#77709B", (x, y), 1)

    def viewport(self):
        width, height = self.window.get_size()
        scale = min(width / SIZE[0], height / SIZE[1])
        view = pygame.Rect(0, 0, max(1, round(SIZE[0] * scale)), max(1, round(SIZE[1] * scale)))
        view.center = (width // 2, height // 2)
        return view

    def pointer(self, position):
        view = self.viewport()
        return ((position[0] - view.x) * SIZE[0] / view.width,
                (position[1] - view.y) * SIZE[1] / view.height)

    def present(self):
        view = self.viewport()
        self.window.fill("#171329")
        content = self.screen if view.size == SIZE else pygame.transform.smoothscale(self.screen, view.size)
        self.window.blit(content, view)
        pygame.display.flip()

    def make_prism_background(self):
        # Cache the grain and colored light field outside the tracking loop.
        y, x = np.mgrid[0:self.plane.height, 0:self.plane.width]
        u, v = x / self.plane.width, y / self.plane.height
        purple = np.exp(-((u - 0.83) ** 2 * 5 + (v - 0.29) ** 2 * 8))
        blue = np.exp(-((u - 0.2) ** 2 * 8 + (v - 0.88) ** 2 * 6))
        grain = np.random.default_rng(18).normal(0, 1.5, x.shape)
        rgb = np.array([16, 14, 33]) + purple[..., None] * [49, 12, 79]
        rgb += blue[..., None] * [1, 28, 66] + grain[..., None]
        field = pygame.surfarray.make_surface(np.uint8(np.clip(rgb, 0, 255)).swapaxes(0, 1))
        rounded = pygame.Surface(self.plane.size, pygame.SRCALPHA)
        pygame.draw.rect(rounded, (255, 255, 255), rounded.get_rect(), border_radius=15)
        rounded.blit(field, (0, 0), special_flags=pygame.BLEND_RGBA_MULT)
        return rounded

    def text(self, content, position, style="body", color=INK):
        self.screen.blit(self.fonts[style].render(content, True, color), position)

    def panel(self, rect, color=WHITE, border=BORDER, radius=16):
        pygame.draw.rect(self.screen, color, rect, border_radius=radius)
        pygame.draw.rect(self.screen, border, rect, width=1, border_radius=radius)

    def keycap(self, key, x, y):
        glyph = self.fonts["code"].render(key, True, MUTED)
        rect = pygame.Rect(x, y, glyph.get_width() + 16, 24)
        self.panel(rect, color="#FAF9FE", radius=6)
        self.screen.blit(glyph, glyph.get_rect(center=rect.center))
        return rect.right

    def button(self, rect, label, enabled, primary=False):
        hovered = enabled and rect.collidepoint(self.pointer(pygame.mouse.get_pos()))
        if enabled and primary:
            color = "#492ABD" if hovered else ACCENT
            ink = WHITE
        else:
            color = "#EFE9FF" if hovered else WHITE if enabled else "#F5F3F8"
            ink = ACCENT if enabled else MUTED
        self.panel(rect, color=color, border=color if primary and enabled else BORDER, radius=9)
        glyph = self.fonts["small"].render(label, True, ink)
        self.screen.blit(glyph, glyph.get_rect(center=rect.center))

    def draw_preview(self, camera, point):
        plane = self.plane
        self.screen.blit(self.preview_background if camera is not None else self.gaze_background, plane)
        if camera is not None:
            height, width = camera.shape[:2]
            scale = min((plane.width - 12) / width, (plane.height - 12) / height)
            preview = cv2.resize(camera, (round(width * scale), round(height * scale)))
            image = pygame.surfarray.make_surface(preview[:, ::-1].swapaxes(0, 1))
            self.screen.blit(image, image.get_rect(center=plane.center))
            return

        clip = self.screen.get_clip()
        self.screen.set_clip(plane.inflate(-18, -18))
        if point is not None:
            area = plane.inflate(-45, -45)
            xy = (area.x + round(point[0] * area.width), area.y + round(point[1] * area.height))
            pygame.draw.circle(self.screen, "#8273CA", xy, 22, 1)
            pygame.draw.circle(self.screen, "#CABDFF", xy, 13, 2)
            pygame.draw.circle(self.screen, WHITE, xy, 4)
        self.screen.set_clip(clip)

    def draw(self, tracked, point, baseline, progress, armed, message, click_count, supported,
             camera_preview, cursor_enabled, face_status, speed, precision=False,
             range_message="F6  Calibrate screen"):
        self.screen.fill("#F5F3FA")
        self.panel((32, 36, 52, 52), color="#EAE2FF", border="#EAE2FF", radius=14)
        pygame.draw.ellipse(self.screen, ACCENT, (43, 54, 30, 16), 2)
        pygame.draw.circle(self.screen, ACCENT, (58, 62), 4)
        self.text("EyeTracker", (99, 31), "title")
        self.text("Gaze and blink controls for Windows", (101, 76), color=MUTED)

        status_ink = "#17624F" if tracked else "#815521"
        status_fill = "#E1F5ED" if tracked else "#F8EDDA"
        self.panel((783, 48, 185, 34), color=status_fill, border=status_fill, radius=17)
        pygame.draw.circle(self.screen, status_ink, (800, 65), 4)
        self.text(face_status, (813, 55), "small", status_ink)

        self.panel((32, 124, 568, 415))
        self.text("Camera preview" if camera_preview is not None else "Live gaze", (48, 141), "heading")
        description = ("Center your face and keep both eyes visible" if camera_preview is not None
                       else "Estimated gaze on the primary display")
        self.text(description, (48, 172), color=MUTED)
        self.draw_preview(camera_preview, point)
        self.button(self.range_button, range_message, not armed)

        self.panel((632, 124, 336, 232))
        self.text("Cursor control", (648, 141), "heading")
        self.keycap("F8", 915, 146)
        self.text("Precision mode is on." if precision else "Gaze moves the system pointer.",
                  (648, 176), color=ACCENT if precision else MUTED)
        self.text("Works while EyeTracker is minimized.", (648, 198), color=MUTED)
        label = "Release cursor" if cursor_enabled else "Take over cursor"
        self.button(self.takeover, label, supported, primary=not cursor_enabled)
        self.text("Cursor speed", (648, 290), "small")
        value = f"{round(100 * speed)}%"
        self.text(value, (952 - self.fonts["code"].size(value)[0], 290), "code", ACCENT)
        slider = self.speed_slider
        y = slider.centery
        knob = slider.left + round(slider.width * speed)
        pygame.draw.line(self.screen, "#E5DFF4", (slider.left, y), (slider.right, y), 5)
        pygame.draw.line(self.screen, ACCENT, (slider.left, y), (knob, y), 5)
        pygame.draw.circle(self.screen, ACCENT, (knob, y), 8)
        pygame.draw.circle(self.screen, WHITE, (knob, y), 4)

        self.panel((632, 371, 336, 168))
        self.text("Blink click", (648, 386), "heading")
        blink_status = f"On · {click_count} clicks" if armed else "Off"
        self.text(blink_status, (952 - self.fonts["small"].size(blink_status)[0], 392), "small",
                  "#17624F" if armed else MUTED)
        for i, line in enumerate(message):
            self.text(line, (648, 422 + i * 19), color=MUTED)
        if progress is not None:
            pygame.draw.rect(self.screen, BORDER, (648, 466, 304, 5), border_radius=3)
            if progress > 0:
                pygame.draw.rect(self.screen, ACCENT, (648, 466, round(304 * progress), 5), border_radius=3)
        self.button(self.calibrate, "Recalibrate" if baseline is not None else "Calibrate eyes",
                    supported and progress is None and not armed)
        self.button(self.toggle, "F9 to disable" if armed else "Enable clicking",
                    supported and baseline is not None and progress is None and not armed)

        pygame.draw.line(self.screen, BORDER, (32, 559), (968, 559))
        x = 32
        for key, label in (("F8", "Cursor"), ("F7", "Precision"), ("F9", "Blink click"), ("C", "Calibrate"),
                           ("F11", "Full screen"), ("Tab", "Minimize"), ("Esc", "Quit")):
            x = self.keycap(key, x, 575) + 8
            self.text(label, (x, 576), color=MUTED)
            x += self.fonts["body"].size(label)[0] + 24
        self.present()


    def draw_range(self, stage, elapsed, tracked):
        self.screen.fill("#171329")
        x, y = TARGETS[stage]
        point = (round(x * (SIZE[0] - 1)), round(y * (SIZE[1] - 1)))
        color = "#C6B5FF" if tracked else "#FFBE8B"
        pygame.draw.circle(self.screen, color, point, 16, 2)
        pygame.draw.circle(self.screen, color, point, 5)
        pygame.draw.arc(self.screen, color, pygame.Rect(point[0]-23, point[1]-23, 46, 46),
                        0, max(.01, min(elapsed / 1.5, 1)) * 6.283, 2)
        self.text(f"Screen calibration  ·  {stage + 1} of {len(TARGETS)}", (358, 83), "heading", WHITE)
        self.text("Keep your gaze on the dot until it moves.", (356, 120), color=WHITE)
        if not tracked:
            self.text("Waiting for your eyes", (423, 151), color=color)
        self.text("Esc  Cancel", (457, 552), "small", WHITE)
        self.present()
