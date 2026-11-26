"""
dqn_inference/render.py
CAR THEME: draws the simulation window. The agent is a car, obstacles are traffic cones
and the goal is a checkered finish bay.

This is only what you watch. The detector still reads the environment's own small frame
(shown in the side panel), so a trained policy does not depend on this drawing.
"""
import cv2
import numpy as np

CELLS, TILE = 8, 72                       # grid size, pixels per grid cell
VIEW, PANEL = CELLS * TILE, 340           # window: road (square) + side panel, in pixels
SS = 4                                    # sprites are drawn 4x larger, then shrunk (smooth edges)
ACTIONS = ["up", "down", "left", "right"]
NAMES = {"agent": "car", "goal": "finish", "obstacle": "cone"}   # detector class -> label on screen
WHITE, GREY, YELLOW = (235, 235, 235), (130, 130, 130), (0, 220, 255)   # all colors are BGR
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _canvas():
    """Empty transparent sprite (BGRA) at drawing resolution."""
    return np.zeros((TILE * SS, TILE * SS, 4), np.uint8)


def _box(img, x1, y1, x2, y2, color, radius=0):
    """Filled rectangle with rounded corners. Coordinates are in screen pixels within one tile."""
    x1, y1, x2, y2, r = (int(v * SS) for v in (x1, y1, x2, y2, radius))
    c = (*color, 255)
    cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), c, -1)
    cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), c, -1)
    for center in [(x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)]:
        cv2.circle(img, center, r, c, -1)


def _shrink(img):
    return cv2.resize(img, (TILE, TILE), interpolation=cv2.INTER_AREA)


def _car():
    """Top-down car, nose pointing up."""
    s = _canvas()
    for x in (15, 49):                                       # wheels
        for y in (13, 45):
            _box(s, x, y, x + 8, y + 14, (15, 15, 15), 3)
    _box(s, 19, 6, 53, 66, (215, 110, 25), 12)               # body
    _box(s, 23, 22, 49, 31, (70, 45, 30), 3)                 # windshield
    _box(s, 23, 32, 49, 47, (245, 150, 55), 4)               # roof
    _box(s, 24, 49, 48, 55, (70, 45, 30), 2)                 # rear window
    for x in (22, 42):
        _box(s, x, 7, x + 8, 12, (150, 240, 255), 2)         # headlights
        _box(s, x, 61, x + 8, 65, (40, 40, 235), 1)          # tail lights
    return _shrink(s)


def _cone():
    s = _canvas()
    _box(s, 12, 12, 60, 60, (20, 90, 200), 8)                # square base
    for radius, color in [(20, (25, 125, 250)), (14, WHITE), (9, (25, 125, 250)), (3, (10, 60, 140))]:
        cv2.circle(s, (36 * SS, 36 * SS), radius * SS, (*color, 255), -1)
    return _shrink(s)


def _finish():
    s = _canvas()
    _box(s, 4, 4, 68, 68, (70, 200, 60), 6)                  # green bay outline
    for i in range(7):
        for j in range(7):
            _box(s, 8 + 8 * i, 8 + 8 * j, 16 + 8 * i, 16 + 8 * j,
                 (240, 240, 240) if (i + j) % 2 == 0 else (25, 25, 25))
    return _shrink(s)


def _road():
    """Asphalt with dashed lane markings between the cells."""
    noise = np.random.default_rng(0).integers(-6, 7, (VIEW, VIEW, 1))
    road = np.clip(62 + noise, 0, 255).astype(np.uint8).repeat(3, axis=2)
    for k in range(1, CELLS):
        for start in range(8, VIEW, 24):
            cv2.line(road, (k * TILE, start), (k * TILE, start + 10), (115, 115, 115), 1)
            cv2.line(road, (start, k * TILE), (start + 10, k * TILE), (115, 115, 115), 1)
    cv2.rectangle(road, (1, 1), (VIEW - 2, VIEW - 2), (0, 190, 240), 3)   # yellow curb
    return road


ROAD, CAR, CONE, FINISH = _road(), _car(), _cone(), _finish()


def _paste(img, sprite, cell):
    """Alpha-blend a sprite onto the road. cell = (x, y) in grid units, may be fractional."""
    x, y = (int(round(v * TILE)) for v in cell)
    area = img[y:y + TILE, x:x + TILE]
    alpha = sprite[..., 3:] / 255.0
    # shrinking a transparent sprite leaves its colors already multiplied by alpha
    area[:] = np.clip(sprite[..., :3] + area * (1 - alpha), 0, 255).astype(np.uint8)


def draw(car, heading, goal, obstacles, frame, dets, class_names, lines,
         q_values=None, action=None, banner=None):
    """Build one window image.
    car: (x, y) grid position, may be between cells; heading: degrees clockwise from up.
    frame: the RGB image the detector saw. dets: its detections, drawn as boxes."""
    view = ROAD.copy()
    _paste(view, FINISH, goal)
    for o in obstacles:
        _paste(view, CONE, o)
    turn = cv2.getRotationMatrix2D((TILE / 2, TILE / 2), -heading, 1.0)
    _paste(view, cv2.warpAffine(CAR, turn, (TILE, TILE), flags=cv2.INTER_LINEAR), car)

    for d in dets:
        x1, y1 = int((d.cx - d.w / 2) * VIEW), int((d.cy - d.h / 2) * VIEW)
        x2, y2 = int((d.cx + d.w / 2) * VIEW), int((d.cy + d.h / 2) * VIEW)
        cv2.rectangle(view, (x1, y1), (x2, y2), WHITE, 1, cv2.LINE_AA)
        label = f"{NAMES[class_names[d.cls]]} {d.conf:.2f}"
        (w, h), _ = cv2.getTextSize(label, FONT, 0.38, 1)
        lx = max(0, min(x1, VIEW - w - 4))                   # keep the label inside the road
        ly = y1 if y1 >= h + 6 else y1 + h + 6
        cv2.rectangle(view, (lx, ly - h - 6), (lx + w + 4, ly), (20, 20, 20), -1)
        cv2.putText(view, label, (lx + 2, ly - 3), FONT, 0.38, WHITE, 1, cv2.LINE_AA)

    if banner:
        (w, h), _ = cv2.getTextSize(banner, FONT, 1.6, 3)
        middle = 3 * VIEW // 4 if car[1] < CELLS / 2 else VIEW // 4    # away from the car
        x, y = (VIEW - w) // 2, middle + h // 2
        cv2.rectangle(view, (x - 20, y - h - 20), (x + w + 20, y + 20), (20, 20, 20), -1)
        cv2.putText(view, banner, (x, y), FONT, 1.6, YELLOW, 3, cv2.LINE_AA)

    panel = np.full((VIEW, PANEL, 3), 30, np.uint8)

    def text(s, y, color=WHITE):
        cv2.putText(panel, s, (16, y), FONT, 0.55, color, 1, cv2.LINE_AA)

    for i, line in enumerate(lines):
        text(line, 34 + 28 * i)
    top = 34 + 28 * len(lines) + 20
    if q_values is not None:
        text("Q-values (highlight = chosen)", top, GREY)
        for i, (name, q) in enumerate(zip(ACTIONS, q_values)):
            text(f"{name:<6} {q:+.2f}", top + 30 + 26 * i, YELLOW if i == action else GREY)
    text("detector input", 340, GREY)
    panel[354:498, 16:160] = cv2.resize(frame[..., ::-1], (144, 144), interpolation=cv2.INTER_NEAREST)
    text("space: pause   q: quit", VIEW - 18, GREY)
    return np.hstack([view, panel])
