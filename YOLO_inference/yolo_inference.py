"""
YOLO_inference/yolo_inference.py
PERCEPTION: turns a camera/game frame into a small vector the DQN can use.

    frame (RGB image) -> detector -> list of Detection -> state_from_detections() -> vector

No reinforcement learning code lives here. YOLO is only used for inference
(it is never trained by the DQN).
"""
from dataclasses import dataclass

import numpy as np

# Classes the DQN cares about, and how many of each it keeps in the state.
# If your YOLO model uses different class names, change them here.
CLASSES = ["agent", "goal", "obstacle"]
SLOTS = {"agent": 1, "goal": 1, "obstacle": 2}
FEATS = 6                                   # per object: present, cx, cy, w, h, conf
# plus an (dx, dy) offset from the agent for the goal and for each obstacle slot
STATE_DIM = sum(SLOTS.values()) * FEATS + 2 * (1 + SLOTS["obstacle"])


@dataclass
class Detection:
    """One detected object. Box values are normalized to 0..1."""
    cls: int      # index into CLASSES
    cx: float     # box center x
    cy: float     # box center y
    w: float      # box width
    h: float      # box height
    conf: float   # detector confidence


class YoloDetector:
    """Real YOLO (Ultralytics). Needs: pip install ultralytics"""

    def __init__(self, weights, conf=0.25):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.conf = conf
        # map YOLO's class ids to our CLASSES list, matching by class name
        self.id_map = {i: CLASSES.index(n) for i, n in self.model.names.items() if n in CLASSES}

    def detect(self, frame):
        """frame: RGB uint8 array (H, W, 3) -> list of Detection."""
        # Ultralytics treats numpy images as BGR, so flip RGB -> BGR
        result = self.model.predict(frame[..., ::-1].copy(), conf=self.conf, verbose=False)[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []
        xywhn = boxes.xywhn.cpu().numpy()                 # normalized center-x, center-y, w, h
        classes = boxes.cls.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()
        return [Detection(self.id_map[c], *map(float, b), float(p))
                for b, c, p in zip(xywhn, classes, confs) if c in self.id_map]


class ColorDetector:
    """Stand-in for YOLO in the toy demo: finds each class by its flat color.
    Same detect() interface as YoloDetector, so you can swap them freely."""

    def __init__(self, colors):
        self.colors = colors  # {"agent": (r, g, b), ...}

    def detect(self, frame):
        from scipy import ndimage
        H, W, _ = frame.shape
        found = []
        for ci, name in enumerate(CLASSES):
            mask = np.all(frame == self.colors[name], axis=-1)   # pixels of this color
            blobs, _ = ndimage.label(mask)                       # one blob per object
            for ys, xs in ndimage.find_objects(blobs):
                found.append(Detection(ci,
                                       (xs.start + xs.stop) / 2 / W, (ys.start + ys.stop) / 2 / H,
                                       (xs.stop - xs.start) / W, (ys.stop - ys.start) / H, 1.0))
        return found


def state_from_detections(dets):
    """Convert a list of Detection into a fixed-size float vector (length STATE_DIM).
    Each class gets fixed slots; empty slots are zeros. Slots are ordered by distance
    to the agent so the same obstacle tends to stay in the same slot."""
    by_class = {i: [d for d in dets if d.cls == i] for i in range(len(CLASSES))}
    agent = max(by_class[CLASSES.index("agent")], key=lambda d: d.conf, default=None)
    goal = max(by_class[CLASSES.index("goal")], key=lambda d: d.conf, default=None)

    vec = []
    for ci, name in enumerate(CLASSES):
        objs = by_class[ci]
        if agent is not None:   # nearest-to-agent first
            objs = sorted(objs, key=lambda d: (d.cx - agent.cx) ** 2 + (d.cy - agent.cy) ** 2)
        for k in range(SLOTS[name]):
            if k < len(objs):
                d = objs[k]
                vec += [1.0, d.cx, d.cy, d.w, d.h, d.conf]
            else:
                vec += [0.0] * FEATS            # object not seen
    # offsets from the agent to the goal and to each obstacle (x8 = roughly "cells", so values are ~1 per cell):
    # the most useful features
    # for navigation, since they say "which way is the goal / what is next to me"
    def offset(obj):
        return [8 * (obj.cx - agent.cx), 8 * (obj.cy - agent.cy)] if (agent and obj) else [0.0, 0.0]

    vec += offset(goal)
    obstacles = sorted(by_class[CLASSES.index("obstacle")],
                       key=lambda d: (d.cx - agent.cx) ** 2 + (d.cy - agent.cy) ** 2) if agent else []
    for k in range(SLOTS["obstacle"]):
        vec += offset(obstacles[k] if k < len(obstacles) else None)
    return np.array(vec, dtype=np.float32)
