"""
dqn_inference/simulate.py
SIMULATION: loads a trained policy and drives the car with it, with no learning and no exploration.

    frame -> detector -> state -> trained Q-network -> action -> env -> window

Run from the project folder:
    python3 dqn_inference/simulate.py                      # opens a window
    python3 dqn_inference/simulate.py --headless           # only prints the results
Keys in the window: space = pause, q / Esc = quit.
"""
import argparse
import os
import sys
from dataclasses import replace

import torch

# let this script import the sibling folders
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [ROOT, os.path.join(ROOT, "dqn_training")]
from YOLO_inference.yolo_inference import (CLASSES, STATE_DIM, ColorDetector, YoloDetector,
                                           state_from_detections)

from dqn_agent import QNetwork
from env import COLORS, GridNavEnv

HEADINGS = [0, 180, 270, 90]    # car direction for each action (up, down, left, right), degrees
FRAME_MS = 30                   # animation frame time
WINDOW = "Self-driving car: YOLO perception + DQN decisions"


class Window:
    """The OpenCV window. show() returns False once the user wants to quit."""

    def __init__(self):
        import cv2
        import render
        self.cv2, self.render = cv2, render

    def _open(self):
        return self.cv2.getWindowProperty(WINDOW, self.cv2.WND_PROP_VISIBLE) >= 1

    def show(self, image, ms):
        self.cv2.imshow(WINDOW, image)
        key = self.cv2.waitKey(max(1, ms)) & 0xFF
        if key == ord(" "):                                  # pause until space or quit
            key = 0
            while key not in (ord(" "), ord("q"), 27) and self._open():
                key = self.cv2.waitKey(50) & 0xFF
        return key not in (ord("q"), 27) and self._open()

    def drive(self, start, end, heading, new_heading, env, frame, dets, lines, q, action, ms):
        """Animate one step: the car turns toward the action, then rolls to the next cell."""
        turn = (new_heading - heading + 180) % 360 - 180     # shortest way round
        n = max(1, ms // FRAME_MS)
        for i in range(1, n + 1):
            t = i / n
            move = t * t * (3 - 2 * t)                       # smooth start and stop
            car = [a + (b - a) * move for a, b in zip(start, end)]
            # the car's detection box rides along with it during the animation
            shift = [(c - a) / env.N for c, a in zip(car, start)]
            boxes = [replace(d, cx=d.cx + shift[0], cy=d.cy + shift[1])
                     if CLASSES[d.cls] == "agent" else d for d in dets]
            image = self.render.draw(car, heading + turn * min(1, 2.5 * t), env.goal, env.obstacles,
                                     frame, boxes, CLASSES, lines, q, action)
            if not self.show(image, ms // n):
                return False
        return True

    def result(self, env, heading, frame, dets, lines, banner, ms):
        """Hold the final position with the outcome written across the road."""
        image = self.render.draw(env.agent, heading, env.goal, env.obstacles,
                                 frame, dets, CLASSES, lines, banner=banner)
        return self.show(image, ms)

    def close(self):
        self.cv2.destroyAllWindows()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default="dqn_policy.pt", help="file saved by dqn_training/train.py")
    p.add_argument("--yolo-weights", default=None, help="YOLO weights; omit to use the color detector")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--delay", type=int, default=300, help="milliseconds per step in the window")
    p.add_argument("--headless", action="store_true", help="no window, only print the results")
    args = p.parse_args()

    if not os.path.isfile(args.policy):
        sys.exit(f"no policy at '{args.policy}'. Train one first: python3 dqn_training/train.py")

    env = GridNavEnv()
    detector = YoloDetector(args.yolo_weights) if args.yolo_weights else ColorDetector(COLORS)
    net = QNetwork(STATE_DIM, env.n_actions)
    net.load_state_dict(torch.load(args.policy, weights_only=True))
    net.eval()
    window = None if args.headless else Window()

    tally = {"goal": 0, "crash": 0, "timeout": 0}
    running = True
    for ep in range(1, args.episodes + 1):
        frame, done, total, step, heading = env.reset(), False, 0.0, 0, 0

        def status(second):
            return [f"episode {ep}/{args.episodes}", second, f"reward  {total:+.2f}",
                    f"goals {tally['goal']}  crashes {tally['crash']}  timeouts {tally['timeout']}"]

        while running and not done:
            dets = detector.detect(frame)                            # PERCEPTION
            with torch.no_grad():
                q = net(torch.tensor(state_from_detections(dets)).unsqueeze(0))[0]
            action = int(q.argmax())                                 # DECISION (always greedy)
            start = env.agent
            next_frame, reward, done = env.step(action)
            if window:
                running = window.drive(start, env.agent, heading, HEADINGS[action], env, frame, dets,
                                       status(f"step    {step}"), q.tolist(), action, args.delay)
            frame, heading = next_frame, HEADINGS[action]
            total, step = total + reward, step + 1
        if not running:
            break

        outcome = "goal" if reward > 0.5 else "crash" if reward <= -0.99 else "timeout"
        tally[outcome] += 1
        print(f"episode {ep:3d} | {outcome:<7} | steps {step:2d} | reward {total:+.2f}")
        if window:
            banner = {"goal": "FINISH!", "crash": "CRASH!", "timeout": "TIME UP"}[outcome]
            running = window.result(env, heading, frame, detector.detect(frame),
                                    status(f"result: {outcome.upper()}"), banner, args.delay * 4)
            if not running:
                break

    played = sum(tally.values())
    if played:
        print(f"\n{played} episodes | goals {tally['goal']} ({tally['goal'] / played:.0%}) | "
              f"crashes {tally['crash']} | timeouts {tally['timeout']}")
    if window:
        window.close()


if __name__ == "__main__":
    main()
