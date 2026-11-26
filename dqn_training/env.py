"""
dqn_training/env.py
A tiny toy environment that returns RGB frames (so YOLO has something to look at).
Replace it with your own environment: it only needs reset() -> frame
and step(action) -> (frame, reward, done), plus n_actions.
"""
import random

import numpy as np

# Color used to draw each class in the toy frames
COLORS = {"agent": (0, 0, 255), "goal": (0, 255, 0), "obstacle": (255, 0, 0)}


class GridNavEnv:
    """8x8 grid drawn as a 96x96 image. Reach the green goal, avoid red obstacles.
    Actions: 0=up, 1=down, 2=left, 3=right."""
    N, CELL, MAX_STEPS = 8, 12, 40
    n_actions = 4
    MOVES = [(0, -1), (0, 1), (-1, 0), (1, 0)]

    def reset(self):
        cells = [(x, y) for x in range(self.N) for y in range(self.N)]
        while True:  # random layout, goal at least 3 cells from the agent
            self.agent, self.goal, *self.obstacles = random.sample(cells, 4)
            if self._dist() >= 3:
                break
        self.t = 0
        return self._render()

    def _dist(self):
        return abs(self.agent[0] - self.goal[0]) + abs(self.agent[1] - self.goal[1])

    def step(self, action):
        self.t += 1
        before = self._dist()
        dx, dy = self.MOVES[action]
        x, y = self.agent[0] + dx, self.agent[1] + dy
        reward, done = -0.01, False                      # small cost per step
        if not (0 <= x < self.N and 0 <= y < self.N):
            reward -= 0.05                               # hit the wall, stay in place
        else:
            self.agent = (x, y)
            if self.agent in self.obstacles:
                reward, done = -1.0, True                # crashed
            elif self.agent == self.goal:
                reward, done = 1.0, True                 # success
            else:
                reward += 0.05 * (before - self._dist()) # small bonus for getting closer
        return self._render(), reward, done or self.t >= self.MAX_STEPS

    def _render(self):
        """Draw every object as a colored square (1px gap so neighbors stay separate)."""
        img = np.zeros((self.N * self.CELL, self.N * self.CELL, 3), np.uint8)
        items = [(self.goal, "goal")] + [(o, "obstacle") for o in self.obstacles] + [(self.agent, "agent")]
        for (x, y), name in items:
            c = self.CELL
            img[y * c + 1:(y + 1) * c - 1, x * c + 1:(x + 1) * c - 1] = COLORS[name]
        return img
