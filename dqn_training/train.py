"""
dqn_training/train.py
Connects the two parts:   frame -> YOLO_inference -> state -> DQN -> action -> env

Run from the project folder:
    python dqn_training/train.py                                   # demo with ColorDetector
    python dqn_training/train.py --yolo-weights path/to/best.pt    # real YOLO
"""
import argparse
import os
import random
import sys

import numpy as np
import torch

torch.set_num_threads(1)  # tiny network: one thread is fastest

# let this script import the sibling YOLO_inference folder
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from YOLO_inference.yolo_inference import ColorDetector, STATE_DIM, YoloDetector, state_from_detections

from dqn_agent import DQNAgent
from env import COLORS, GridNavEnv


def run_episode(env, detector, agent, eps, train=True):
    """Play one episode. Returns (total reward, reached goal?)."""
    frame = env.reset()
    state = state_from_detections(detector.detect(frame))        # PERCEPTION (YOLO)
    total, done = 0.0, False
    while not done:
        action = agent.act(state, eps)                           # DECISION (DQN)
        frame, reward, done = env.step(action)
        next_state = state_from_detections(detector.detect(frame))
        if train:
            # only a real ending (goal/crash) is terminal; a time-out is not, so we still bootstrap
            agent.remember(state, action, reward, next_state, abs(reward) >= 0.99)
            agent.learn()
        state, total = next_state, total + reward
    return total, reward > 0.5


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--yolo-weights", default=None, help="YOLO weights; omit to use the color-detector demo")
    p.add_argument("--episodes", type=int, default=2000)
    p.add_argument("--eps-decay-episodes", type=int, default=800)  # episodes to go from eps 1.0 -> 0.05
    p.add_argument("--save", default="dqn_policy.pt")
    args = p.parse_args()

    env = GridNavEnv()
    detector = YoloDetector(args.yolo_weights) if args.yolo_weights else ColorDetector(COLORS)
    agent = DQNAgent(STATE_DIM, env.n_actions)

    returns = []
    for ep in range(1, args.episodes + 1):
        eps = max(0.05, 1.0 - ep / args.eps_decay_episodes)      # explore less over time
        returns.append(run_episode(env, detector, agent, eps)[0])
        if ep % 50 == 0:
            results = [run_episode(env, detector, agent, 0.0, train=False) for _ in range(50)]
            print(f"ep {ep:4d} | train avg {np.mean(returns[-50:]):+.2f} | "
                  f"eval goal rate {np.mean([w for _, w in results]):.0%}")

    torch.save(agent.q.state_dict(), args.save)
    print("saved", args.save)


if __name__ == "__main__":
    main()
