# YOLO Perception, DQN Decision Making

A car drives to a finish bay around traffic cones. A detector turns each camera frame into a small
state vector, and a Double DQN picks the next move.

```
frame -> detector -> state vector -> DQN -> action -> environment
```

![Simulation window](docs/simulation.png)

**Website:** https://denizkarya1999.github.io

## What is real and what is a stand-in

- The environment is a toy 8x8 grid with four moves (up, down, left, right).
- The demo detects objects with `ColorDetector`, which finds flat colors. No YOLO weights are
  included. `YoloDetector` has the same interface, for a model trained on the classes `agent`,
  `goal` and `obstacle`.
- The car theme is only the on-screen drawing. The detector reads the environment's own small
  frame, shown as "detector input" in the window.

## Layout

```
YOLO_inference/
  yolo_inference.py   perception: YoloDetector, ColorDetector, state_from_detections()
dqn_training/
  dqn_agent.py        Double DQN and replay buffer
  env.py              toy grid environment that renders RGB frames
  train.py            training entry point
dqn_inference/
  simulate.py         drives the car with a trained policy (no learning)
  render.py           car theme drawing
dqn_policy.pt         trained demo policy
```

## Install

```bash
pip install -r requirements.txt
```

## Simulate (inference)

The included policy lets you run the simulation straight away:

```bash
python3 dqn_inference/simulate.py
```

Space pauses, `q` or Esc quits. Options: `--policy` (`dqn_policy.pt`), `--episodes` (20),
`--delay` (300 ms per step), `--yolo-weights`, `--headless` (print results only).

In one 500-episode run, the included policy reached the finish in 86% of episodes, crashed in 2
and ran out of steps in 69.

## Train

Train the demo (uses `ColorDetector`, no YOLO weights needed). This overwrites `dqn_policy.pt`:

```bash
python3 dqn_training/train.py
```

Train with your own YOLO model:

```bash
python3 dqn_training/train.py --yolo-weights path/to/best.pt
```

Options: `--episodes` (2000), `--eps-decay-episodes` (800), `--save` (`dqn_policy.pt`).

---

#YOLO #DQN #DoubleDQN #ReinforcementLearning #ComputerVision #ObjectDetection #PyTorch #OpenCV #Simulation #Python
