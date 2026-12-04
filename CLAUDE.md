# CLAUDE.md

Guidance for Claude Code when working in this repository.

## What this is

A small teaching demo: a car drives to a finish bay around traffic cones on a toy 8x8 grid.
A detector turns each frame into a small state vector, and a Double DQN picks the next move.

```
frame -> detector -> state vector -> DQN -> action -> environment
```

## Commands

Run everything from the project folder.

```bash
pip install -r requirements.txt
python3 dqn_inference/simulate.py                # opens the simulation window
python3 dqn_inference/simulate.py --headless     # prints the results only
python3 dqn_training/train.py                    # trains the demo, overwrites dqn_policy.pt
python3 dqn_training/train.py --yolo-weights path/to/best.pt
```

There are no tests. To check a change, run
`python3 dqn_inference/simulate.py --headless --episodes 20` and read the summary line.

## Where things are

- `YOLO_inference/yolo_inference.py`: perception. `YoloDetector`, `ColorDetector` and
  `state_from_detections()`. No reinforcement learning code lives here.
- `dqn_training/dqn_agent.py`: the Double DQN and the replay buffer. It knows nothing about
  images or YOLO, only a state vector and a number of actions.
- `dqn_training/env.py`: the toy grid environment. It returns RGB frames.
- `dqn_training/train.py`: the training entry point, which connects the parts.
- `dqn_inference/simulate.py`: drives the car with a trained policy, with no learning.
- `dqn_inference/render.py`: the car theme. It is only what is drawn on screen.

## Things to know before changing code

- **Keep the three parts apart.** Perception, decision making and drawing do not import one
  another's internals. The detector reads the environment's own small frame, not the car
  drawing, so a trained policy does not depend on `render.py`.
- **`dqn_policy.pt` is tracked on purpose.** `.gitignore` ignores every other `.pt` file.
  Training overwrites it, so do not commit a retrained policy unless that was asked for. To
  try a training run without touching it, pass `--save` with another file name.
- **The README states measured results** (the share of episodes that reach the finish).
  If the policy, the environment or the state vector changes, measure again before the
  numbers are kept or changed.
- **Say what is a stand-in.** No YOLO weights are included; the demo uses `ColorDetector`.
  The README's "What is real and what is a stand-in" section must stay true.
- A change to the state vector (`state_from_detections()`) changes the input size of the
  network, so the included policy has to be trained again.
- `ultralytics` is needed only with `--yolo-weights`. Keep that import optional.

## Writing style

Every file starts with a docstring that says what the file is for and how to run it.
Comments and the README are short, plain sentences.
