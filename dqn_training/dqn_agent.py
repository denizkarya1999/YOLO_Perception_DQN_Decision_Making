"""
dqn_training/dqn_agent.py
DECISION MAKING: a Double DQN. It knows nothing about YOLO or images,
only a state vector and a number of actions.
"""
import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class QNetwork(nn.Module):
    """state vector -> one Q-value per action."""

    def __init__(self, state_dim, n_actions, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions))

    def forward(self, x):
        return self.net(x)


class DQNAgent:
    def __init__(self, state_dim, n_actions, lr=1e-3, gamma=0.99,
                 buffer_size=50_000, batch_size=64, target_sync=500):
        self.n_actions, self.gamma = n_actions, gamma
        self.batch_size, self.target_sync = batch_size, target_sync
        self.q = QNetwork(state_dim, n_actions)         # online network (trained)
        self.q_target = QNetwork(state_dim, n_actions)  # target network (slow copy, stabilizes learning)
        self.q_target.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.buffer = deque(maxlen=buffer_size)          # replay buffer
        self.steps = 0

    def act(self, state, eps):
        """Epsilon-greedy: random action with probability eps, otherwise best Q-value."""
        if random.random() < eps:
            return random.randrange(self.n_actions)
        with torch.no_grad():
            return int(self.q(torch.tensor(state).unsqueeze(0)).argmax())

    def remember(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, float(done)))

    def learn(self):
        """One gradient step on a random batch from the replay buffer."""
        if len(self.buffer) < self.batch_size:
            return
        s, a, r, s2, d = zip(*random.sample(self.buffer, self.batch_size))
        s, s2 = torch.tensor(np.array(s)), torch.tensor(np.array(s2))
        a, r, d = torch.tensor(a), torch.tensor(r, dtype=torch.float32), torch.tensor(d)

        q = self.q(s).gather(1, a.unsqueeze(1)).squeeze(1)   # Q(s, a) for the actions taken
        with torch.no_grad():
            # Double DQN: online net picks the next action, target net scores it
            best_next = self.q(s2).argmax(1, keepdim=True)
            q_next = self.q_target(s2).gather(1, best_next).squeeze(1)
            target = r + self.gamma * (1 - d) * q_next       # Bellman target
        loss = F.smooth_l1_loss(q, target)

        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)  # avoid exploding gradients
        self.opt.step()

        self.steps += 1
        if self.steps % self.target_sync == 0:               # refresh the target network
            self.q_target.load_state_dict(self.q.state_dict())
