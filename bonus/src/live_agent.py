"""
DQN Agent adapted for the live multi-modal interview environment.

Same core architecture as the profile-based agent but with:
- Larger state space (66 dims instead of 10) to handle multi-modal input
- Deeper network to capture cross-modal patterns
- Modified for temporal decision making (CONTINUE/FLAG/CLEAR)
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque

from bonus.src.multimodal_features import STATE_DIM


class MultiModalQNetwork(nn.Module):
    """
    Deeper network for multi-modal features.

    Uses separate initial layers for each modality group before
    combining them — this encourages the network to learn
    modality-specific patterns before fusing.
    """

    def __init__(self, state_dim=STATE_DIM, action_dim=3, hidden=128):
        super().__init__()

        # modality-specific feature processing
        # visual features: indices 0-4, audio: 5-10, screen: 11-15, cross-modal: 16-19
        self.visual_encoder = nn.Sequential(
            nn.Linear(5, 32), nn.ReLU(), nn.Dropout(0.1)
        )
        self.audio_encoder = nn.Sequential(
            nn.Linear(6, 32), nn.ReLU(), nn.Dropout(0.1)
        )
        self.screen_encoder = nn.Sequential(
            nn.Linear(5, 32), nn.ReLU(), nn.Dropout(0.1)
        )
        self.crossmodal_encoder = nn.Sequential(
            nn.Linear(4, 16), nn.ReLU()
        )

        # temporal + aggregate features (window mean: 20, window std: 20, trends: 5, progress: 1)
        self.temporal_encoder = nn.Sequential(
            nn.Linear(46, 64), nn.ReLU(), nn.Dropout(0.1)
        )

        # fusion layers
        # 32 + 32 + 32 + 16 + 64 = 176
        self.fusion = nn.Sequential(
            nn.Linear(176, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, action_dim),
        )

    def forward(self, x):
        # split input into modality groups
        # current timestep features (first 20)
        visual = x[:, 0:5]
        audio = x[:, 5:11]
        screen = x[:, 11:16]
        crossmodal = x[:, 16:20]

        # temporal/aggregate features (remaining 46)
        temporal = x[:, 20:]

        # encode each modality
        v_enc = self.visual_encoder(visual)
        a_enc = self.audio_encoder(audio)
        s_enc = self.screen_encoder(screen)
        cm_enc = self.crossmodal_encoder(crossmodal)
        t_enc = self.temporal_encoder(temporal)

        # fuse and decide
        fused = torch.cat([v_enc, a_enc, s_enc, cm_enc, t_enc], dim=1)
        return self.fusion(fused)


class ReplayBuffer:
    """Same replay buffer as core module."""

    def __init__(self, capacity=20000):
        self.buf = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buf.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buf, batch_size)
        s, a, r, ns, d = zip(*batch)
        return (
            np.array(s, dtype=np.float32),
            np.array(a, dtype=np.int64),
            np.array(r, dtype=np.float32),
            np.array(ns, dtype=np.float32),
            np.array(d, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buf)


class LiveDQNAgent:
    """
    DQN agent for the live interview environment.

    Key difference from core agent: uses the multi-modal Q-network
    with modality-specific encoders, and the action space represents
    temporal decisions (CONTINUE/FLAG/CLEAR) rather than
    investigation-based decisions.
    """

    def __init__(
        self,
        state_dim=STATE_DIM,
        action_dim=3,
        hidden=128,
        lr=5e-4,
        gamma=0.97,
        eps_start=1.0,
        eps_end=0.05,
        eps_decay=0.997,
        buffer_size=20000,
        batch_size=64,
        target_update_freq=15,
        device="cpu",
    ):
        self.action_dim = action_dim
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.device = torch.device(device)

        self.epsilon = eps_start
        self.eps_end = eps_end
        self.eps_decay = eps_decay

        self.q_net = MultiModalQNetwork(state_dim, action_dim, hidden).to(self.device)
        self.target_net = MultiModalQNetwork(state_dim, action_dim, hidden).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)
        self.loss_fn = nn.SmoothL1Loss()  # Huber loss — more robust than MSE
        self.replay = ReplayBuffer(capacity=buffer_size)

        self.step_count = 0
        self.losses = []

    def select_action(self, state, training=True):
        if training and random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)

        with torch.no_grad():
            s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            return self.q_net(s).argmax(dim=1).item()

    def get_q_values(self, state):
        with torch.no_grad():
            s = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            return self.q_net(s).cpu().numpy().flatten()

    def store(self, state, action, reward, next_state, done):
        self.replay.push(state, action, reward, next_state, done)

    def train_step(self):
        if len(self.replay) < self.batch_size:
            return 0.0

        states, actions, rewards, next_states, dones = self.replay.sample(self.batch_size)

        s = torch.FloatTensor(states).to(self.device)
        a = torch.LongTensor(actions).to(self.device)
        r = torch.FloatTensor(rewards).to(self.device)
        ns = torch.FloatTensor(next_states).to(self.device)
        d = torch.FloatTensor(dones).to(self.device)

        current_q = self.q_net(s).gather(1, a.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            # double DQN: use q_net for action selection, target_net for value
            next_actions = self.q_net(ns).argmax(dim=1)
            next_q = self.target_net(ns).gather(1, next_actions.unsqueeze(1)).squeeze(1)
            target_q = r + self.gamma * next_q * (1 - d)

        loss = self.loss_fn(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), max_norm=1.0)
        self.optimizer.step()

        self.step_count += 1
        loss_val = loss.item()
        self.losses.append(loss_val)

        if self.step_count % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

        return loss_val

    def decay_epsilon(self):
        self.epsilon = max(self.eps_end, self.epsilon * self.eps_decay)

    def save(self, path):
        torch.save({
            "q_net": self.q_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epsilon": self.epsilon,
            "step_count": self.step_count,
        }, path)

    def load(self, path):
        ckpt = torch.load(path, map_location=self.device)
        self.q_net.load_state_dict(ckpt["q_net"])
        self.target_net.load_state_dict(ckpt["target_net"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.epsilon = ckpt["epsilon"]
        self.step_count = ckpt["step_count"]
