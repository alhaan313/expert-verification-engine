"""
RL environment for evaluating candidates.

Gym-compatible. Agent sees features and picks: PASS / FLAG / INVESTIGATE.
INVESTIGATE reveals more features but costs a small penalty.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import List, Optional, Tuple

from core.src.data_generator import Candidate, generate_dataset
from core.src.features import extract_features

PASS = 0
FLAG = 1
INVESTIGATE = 2

# reward design is intentionally lopsided —
# letting a fraud through is much worse for the business than
# accidentally flagging a legit person for extra review
REWARDS = {
    "correct_flag": 10.0,
    "correct_pass": 5.0,
    "false_flag": -8.0,
    "false_pass": -15.0,       # worst case — fraud on a client call
    "investigate_cost": -1.0,
}

MAX_INVESTIGATE = 2


class ExpertFraudEnv(gym.Env):
    """
    Each episode = evaluating one candidate.
    State is a 10-dim feature vector, actions are discrete (3).
    """
    metadata = {"render_modes": ["human"]}

    def __init__(self, candidates=None, render_mode=None):
        super().__init__()
        self.candidates = candidates or generate_dataset(n_candidates=200)
        self.render_mode = render_mode

        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(10,), dtype=np.float32)
        self.action_space = spaces.Discrete(3)

        self._candidate = None
        self._inv_level = 0
        self._idx = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._candidate = self.candidates[self._idx % len(self.candidates)]
        self._idx += 1
        self._inv_level = 0

        obs = extract_features(self._candidate, investigation_level=0)
        return obs, {"candidate_id": self._candidate.id}

    def step(self, action):
        assert self._candidate is not None, "call reset() first"

        is_fraud = self._candidate.is_fraudulent
        terminated = False
        truncated = False

        if action == PASS:
            reward = REWARDS["correct_pass"] if not is_fraud else REWARDS["false_pass"]
            terminated = True
        elif action == FLAG:
            reward = REWARDS["correct_flag"] if is_fraud else REWARDS["false_flag"]
            terminated = True
        elif action == INVESTIGATE:
            if self._inv_level < MAX_INVESTIGATE:
                self._inv_level += 1
                reward = REWARDS["investigate_cost"]
            else:
                reward = REWARDS["investigate_cost"]
                truncated = True
        else:
            raise ValueError(f"invalid action: {action}")

        obs = extract_features(self._candidate, self._inv_level)

        info = {
            "candidate_id": self._candidate.id,
            "is_fraudulent": is_fraud,
            "investigation_level": self._inv_level,
            "action_taken": ["PASS", "FLAG", "INVESTIGATE"][action],
        }

        if self.render_mode == "human" and terminated:
            verdict = "FLAG" if action == FLAG else "PASS"
            actual = "FRAUD" if is_fraud else "LEGIT"
            mark = "✓" if (action == FLAG) == is_fraud else "✗"
            print(f"  [{mark}] {self._candidate.id}: {verdict} (actual={actual}, inv={self._inv_level})")

        return obs, reward, terminated, truncated, info


class ExpertFraudEvalEnv(ExpertFraudEnv):
    """same thing but tracks results for metrics"""

    def __init__(self, candidates, **kwargs):
        super().__init__(candidates=candidates, **kwargs)
        self.results = []

    def reset(self, **kwargs):
        self.results = []
        return super().reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        if terminated or truncated:
            self.results.append({
                "candidate_id": info["candidate_id"],
                "is_fraudulent": info["is_fraudulent"],
                "action": action,
                "predicted_fraud": action == FLAG,
                "correct": (action == FLAG) == info["is_fraudulent"],
                "reward": reward,
                "investigations": info["investigation_level"],
            })
        return obs, reward, terminated, truncated, info
