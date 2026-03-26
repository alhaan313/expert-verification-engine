"""
Live Interview RL Environment.

Unlike the core environment which evaluates static profiles,
this environment processes interviews in real-time — the agent
observes multi-modal signals timestep by timestep and must decide:

  - CONTINUE: keep watching, gather more evidence
  - FLAG: raise a fraud alert (can be done mid-interview)
  - CLEAR: mark as legitimate

The agent learns WHEN to make a call — too early and you lack evidence,
too late and you've wasted interviewer time.

This is a fundamentally different RL problem from the core module:
the state evolves over time within a single episode, and the agent
must balance confidence vs. speed.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import List, Optional

from bonus.src.interview_simulator import LiveInterview, generate_interview_dataset
from bonus.src.multimodal_features import extract_interview_state, STATE_DIM

# actions
CONTINUE = 0
FLAG = 1
CLEAR = 2

# reward structure — similar philosophy to core but adapted for live setting
REWARDS = {
    "correct_flag": 15.0,        # catching fraud is critical
    "correct_clear": 5.0,        # correctly clearing a legit candidate
    "false_flag": -10.0,         # wrongly accusing someone in a live interview is bad
    "false_clear": -20.0,        # letting a fraud through after seeing live signals = worst
    "continue_cost": -0.3,       # small cost per step to encourage timely decisions
    "early_correct_flag": 5.0,   # bonus for catching fraud early (saves time)
    "late_penalty": -2.0,        # extra penalty for waiting too long before deciding
}


class LiveInterviewEnv(gym.Env):
    """
    Each episode = one live video interview (8 question rounds).

    The agent observes multi-modal features at each timestep
    and decides CONTINUE / FLAG / CLEAR.

    State: 66-dim vector (visual + audio + screen + cross-modal + temporal + progress)
    Actions: 3 (CONTINUE, FLAG, CLEAR)
    """
    metadata = {"render_modes": ["human"]}

    def __init__(self, interviews=None, render_mode=None):
        super().__init__()
        self.interviews = interviews or generate_interview_dataset(n_interviews=200)
        self.render_mode = render_mode

        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(STATE_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(3)

        self._interview = None
        self._current_step = 0
        self._idx = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._interview = self.interviews[self._idx % len(self.interviews)]
        self._idx += 1
        self._current_step = 0

        obs = extract_interview_state(self._interview, self._current_step)
        return obs, {
            "interview_id": self._interview.interview_id,
            "step": self._current_step,
        }

    def step(self, action):
        assert self._interview is not None, "call reset() first"

        is_fraud = self._interview.is_fraudulent
        terminated = False
        truncated = False
        n_steps = len(self._interview.timesteps)
        progress = self._current_step / max(n_steps - 1, 1)

        if action == CONTINUE:
            reward = REWARDS["continue_cost"]
            self._current_step += 1

            # forced decision at end of interview
            if self._current_step >= n_steps:
                truncated = True
                reward += REWARDS["late_penalty"]

        elif action == FLAG:
            terminated = True
            if is_fraud:
                reward = REWARDS["correct_flag"]
                # bonus for early detection
                if progress < 0.5:
                    reward += REWARDS["early_correct_flag"]
            else:
                reward = REWARDS["false_flag"]

        elif action == CLEAR:
            terminated = True
            if not is_fraud:
                reward = REWARDS["correct_clear"]
            else:
                reward = REWARDS["false_clear"]

        else:
            raise ValueError(f"invalid action: {action}")

        # get observation for next state (or current if terminated)
        step_for_obs = min(self._current_step, n_steps - 1)
        obs = extract_interview_state(self._interview, step_for_obs)

        info = {
            "interview_id": self._interview.interview_id,
            "is_fraudulent": is_fraud,
            "step": self._current_step,
            "progress": progress,
            "action_taken": ["CONTINUE", "FLAG", "CLEAR"][action],
        }

        if self.render_mode == "human" and (terminated or truncated):
            verdict = "FLAG" if action == FLAG else "CLEAR"
            actual = "FRAUD" if is_fraud else "LEGIT"
            mark = "Y" if (action == FLAG) == is_fraud else "X"
            print(f"  [{mark}] {self._interview.interview_id}: "
                  f"{verdict} at step {self._current_step}/{n_steps} (actual={actual})")

        return obs, reward, terminated, truncated, info


class LiveInterviewEvalEnv(LiveInterviewEnv):
    """Evaluation variant that tracks detailed results."""

    def __init__(self, interviews, **kwargs):
        super().__init__(interviews=interviews, **kwargs)
        self.results = []

    def reset(self, **kwargs):
        self.results = []
        return super().reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        if terminated or truncated:
            self.results.append({
                "interview_id": info["interview_id"],
                "is_fraudulent": info["is_fraudulent"],
                "action": action,
                "predicted_fraud": action == FLAG,
                "correct": (action == FLAG) == info["is_fraudulent"],
                "decision_step": info["step"],
                "progress": info["progress"],
                "reward": reward,
            })
        return obs, reward, terminated, truncated, info
