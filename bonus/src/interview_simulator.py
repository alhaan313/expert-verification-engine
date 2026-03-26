"""
Multi-Modal Signal Simulator — generates synthetic live interview data.

Simulates the three streams we'd capture in a real video interview:
  1. Visual signals (eye gaze, facial micro-expressions)
  2. Audio signals (response latency, voice confidence metrics)
  3. Screen signals (tab switches, copy-paste events, typing patterns)

Each interview is a sequence of question-answer rounds where these
signals are captured at each timestep.
"""

import numpy as np
import random
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class VisualFrame:
    """Simulated per-timestep visual features from face/eye tracking."""
    timestamp: float
    gaze_on_camera: float           # 0-1, how much they're looking at camera
    gaze_off_screen_ratio: float    # 0-1, frequency of looking away (reading?)
    blink_rate: float               # blinks/min normalized
    micro_expression_stress: float  # 0-1, stress/anxiety micro-expressions
    head_movement_variance: float   # how jittery they are


@dataclass
class AudioFrame:
    """Simulated per-timestep audio features."""
    timestamp: float
    response_latency_ms: float      # time after question before speaking
    speech_rate_wpm: float          # words per minute
    filler_word_ratio: float        # um, uh, like — normalized
    confidence_score: float         # pitch stability, volume consistency
    silence_ratio: float            # proportion of silence in response
    vocal_stress_indicator: float   # voice tremor / pitch spikes


@dataclass
class ScreenFrame:
    """Simulated per-timestep screen capture features."""
    timestamp: float
    tab_switches: int               # number of tab switches during response
    copy_paste_events: int          # ctrl+c/v events detected
    typing_burst_detected: bool     # sudden typing burst (pasting into notes?)
    screen_share_anomaly: bool      # shared screen doesn't match expected app
    mouse_movement_entropy: float   # random mouse = reading; focused = thinking


@dataclass
class InterviewTimestep:
    """One question-answer round in the interview."""
    question_id: int
    question_topic: str
    visual: VisualFrame
    audio: AudioFrame
    screen: ScreenFrame


@dataclass
class LiveInterview:
    """Full simulated interview with multi-modal signals."""
    interview_id: str
    is_fraudulent: bool
    candidate_name: str
    claimed_expertise: str
    timesteps: List[InterviewTimestep]
    overall_fraud_score: float = 0.0  # ground truth


# topic pools for questions
INTERVIEW_TOPICS = [
    "system_design", "algorithms", "domain_specific",
    "debugging", "architecture", "tooling",
    "past_experience", "edge_cases"
]


def _generate_legit_timestep(qid: int, topic: str, t: float) -> InterviewTimestep:
    """
    Legit candidate behavior:
    - looks at camera naturally, occasional glances away (thinking)
    - moderate response latency (they think before answering)
    - natural speech patterns with some fillers
    - no tab switching or copy/paste
    - confident on their strong topics, less on others
    """
    strong_topic = random.random() > 0.3  # most questions are in their area

    return InterviewTimestep(
        question_id=qid,
        question_topic=topic,
        visual=VisualFrame(
            timestamp=t,
            gaze_on_camera=random.uniform(0.65, 0.90),
            gaze_off_screen_ratio=random.uniform(0.05, 0.20),  # thinking, not reading
            blink_rate=random.uniform(0.3, 0.6),  # normal range
            micro_expression_stress=random.uniform(0.05, 0.25),
            head_movement_variance=random.uniform(0.1, 0.3),
        ),
        audio=AudioFrame(
            timestamp=t,
            response_latency_ms=random.uniform(800, 3000),  # thinks before speaking
            speech_rate_wpm=random.uniform(120, 170),
            filler_word_ratio=random.uniform(0.02, 0.08),  # some fillers are natural
            confidence_score=random.uniform(0.7, 0.95) if strong_topic else random.uniform(0.4, 0.65),
            silence_ratio=random.uniform(0.05, 0.15),
            vocal_stress_indicator=random.uniform(0.05, 0.2),
        ),
        screen=ScreenFrame(
            timestamp=t,
            tab_switches=0,
            copy_paste_events=0,
            typing_burst_detected=False,
            screen_share_anomaly=False,
            mouse_movement_entropy=random.uniform(0.1, 0.3),
        ),
    )


def _generate_fraud_timestep(qid: int, topic: str, t: float) -> InterviewTimestep:
    """
    Fraudulent candidate behavior — the "ChatGPT in another tab" pattern:
    - eyes frequently dart off-screen (reading from AI output)
    - long response latency on hard questions (typing into ChatGPT, waiting)
    - unnaturally smooth speech (reading prepared/AI text)
    - tab switches and copy-paste events
    - suspiciously consistent confidence across ALL topics
    """
    # some questions they try harder to cheat on
    cheating_hard = random.random() > 0.4

    return InterviewTimestep(
        question_id=qid,
        question_topic=topic,
        visual=VisualFrame(
            timestamp=t,
            gaze_on_camera=random.uniform(0.25, 0.55) if cheating_hard else random.uniform(0.50, 0.70),
            gaze_off_screen_ratio=random.uniform(0.35, 0.70) if cheating_hard else random.uniform(0.15, 0.35),
            blink_rate=random.uniform(0.15, 0.35),  # lower blink = focused reading
            micro_expression_stress=random.uniform(0.35, 0.75),  # stressed about getting caught
            head_movement_variance=random.uniform(0.3, 0.7),  # jittery, looking around
        ),
        audio=AudioFrame(
            timestamp=t,
            response_latency_ms=random.uniform(4000, 12000) if cheating_hard else random.uniform(2000, 5000),
            speech_rate_wpm=random.uniform(90, 130),  # slower, reading
            filler_word_ratio=random.uniform(0.0, 0.02),  # too smooth — reading AI output
            confidence_score=random.uniform(0.55, 0.75),  # flat confidence, not domain-varying
            silence_ratio=random.uniform(0.20, 0.45),  # long pauses while reading
            vocal_stress_indicator=random.uniform(0.3, 0.6),
        ),
        screen=ScreenFrame(
            timestamp=t,
            tab_switches=random.randint(1, 4) if cheating_hard else random.randint(0, 1),
            copy_paste_events=random.randint(1, 3) if cheating_hard else 0,
            typing_burst_detected=cheating_hard and random.random() > 0.3,
            screen_share_anomaly=random.random() > 0.7,
            mouse_movement_entropy=random.uniform(0.5, 0.9),  # erratic, reading around
        ),
    )


def generate_interview(interview_id: str, is_fraud: bool) -> LiveInterview:
    """Generates a single simulated interview with 8 question rounds."""
    n_questions = 8
    topics = random.sample(INTERVIEW_TOPICS, k=n_questions)

    timesteps = []
    for i, topic in enumerate(topics):
        t = float(i * 300)  # 5-minute intervals
        if is_fraud:
            ts = _generate_fraud_timestep(i, topic, t)
        else:
            ts = _generate_legit_timestep(i, topic, t)
        timesteps.append(ts)

    expertise_options = ["ML Engineering", "Backend Systems", "DevOps", "Data Engineering"]

    return LiveInterview(
        interview_id=interview_id,
        is_fraudulent=is_fraud,
        candidate_name=f"candidate_{interview_id}",
        claimed_expertise=random.choice(expertise_options),
        timesteps=timesteps,
        overall_fraud_score=1.0 if is_fraud else 0.0,
    )


def generate_interview_dataset(
    n_interviews: int = 200,
    fraud_ratio: float = 0.35,
    seed: int = 42,
) -> List[LiveInterview]:
    """Generates a mixed dataset of legit and fraudulent interviews."""
    random.seed(seed)
    np.random.seed(seed)

    n_fraud = int(n_interviews * fraud_ratio)
    n_legit = n_interviews - n_fraud

    interviews = []
    for i in range(n_legit):
        interviews.append(generate_interview(f"legit_{i:04d}", is_fraud=False))
    for i in range(n_fraud):
        interviews.append(generate_interview(f"fraud_{i:04d}", is_fraud=True))

    random.shuffle(interviews)
    return interviews
