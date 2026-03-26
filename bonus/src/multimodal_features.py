"""
Multi-Modal Feature Extraction for Live Interviews.

Extracts features from visual, audio, and screen streams at each timestep,
then aggregates them into a fixed-size state vector for the RL agent.

The key insight: single signals are noisy. The power comes from
*correlating* signals across modalities. Someone who looks away AND
has long latency AND shows tab switches is much more suspicious than
any one of those alone.
"""

import numpy as np
from typing import List
from bonus.src.interview_simulator import LiveInterview, InterviewTimestep


def extract_visual_features(timestep: InterviewTimestep) -> np.ndarray:
    """
    Extract 5 features from the visual stream.

    Key signals:
    - gaze_on_camera: legit candidates maintain ~70-90% eye contact
    - gaze_off_screen: looking off-screen = reading from another source
    - blink_rate: very low blink rate = focused reading, not natural conversation
    - stress: micro-expression stress correlates with deception
    - jitter: head movement variance indicates nervousness
    """
    v = timestep.visual
    return np.array([
        v.gaze_on_camera,
        v.gaze_off_screen_ratio,
        v.blink_rate,
        v.micro_expression_stress,
        v.head_movement_variance,
    ], dtype=np.float32)


def extract_audio_features(timestep: InterviewTimestep) -> np.ndarray:
    """
    Extract 6 features from the audio stream.

    The most revealing signal here is the *combination* of:
    - high response latency (waiting for ChatGPT to respond)
    - low filler word ratio (reading prepared text, not thinking aloud)
    - flat confidence across all topics (real experts are uneven)

    Real people say "um" and "let me think about that".
    People reading AI output sound suspiciously polished.
    """
    a = timestep.audio
    # normalize latency: 0-2s is normal, 10s+ is very suspicious
    latency_norm = float(np.clip(a.response_latency_ms / 12000.0, 0, 1))
    speech_rate_norm = float(np.clip(a.speech_rate_wpm / 200.0, 0, 1))

    return np.array([
        latency_norm,
        speech_rate_norm,
        a.filler_word_ratio,
        a.confidence_score,
        a.silence_ratio,
        a.vocal_stress_indicator,
    ], dtype=np.float32)


def extract_screen_features(timestep: InterviewTimestep) -> np.ndarray:
    """
    Extract 5 features from the screen stream.

    Tab switches during an answer are a very strong signal —
    no legitimate reason to switch tabs while answering a verbal question.
    Copy-paste events are even worse.
    """
    s = timestep.screen
    return np.array([
        float(np.clip(s.tab_switches / 4.0, 0, 1)),
        float(np.clip(s.copy_paste_events / 3.0, 0, 1)),
        float(s.typing_burst_detected),
        float(s.screen_share_anomaly),
        s.mouse_movement_entropy,
    ], dtype=np.float32)


def extract_cross_modal_features(timestep: InterviewTimestep) -> np.ndarray:
    """
    Cross-modal correlation features — this is where the real signal lives.

    Individual modalities are noisy. But when multiple modalities
    align (eyes off-screen + long latency + tab switch), that's much
    harder to explain away.
    """
    v = timestep.visual
    a = timestep.audio
    s = timestep.screen

    # gaze-latency correlation: looking away AND taking long = reading from AI
    gaze_latency_corr = v.gaze_off_screen_ratio * np.clip(a.response_latency_ms / 10000.0, 0, 1)

    # visual-screen correlation: eyes off screen + tab switches = strong signal
    visual_screen_corr = v.gaze_off_screen_ratio * np.clip(s.tab_switches / 3.0, 0, 1)

    # audio smoothness anomaly: very low fillers + very high confidence = reading
    too_smooth = (1 - a.filler_word_ratio * 10) * a.confidence_score  # high when unnaturally polished
    too_smooth = float(np.clip(too_smooth, 0, 1))

    # stress-behavior mismatch: high stress but confident speech = forced performance
    stress_confidence_gap = abs(v.micro_expression_stress - a.confidence_score)

    return np.array([
        float(np.clip(gaze_latency_corr, 0, 1)),
        float(np.clip(visual_screen_corr, 0, 1)),
        too_smooth,
        float(np.clip(stress_confidence_gap, 0, 1)),
    ], dtype=np.float32)


def extract_timestep_features(timestep: InterviewTimestep) -> np.ndarray:
    """
    Full feature vector for a single timestep.
    Concatenates all modality features + cross-modal correlations.

    Total: 5 (visual) + 6 (audio) + 5 (screen) + 4 (cross-modal) = 20 features
    """
    visual = extract_visual_features(timestep)
    audio = extract_audio_features(timestep)
    screen = extract_screen_features(timestep)
    cross_modal = extract_cross_modal_features(timestep)

    return np.concatenate([visual, audio, screen, cross_modal])


def extract_interview_state(
    interview: LiveInterview,
    current_step: int,
    window_size: int = 3,
) -> np.ndarray:
    """
    Builds the state vector for the RL agent at a given point in the interview.

    Uses a sliding window of recent timesteps to capture temporal patterns.
    The agent sees:
    1. Current timestep features (20 dims)
    2. Aggregated stats over the window (mean + std = 40 dims)
    3. Temporal trend features (5 dims)
    4. Progress indicator (1 dim)

    Total state dim: 20 + 40 + 5 + 1 = 66

    The temporal features are critical because fraud behavior tends to
    *escalate* — as questions get harder, the fraud signals get stronger.
    """
    n = len(interview.timesteps)
    if current_step >= n:
        current_step = n - 1

    # current timestep features
    current_features = extract_timestep_features(interview.timesteps[current_step])

    # window aggregation — mean and std over recent timesteps
    start = max(0, current_step - window_size + 1)
    window_features = np.array([
        extract_timestep_features(interview.timesteps[i])
        for i in range(start, current_step + 1)
    ])

    window_mean = np.mean(window_features, axis=0)
    window_std = np.std(window_features, axis=0) if len(window_features) > 1 else np.zeros(20)

    # temporal trends — are signals getting worse over time?
    if current_step >= 2:
        recent = window_features[-1]
        earlier = window_features[0]
        trend = recent - earlier  # positive = signal increasing

        # key trends we care about
        gaze_trend = trend[1]     # off-screen gaze increasing?
        latency_trend = trend[5]  # response latency increasing?
        tab_trend = trend[10]     # tab switches increasing?
        stress_trend = trend[3]   # stress increasing?
        smoothness_trend = trend[17]  # getting smoother (more scripted)?
    else:
        gaze_trend = latency_trend = tab_trend = stress_trend = smoothness_trend = 0.0

    trends = np.array([
        float(np.clip(gaze_trend, -1, 1)),
        float(np.clip(latency_trend, -1, 1)),
        float(np.clip(tab_trend, -1, 1)),
        float(np.clip(stress_trend, -1, 1)),
        float(np.clip(smoothness_trend, -1, 1)),
    ], dtype=np.float32)

    # progress through interview
    progress = np.array([current_step / max(n - 1, 1)], dtype=np.float32)

    return np.concatenate([current_features, window_mean, window_std, trends, progress])


# state dimension for the RL agent
STATE_DIM = 66
