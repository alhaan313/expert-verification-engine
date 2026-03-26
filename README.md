# Expert Verification Engine

PoC for detecting "expertise fraud" — people who use ChatGPT to fake their professional expertise during screening.

## Project Structure

```
pronexus/
├── strategy_memo.md              # Part 1: Strategy memo / thesis
├── main.py                       # Launcher — run core, bonus, or both
├── requirements.txt
│
├── core/                         # Part 2: Profile-Based Fraud Detection
│   ├── main.py                   # Train + evaluate the DQN agent
│   ├── src/
│   │   ├── data_generator.py     # Synthetic candidate profiles
│   │   ├── features.py           # Feature extraction (3 progressive levels)
│   │   ├── environment.py        # Gym-compatible RL environment
│   │   └── agent.py              # DQN agent from scratch (PyTorch)
│   └── results/
│       ├── model.pt
│       └── training_metrics.png
│
├── bonus/                        # Bonus: Multi-Modal Live Interview Evaluator
│   ├── main.py                   # Train + evaluate + signal analysis
│   ├── src/
│   │   ├── interview_simulator.py    # Synthetic live interview data generator
│   │   ├── multimodal_features.py    # Visual/audio/screen/cross-modal features
│   │   ├── live_environment.py       # Temporal RL environment
│   │   └── live_agent.py            # Multi-modal DQN with modality encoders
│   └── results/
│       ├── live_model.pt
│       └── live_training_metrics.png
│
└── results/                      # Legacy results (from initial development)
    ├── model.pt
    └── training_metrics.png
```

## How to Run

```bash
pip install -r requirements.txt

# Run the core profile-based detector
python main.py core

# Run the bonus live interview evaluator
python main.py bonus

# Run both
python main.py all
```

---

## Part 2: Core Profile-Based Fraud Detection

Uses a DQN (Deep Q-Network) agent that evaluates candidate profiles and decides whether to **PASS**, **FLAG** as fraud, or **INVESTIGATE** further.

### The Three Signals

1. **Profile Velocity** — how fast did they add skills? Real growth is gradual. Adding 8 skills from a new domain overnight is a red flag.
2. **Answer Specificity** — real experts mention specific tool versions, share war stories, talk about bugs they hit. ChatGPT answers are correct but sound like documentation.
3. **Cross-Reference Consistency** — does their GitHub / StackOverflow / endorsement history actually match what they claim?

### Why DQN

- Action space is small (3 actions) — DQN handles this well
- Experience replay = data efficient (important when labeled fraud cases are scarce)
- Q-values are inspectable — explainability matters for a product used with clients
- Asymmetric rewards — letting fraud through costs more than a false flag

---

## Bonus: Multi-Modal Live Interview Evaluator

Extends the core system to detect fraud **during live video interviews** by processing three signal streams in real-time.

### The Cues

| Modality | Signals | Why It Matters |
|----------|---------|----------------|
| **Visual** | Eye gaze direction, off-screen ratio, blink rate, micro-expression stress, head jitter | Fraudsters look off-screen to read AI output; show elevated stress |
| **Audio** | Response latency, speech rate, filler words, confidence, silence ratio, vocal stress | Long latency = typing into ChatGPT; too-smooth speech = reading prepared text |
| **Screen** | Tab switches, copy-paste events, typing bursts, screen anomalies, mouse entropy | Tab switches during verbal answers are extremely suspicious |

### Cross-Modal Correlations (Where The Real Signal Is)

Individual modalities are noisy. The power comes from **combining** signals:
- Eyes off-screen **+** long response latency = reading from AI
- High confidence **+** zero filler words = reciting, not thinking
- Facial stress **+** confident voice = forced performance

### Architecture

- **Modality-specific encoders**: Visual, audio, and screen features are processed by separate neural network branches before fusion — this helps the model learn modality-specific patterns
- **Temporal features**: Sliding window aggregation + trend detection. Fraud behavior escalates as questions get harder
- **Double DQN**: Uses q-net for action selection and target-net for value estimation — more stable training
- **Temporal decision making**: Agent decides *when* to act. Early correct flags earn a bonus; running out of time is penalized

### RL Training for Real-Time Detection

The agent observes signals at each question round and chooses:
- **CONTINUE** — keep watching, gather more evidence (small cost per step)
- **FLAG** — raise fraud alert mid-interview (bonus for catching early)
- **CLEAR** — mark as legitimate

The reward structure teaches the agent to balance **conviction vs. speed** — deciding too early risks false flags, deciding too late wastes interviewer time and lets fraud persist.

---

## Design Choices

- **DQN from scratch** rather than stable-baselines3 — demonstrates understanding of the algorithm
- **Asymmetric rewards** — false negatives always cost more than false positives (a fraud on a client call destroys trust)
- **Progressive features** (core) — investigation reveals deeper signals at each level, at a cost. Agent learns when extra effort is worthwhile
- **Modality ablation** (bonus) — the system can quantify which signal stream is most important, providing transparency
- **Cross-modal features** (bonus) — explicitly model the correlations between modalities, since combined signals are far more predictive than any single stream

## Production Evolution

- Replace synthetic data with real webcam/microphone/screen capture pipelines
- Use MediaPipe or OpenFace for gaze + facial landmark extraction
- Use Whisper for real-time speech-to-text + latency measurement
- Plug screen capture API for tab-switch detection
- Deploy as a real-time scoring service alongside the interview platform
- Continuous learning loop as new fraud patterns emerge
