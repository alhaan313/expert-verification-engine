"""
Bonus: Multi-Modal Live Interview Fraud Evaluator

Trains a DQN agent to detect fraud during live video interviews
by processing visual (eye tracking), audio (latency, confidence),
and screen (tab switches, copy-paste) signals in real-time.

Run with: python -m bonus.main
Results go into bonus/results/ folder.
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import deque

from bonus.src.interview_simulator import generate_interview_dataset
from bonus.src.live_environment import (
    LiveInterviewEnv, LiveInterviewEvalEnv,
    CONTINUE, FLAG, CLEAR,
)
from bonus.src.live_agent import LiveDQNAgent
from bonus.src.multimodal_features import STATE_DIM, extract_interview_state


def train(n_episodes=2000, eval_every=200, print_every=100, seed=42):
    print("=" * 65)
    print("BONUS: Multi-Modal Live Interview Fraud Evaluator")
    print("Training DQN Agent on Simulated Video Interviews")
    print("=" * 65)

    train_data = generate_interview_dataset(n_interviews=300, fraud_ratio=0.35, seed=seed)
    eval_data = generate_interview_dataset(n_interviews=100, fraud_ratio=0.35, seed=seed + 1)

    print(f"\nDataset: {len(train_data)} train / {len(eval_data)} eval interviews")
    print(f"Fraud ratio: ~35%")
    print(f"State dimension: {STATE_DIM} (visual + audio + screen + cross-modal + temporal)")
    print(f"Actions: CONTINUE (keep watching), FLAG (fraud alert), CLEAR (pass)")

    env = LiveInterviewEnv(interviews=train_data)
    agent = LiveDQNAgent(
        state_dim=STATE_DIM,
        action_dim=3,
        hidden=128,
        lr=5e-4,
        gamma=0.97,
        eps_start=1.0,
        eps_end=0.05,
        eps_decay=0.997,
        batch_size=64,
        target_update_freq=15,
    )

    ep_rewards = []
    eval_accs = []
    eval_eps = []
    rolling = deque(maxlen=100)
    action_counts = {CONTINUE: 0, FLAG: 0, CLEAR: 0}
    decision_steps = []  # track when agent makes decisions

    print(f"\nTraining for {n_episodes} episodes...\n" + "-" * 65)

    for ep in range(n_episodes):
        state, info = env.reset()
        total_reward = 0
        done = False
        ep_steps = 0

        while not done:
            action = agent.select_action(state, training=True)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            # if interview ended without decision, force one
            if truncated and not terminated:
                qv = agent.get_q_values(next_state)
                final = CLEAR if qv[CLEAR] > qv[FLAG] else FLAG
                _, extra_r, _, _, _ = env.step(final)
                reward += extra_r
                done = True

            agent.store(state, action, reward, next_state, done)
            agent.train_step()

            total_reward += reward
            action_counts[action] = action_counts.get(action, 0) + 1
            state = next_state
            ep_steps += 1

        agent.decay_epsilon()
        ep_rewards.append(total_reward)
        rolling.append(total_reward)
        decision_steps.append(ep_steps)

        if (ep + 1) % print_every == 0:
            avg_steps = np.mean(decision_steps[-print_every:])
            print(
                f"Ep {ep+1:5d} | reward: {np.mean(rolling):7.2f} | "
                f"eps: {agent.epsilon:.3f} | "
                f"avg_steps: {avg_steps:.1f} | "
                f"C:{action_counts[CONTINUE]} F:{action_counts[FLAG]} L:{action_counts[CLEAR]}"
            )
            action_counts = {CONTINUE: 0, FLAG: 0, CLEAR: 0}

        if (ep + 1) % eval_every == 0:
            acc = evaluate(agent, eval_data, verbose=False)
            eval_accs.append(acc)
            eval_eps.append(ep + 1)
            print(f"  -> eval acc: {acc:.1%}")

    print("-" * 65 + "\nDone.\n")

    results_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(results_dir, exist_ok=True)
    model_path = os.path.join(results_dir, "live_model.pt")
    agent.save(model_path)
    print(f"Model saved to {model_path}")

    # final evaluation
    print("\n" + "=" * 65)
    print("FINAL EVALUATION — LIVE INTERVIEW FRAUD DETECTION")
    print("=" * 65)
    evaluate(agent, eval_data, verbose=True)

    # detailed analysis
    print("\n" + "=" * 65)
    print("SIGNAL ANALYSIS — WHAT MATTERS MOST")
    print("=" * 65)
    analyze_signals(agent, eval_data)

    plot_path = os.path.join(results_dir, "live_training_metrics.png")
    plot_metrics(ep_rewards, eval_accs, eval_eps, agent.losses, decision_steps, plot_path)
    print(f"\nPlots saved to {plot_path}")

    return agent


def evaluate(agent, interviews, verbose=True):
    """Evaluate agent on interview dataset."""
    env = LiveInterviewEvalEnv(interviews=interviews)

    tp = fp = tn = fn = 0
    total_steps = 0
    early_catches = 0

    for interview in interviews:
        state, _ = env.reset()
        done = False

        while not done:
            action = agent.select_action(state, training=False)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            if truncated and not terminated:
                qv = agent.get_q_values(next_state)
                final = CLEAR if qv[CLEAR] > qv[FLAG] else FLAG
                env.step(final)
                done = True

            state = next_state

        if env.results:
            r = env.results[-1]
            fraud = r["is_fraudulent"]
            flagged = r["predicted_fraud"]

            if fraud and flagged:
                tp += 1
                if r["progress"] < 0.5:
                    early_catches += 1
            elif not fraud and flagged:
                fp += 1
            elif not fraud and not flagged:
                tn += 1
            else:
                fn += 1

            total_steps += r["decision_step"]

    total = tp + fp + tn + fn
    acc = (tp + tn) / max(total, 1)

    if verbose and total > 0:
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-8)
        avg_steps = total_steps / max(total, 1)

        print(f"\n{total} interviews evaluated:")
        print(f"  Accuracy:     {acc:.1%}")
        print(f"  Precision:    {prec:.1%}")
        print(f"  Recall:       {rec:.1%}")
        print(f"  F1:           {f1:.3f}")
        print(f"\n  Confusion Matrix:")
        print(f"                   Pred CLEAR  Pred FLAG")
        print(f"    Actual Legit:  {tn:>10d}  {fp:>9d}")
        print(f"    Actual Fraud:  {fn:>10d}  {tp:>9d}")
        print(f"\n  Avg decision step: {avg_steps:.1f} / 8 questions")
        print(f"  Early catches (before step 4): {early_catches}/{tp + fn} frauds")

        # q-value analysis
        print(f"\n  Q-value samples:")
        print(f"  {'ID':<14s} {'Actual':<7s} {'Q(CONT)':>8s} {'Q(FLAG)':>8s} {'Q(CLR)':>8s} {'Decision'}")
        print(f"  {'-'*60}")
        for interview in interviews[:10]:
            state = extract_interview_state(interview, current_step=3)  # mid-interview
            qv = agent.get_q_values(state)
            dec = ["CONT", "FLAG", "CLEAR"][np.argmax(qv)]
            actual = "FRAUD" if interview.is_fraudulent else "LEGIT"
            print(f"  {interview.interview_id:<14s} {actual:<7s} "
                  f"{qv[0]:>8.2f} {qv[1]:>8.2f} {qv[2]:>8.2f} {dec}")

    return acc


def analyze_signals(agent, interviews):
    """
    Analyze which modality contributes most to fraud detection.

    We do this by zeroing out each modality group and seeing how
    much the Q-values change — a form of ablation analysis.
    """
    print("\n  Modality Ablation Analysis:")
    print("  (how much each signal stream contributes to detection)\n")

    modality_ranges = {
        "Visual (eye/face)": (0, 5),
        "Audio (voice/latency)": (5, 11),
        "Screen (tabs/paste)": (11, 16),
        "Cross-modal corr.": (16, 20),
    }

    fraud_interviews = [iv for iv in interviews if iv.is_fraudulent][:20]

    for name, (start, end) in modality_ranges.items():
        q_diff_total = 0
        n = 0

        for interview in fraud_interviews:
            for step in range(min(5, len(interview.timesteps))):
                state = extract_interview_state(interview, step)
                base_q = agent.get_q_values(state)

                # zero out this modality
                ablated = state.copy()
                ablated[start:end] = 0.0
                ablated_q = agent.get_q_values(ablated)

                # how much did Q(FLAG) drop?
                q_diff_total += base_q[FLAG] - ablated_q[FLAG]
                n += 1

        avg_impact = q_diff_total / max(n, 1)
        bar_len = int(abs(avg_impact) * 20)
        bar = "#" * bar_len
        print(f"  {name:<22s}  impact: {avg_impact:>+6.3f}  {bar}")

    print()


def plot_metrics(rewards, eval_accs, eval_eps, losses, decision_steps, save_path):
    """Training visualizations for the live evaluator."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("Multi-Modal Live Interview Fraud Detection — Training",
                 fontsize=14, fontweight="bold")

    # reward curve
    ax = axes[0, 0]
    ax.plot(rewards, alpha=0.3, color="steelblue")
    w = min(50, len(rewards) // 5 + 1)
    if len(rewards) >= w:
        smoothed = np.convolve(rewards, np.ones(w)/w, mode="valid")
        ax.plot(range(w-1, len(rewards)), smoothed, color="darkblue", lw=2, label=f"avg ({w})")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Reward")
    ax.set_title("Episode Rewards")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # eval accuracy
    ax = axes[0, 1]
    if eval_accs:
        ax.plot(eval_eps, eval_accs, "o-", color="green", lw=2, ms=6)
        ax.axhline(y=0.65, color="red", ls="--", alpha=0.5, label="random baseline")
        ax.set_ylim(0, 1.05)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Accuracy")
    ax.set_title("Eval Accuracy")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # loss
    ax = axes[0, 2]
    if losses:
        ax.plot(losses, alpha=0.3, color="coral")
        w2 = min(100, len(losses) // 5 + 1)
        if len(losses) >= w2:
            sl = np.convolve(losses, np.ones(w2)/w2, mode="valid")
            ax.plot(range(w2-1, len(losses)), sl, color="red", lw=2)
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.set_title("Training Loss")
    ax.grid(True, alpha=0.3)

    # decision timing
    ax = axes[1, 0]
    if decision_steps:
        ax.plot(decision_steps, alpha=0.3, color="teal")
        w3 = min(50, len(decision_steps) // 5 + 1)
        if len(decision_steps) >= w3:
            sm = np.convolve(decision_steps, np.ones(w3)/w3, mode="valid")
            ax.plot(range(w3-1, len(decision_steps)), sm, color="darkcyan", lw=2)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Steps to Decision")
    ax.set_title("Decision Timing (lower = faster)")
    ax.grid(True, alpha=0.3)

    # reward distribution
    ax = axes[1, 1]
    if len(rewards) > 50:
        recent = rewards[-200:]
        ax.hist(recent, bins=20, color="mediumpurple", edgecolor="black", alpha=0.7)
        ax.axvline(x=np.mean(recent), color="darkviolet", ls="--", lw=2,
                   label=f"mean: {np.mean(recent):.1f}")
    ax.set_xlabel("Reward")
    ax.set_ylabel("Count")
    ax.set_title("Reward Distribution (last 200)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # decision step distribution
    ax = axes[1, 2]
    if decision_steps:
        recent_steps = decision_steps[-200:]
        ax.hist(recent_steps, bins=range(1, 12), color="salmon", edgecolor="black", alpha=0.7)
        ax.set_xlabel("Decision Step")
        ax.set_ylabel("Count")
        ax.set_title("When Agent Decides (last 200)")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    train()
