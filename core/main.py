"""
Main script — trains the DQN agent and evaluates it.

Run with: python -m core.main
Results go into core/results/ folder.
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import deque

from core.src.data_generator import generate_dataset
from core.src.environment import ExpertFraudEnv, ExpertFraudEvalEnv, PASS, FLAG, INVESTIGATE
from core.src.agent import DQNAgent
from core.src.features import extract_features


def train(n_episodes=1500, eval_every=100, print_every=50, seed=42):
    print("=" * 60)
    print("Knowledge Integrity & Expert Verification Engine")
    print("Training DQN Agent")
    print("=" * 60)

    # separate train and eval sets
    train_data = generate_dataset(n_candidates=300, fraud_ratio=0.35, seed=seed)
    eval_data = generate_dataset(n_candidates=100, fraud_ratio=0.35, seed=seed + 1)

    print(f"\nDataset: {len(train_data)} train / {len(eval_data)} eval")
    print(f"Fraud ratio: ~35%")

    env = ExpertFraudEnv(candidates=train_data)
    agent = DQNAgent(
        state_dim=10,
        action_dim=3,
        hidden=64,
        lr=1e-3,
        gamma=0.95,
        eps_start=1.0,
        eps_end=0.05,
        eps_decay=0.995,
        batch_size=32,
        target_update_freq=10,
    )

    # tracking
    ep_rewards = []
    eval_accs = []
    eval_eps = []
    rolling = deque(maxlen=100)
    action_counts = {PASS: 0, FLAG: 0, INVESTIGATE: 0}

    print(f"\nTraining for {n_episodes} episodes...\n" + "-" * 60)

    for ep in range(n_episodes):
        state, info = env.reset()
        total_reward = 0
        done = False

        while not done:
            action = agent.select_action(state, training=True)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            # if agent ran out of investigations, force a final decision
            if truncated and not terminated:
                qv = agent.get_q_values(next_state)
                final = 0 if qv[PASS] > qv[FLAG] else 1
                _, extra_r, _, _, _ = env.step(final)
                reward += extra_r
                done = True

            agent.store(state, action, reward, next_state, done)
            agent.train_step()

            total_reward += reward
            action_counts[action] = action_counts.get(action, 0) + 1
            state = next_state

        agent.decay_epsilon()
        ep_rewards.append(total_reward)
        rolling.append(total_reward)

        if (ep + 1) % print_every == 0:
            print(
                f"Ep {ep+1:5d} | reward: {np.mean(rolling):7.2f} | "
                f"eps: {agent.epsilon:.3f} | "
                f"P:{action_counts[PASS]} F:{action_counts[FLAG]} I:{action_counts[INVESTIGATE]}"
            )
            action_counts = {PASS: 0, FLAG: 0, INVESTIGATE: 0}

        if (ep + 1) % eval_every == 0:
            acc = evaluate(agent, eval_data, verbose=False)
            eval_accs.append(acc)
            eval_eps.append(ep + 1)
            print(f"  -> eval acc: {acc:.1%}")

    print("-" * 60 + "\nDone.\n")

    results_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(results_dir, exist_ok=True)
    model_path = os.path.join(results_dir, "model.pt")
    agent.save(model_path)
    print(f"Model saved to {model_path}")

    # final eval with full output
    print("\n" + "=" * 60)
    print("FINAL EVALUATION")
    print("=" * 60)
    evaluate(agent, eval_data, verbose=True)

    plot_path = os.path.join(results_dir, "training_metrics.png")
    plot_metrics(ep_rewards, eval_accs, eval_eps, agent.losses, plot_path)
    print(f"\nPlots saved to {plot_path}")

    return agent


def evaluate(agent, candidates, verbose=True):
    """run the agent against a candidate set and compute metrics"""
    env = ExpertFraudEvalEnv(candidates=candidates)

    tp = fp = tn = fn = 0
    total_inv = 0

    for candidate in candidates:
        state, _ = env.reset()
        done = False

        while not done:
            action = agent.select_action(state, training=False)
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            if truncated and not terminated:
                qv = agent.get_q_values(next_state)
                final = 0 if qv[PASS] > qv[FLAG] else 1
                env.step(final)
                done = True

            if action == INVESTIGATE:
                total_inv += 1
            state = next_state

        if env.results:
            r = env.results[-1]
            fraud = r["is_fraudulent"]
            flagged = r["predicted_fraud"]
            if fraud and flagged: tp += 1
            elif not fraud and flagged: fp += 1
            elif not fraud and not flagged: tn += 1
            else: fn += 1

    total = tp + fp + tn + fn
    acc = (tp + tn) / max(total, 1)

    if verbose and total > 0:
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-8)

        print(f"\n{total} candidates evaluated:")
        print(f"  Accuracy:  {acc:.1%}")
        print(f"  Precision: {prec:.1%}")
        print(f"  Recall:    {rec:.1%}")
        print(f"  F1:        {f1:.3f}")
        print(f"\n  Confusion Matrix:")
        print(f"                   Pred PASS   Pred FLAG")
        print(f"    Actual Legit:  {tn:>9d}   {fp:>9d}")
        print(f"    Actual Fraud:  {fn:>9d}   {tp:>9d}")
        print(f"\n  INVESTIGATE actions: {total_inv} total, {total_inv/max(total,1):.2f} per candidate")

        # show q-values for a few candidates so we can see what the agent is "thinking"
        print(f"\n  Q-value samples:")
        print(f"  {'ID':<14s} {'Actual':<7s} {'Q(PASS)':>8s} {'Q(FLAG)':>8s} {'Q(INV)':>8s} {'Decision'}")
        print(f"  {'-'*58}")
        for c in candidates[:10]:
            feat = extract_features(c, investigation_level=0)
            qv = agent.get_q_values(feat)
            dec = ["PASS", "FLAG", "INV"][np.argmax(qv)]
            actual = "FRAUD" if c.is_fraudulent else "LEGIT"
            print(f"  {c.id:<14s} {actual:<7s} {qv[0]:>8.2f} {qv[1]:>8.2f} {qv[2]:>8.2f} {dec}")

    return acc


def plot_metrics(rewards, eval_accs, eval_eps, losses, save_path):
    """training charts"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Expert Fraud Detection — Training", fontsize=14, fontweight="bold")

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
    ax = axes[1, 0]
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

    # reward distribution
    ax = axes[1, 1]
    if len(rewards) > 50:
        recent = rewards[-200:]
        ax.hist(recent, bins=20, color="mediumpurple", edgecolor="black", alpha=0.7)
        ax.axvline(x=np.mean(recent), color="darkviolet", ls="--", lw=2, label=f"mean: {np.mean(recent):.1f}")
    ax.set_xlabel("Reward")
    ax.set_ylabel("Count")
    ax.set_title("Reward Distribution (last 200 eps)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    train()
