"""
Knowledge Integrity & Expert Verification Engine
=================================================

Run the core profile-based fraud detector:
    python main.py core

Run the bonus multi-modal live interview evaluator:
    python main.py bonus

Run both sequentially:
    python main.py all
"""

import sys


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        print("Usage: python main.py [core|bonus|all]")
        sys.exit(1)

    mode = sys.argv[1].lower()

    if mode in ("core", "all"):
        print("\n" + "=" * 65)
        print("  PART 2: Core Expert Verification Engine (Profile-Based DQN)")
        print("=" * 65 + "\n")
        from core.main import train as train_core
        train_core()

    if mode in ("bonus", "all"):
        print("\n" + "=" * 65)
        print("  BONUS: Multi-Modal Live Interview Fraud Evaluator")
        print("=" * 65 + "\n")
        from bonus.main import train as train_bonus
        train_bonus()

    if mode not in ("core", "bonus", "all"):
        print(f"Unknown mode: {mode}")
        print("Usage: python main.py [core|bonus|all]")
        sys.exit(1)


if __name__ == "__main__":
    main()
