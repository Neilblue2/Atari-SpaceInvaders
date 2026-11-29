"""Evaluate a uniformly random policy over complete games."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
import torch
from scripts.evaluation import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=30000)
    parser.add_argument("--output", type=Path, default=Path("runs/experiments/random.json"))
    args = parser.parse_args()
    results = evaluate(None, torch.device("cpu"), args.seed, args.episodes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"seed": args.seed, "episodes": [asdict(x) for x in results]}, indent=2), encoding="utf-8")
    print(f"Random mean score: {np.mean([x.score for x in results]):.1f}; saved {args.output}")


if __name__ == "__main__":
    main()
