"""Lecture 04 Live Demo: 4-Gate Promotion Gate catching Simpson's Paradox."""
import numpy as np

def main() -> None:
    rng = np.random.default_rng(42)
    e_champ = np.abs(rng.normal(0, 3.0, 1000))
    e_chall = np.abs(rng.normal(0, 2.7, 1000))
    idx = rng.integers(0, 1000, size=(1000, 1000))
    deltas = e_champ[idx].mean(axis=1) - e_chall[idx].mean(axis=1)
    p_val = float(np.mean(deltas <= 0))
    print(f"Champ MAE={e_champ.mean():.3f} | Chall MAE={e_chall.mean():.3f} | Paired Bootstrap p={p_val:.4f}")

if __name__ == "__main__":
    main()
