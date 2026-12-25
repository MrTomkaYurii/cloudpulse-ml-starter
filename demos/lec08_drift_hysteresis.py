"""Lecture 08 Live Demo: PSI & Domain Classifier ROC-AUC on shifted weather/demand."""
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
import lightgbm as lgb

def compute_psi(ref: np.ndarray, cur: np.ndarray, n_bins: int = 10, eps: float = 1e-6) -> float:
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.clip(np.histogram(ref, bins=edges)[0] / len(ref), eps, None)
    q = np.clip(np.histogram(cur, bins=edges)[0] / len(cur), eps, None)
    return float(np.sum((q - p) * np.log(q / p)))

def main() -> None:
    rng = np.random.default_rng(42)
    x_ref = rng.normal(0, 1, size=(2000, 4))
    x_cur = rng.normal(0.55, 1.1, size=(2000, 4))
    psi0 = compute_psi(x_ref[:, 0], x_cur[:, 0])
    X = np.vstack([x_ref, x_cur])
    y = np.concatenate([np.zeros(2000), np.ones(2000)])
    xtr, xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
    auc = roc_auc_score(yte, lgb.LGBMClassifier(n_estimators=40, max_depth=4, verbose=-1).fit(xtr, ytr).predict_proba(xte)[:, 1])
    print(f"Drift Demo: PSI(feat0)={psi0:.4f} | Domain Classifier ROC-AUC={auc:.4f}")

if __name__ == "__main__":
    main()
