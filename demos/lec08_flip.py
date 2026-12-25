"""Дві ознаки окремо не змінилися, а їхній зв'язок перевернувся. Чи помітять це PSI і суддя?"""

import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from bikepulse.monitoring.drift import psi

rng = np.random.default_rng(7)
N = 2000
ref = rng.multivariate_normal([0, 0], [[1, 0.85], [0.85, 1]], N)
cur = rng.multivariate_normal([0, 0], [[1, -0.85], [-0.85, 1]], N)
X, z = np.vstack([ref, cur]), np.repeat([0, 1], N)
model = lgb.LGBMClassifier(n_estimators=40, max_depth=4, verbose=-1, random_state=7)
prob = cross_val_predict(model, X, z, cv=StratifiedKFold(5, shuffle=True, random_state=7), method="predict_proba")[:, 1]
print(f"PSI першої ознаки {psi(ref[:, 0], cur[:, 0]):.4f}, другої {psi(ref[:, 1], cur[:, 1]):.4f}")
print(f"AUC судді {roc_auc_score(z, prob):.3f}")
