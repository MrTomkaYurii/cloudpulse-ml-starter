"""Lecture 09 Live Demo: Native TreeSHAP Local Accuracy & OWASP PII/Injection Guardrail."""
import re, numpy as np, lightgbm as lgb
from bikepulse.data import generate_bikepulse_trips

def sanitize(text: str) -> str:
    if re.search(r"ignore\s+(all\s+)?previous\s+instructions", text, re.I):
        raise ValueError("OWASP Prompt Injection Blocked!")
    return re.sub(r"[\w.-]+@[\w.-]+\.\w+", "[REDACTED_EMAIL]", text)

def main() -> None:
    df = generate_bikepulse_trips(n_rows=3000, seed=42, inject_defects=False)
    feats = ["station_id", "is_hub", "distance_km", "hour", "is_weekend", "temp_c"]
    m = lgb.LGBMRegressor(n_estimators=60, random_state=42, verbose=-1).fit(df[feats], df["duration_min"])
    x0 = df[feats].iloc[:1]
    contrib = m.predict(x0, pred_contrib=True)[0]
    y_hat = float(m.predict(x0)[0])
    err = abs(float(contrib.sum()) - y_hat)
    print(f"TreeSHAP Local Accuracy Error={err:.2e} | base={contrib[-1]:.3f} | pred={y_hat:.3f}")
    print("PII Redacted:", sanitize("Contact rider@chnu.edu.ua about ETA spike"))

if __name__ == "__main__":
    main()
