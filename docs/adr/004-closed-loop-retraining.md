# ADR-004: Closed-Loop Auto-Retraining із Hysteresis та Cooldown
- **Контекст:** KS-test на $N=100,000$ дає $p=0$ навіть на мікроскопічних зсувах, що спричиняє alert fatigue і марні витрати на перенавчання.
- **Рішення:** Використовувати комбінацію `PSI >= 0.10` (мін. 2 ознаки) + `Domain Classifier AUC >= 0.62` + `24h Cooldown` + `4-Gate Statistical Promotion Gate`.
- **Наслідки:** Система самостійно адаптується до реального дрейфу без хибних спрацювань.
