"""
Synthetic generator that mimics the Kaggle 'Credit Card Fraud Detection' dataset
(mlg-ulb/creditcardfraud): 284,807 rows, 492 frauds (0.173%), columns
Time, V1..V28, Amount, Class.

Used ONLY when the real creditcard.csv is not available. If you have the real file,
put it next to the notebook as `creditcard.csv` and the notebook will use it instead.
"""
import numpy as np
import pandas as pd

N_ROWS = 284_807
N_FRAUD = 492

# Approximate std-dev of each PCA component in the real dataset
V_STD = np.array([1.96, 1.65, 1.52, 1.42, 1.38, 1.33, 1.24, 1.19, 1.10, 1.09,
                  1.02, 1.00, 1.00, 0.96, 0.92, 0.88, 0.85, 0.84, 0.81, 0.77,
                  0.73, 0.73, 0.62, 0.61, 0.52, 0.48, 0.40, 0.33])

# Approximate mean shift of fraud transactions per component (real data shows
# strong shifts in V3, V4, V7, V10, V11, V12, V14, V16, V17 ...)
FRAUD_SHIFT = np.array([-4.8, 3.6, -7.0, 4.5, -3.2, -1.4, -5.6, 0.6, -2.6, -5.6,
                        3.8, -6.3, -0.1, -6.9, -0.1, -4.1, -6.6, -2.2, 0.7, 0.4,
                        0.7, 0.0, -0.1, -0.1, 0.1, 0.0, 0.2, 0.1])


def generate(seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_legit = N_ROWS - N_FRAUD

    # ---------- Legitimate transactions ----------
    V_legit = rng.normal(0, 1, size=(n_legit, 28)) * V_STD
    # a little correlation between components so it feels like real data
    V_legit[:, 1] += -0.25 * V_legit[:, 0] * 0.5
    V_legit[:, 4] += 0.20 * V_legit[:, 0] * 0.5

    # Time: two daily peaks (day-time activity), 48 hours total
    day_hours = np.concatenate([rng.normal(11, 3.5, n_legit // 2),
                                rng.normal(19, 3.0, n_legit - n_legit // 2)])
    day_hours = np.mod(day_hours, 24)
    day_idx = rng.integers(0, 2, size=n_legit)
    t_legit = (day_idx * 86400 + day_hours * 3600 + rng.uniform(0, 3600, n_legit))
    t_legit = np.clip(t_legit, 0, 172_792)

    # Amount: log-normal, median ~ 22, heavy right tail (mean ~ 88, like real data)
    amt_legit = np.round(rng.lognormal(mean=3.1, sigma=1.55, size=n_legit), 2)
    amt_legit = np.clip(amt_legit, 0, 25_691.16)

    # ---------- Fraudulent transactions ----------
    # ~58% 'obvious' frauds (clear mean shift), ~32% 'stealthy' and ~10% fully 'camouflaged'. Stealthy frauds are
    # NOT linearly separable: they have only a weak mean shift but very large |V| values
    # with a RANDOM sign on V10/V14/V17 (a bimodal, non-linear pattern that tree models can
    # split on but a linear model cannot). This keeps the problem realistic.
    u = rng.random(N_FRAUD)
    camo = u < 0.10                      # 10% fully camouflaged frauds (look like normal traffic)
    stealth = (u >= 0.10) & (u < 0.42)   # ~32% stealthy, non-linear frauds
    scale = np.where(stealth, 0.15, np.where(camo, 0.0, 1.0))[:, None]
    spread = np.where(stealth | camo, 1.0, 1.5)[:, None]
    V_fraud = rng.normal(0, 1, size=(N_FRAUD, 28)) * V_STD * spread + FRAUD_SHIFT * scale
    sign = lambda: rng.choice([-1.0, 1.0], size=N_FRAUD)
    V_fraud[:, 13] = np.where(stealth, sign() * rng.uniform(1.8, 4.2, N_FRAUD) + V_fraud[:, 13] * 0.2, V_fraud[:, 13])
    V_fraud[:, 16] = np.where(stealth, sign() * rng.uniform(1.6, 4.0, N_FRAUD) + V_fraud[:, 16] * 0.2, V_fraud[:, 16])
    V_fraud[:, 9]  = np.where(stealth, sign() * rng.uniform(1.5, 3.6, N_FRAUD) + V_fraud[:, 9] * 0.2, V_fraud[:, 9])

    # Fraud: more night-time activity (00h-06h), roughly uniform otherwise
    night = rng.random(N_FRAUD) < 0.42
    hours_f = np.where(night, rng.uniform(0, 6, N_FRAUD), rng.uniform(6, 24, N_FRAUD))
    day_f = rng.integers(0, 2, size=N_FRAUD)
    t_fraud = np.clip(day_f * 86400 + hours_f * 3600 + rng.uniform(0, 3600, N_FRAUD), 0, 172_792)

    # Amount: smaller median (~ 10) but a few very large ones
    amt_fraud = np.round(rng.lognormal(mean=2.3, sigma=1.9, size=N_FRAUD), 2)
    amt_fraud = np.clip(amt_fraud, 0, 2_125.87)

    # ---------- Combine ----------
    cols = [f"V{i}" for i in range(1, 29)]
    legit = pd.DataFrame(V_legit, columns=cols)
    legit.insert(0, "Time", t_legit)
    legit["Amount"] = amt_legit
    legit["Class"] = 0

    fraud = pd.DataFrame(V_fraud, columns=cols)
    fraud.insert(0, "Time", t_fraud)
    fraud["Amount"] = amt_fraud
    fraud["Class"] = 1

    df = pd.concat([legit, fraud], ignore_index=True)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df = df.sort_values("Time").reset_index(drop=True)   # real file is time-ordered
    df["Time"] = df["Time"].round(0)
    return df


if __name__ == "__main__":
    out = generate()
    out.to_csv("creditcard.csv", index=False)
    print(out.shape, out["Class"].mean())
