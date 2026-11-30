# ---- Step 1 — Tools ----
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error
rmse = lambda a, b: np.sqrt(mean_squared_error(a, b))

# ---- Step 2 — Simulate 4\,000 hours of a city bike-sharing scheme ----
rng = np.random.default_rng(0)
n = 4000
df = pd.DataFrame({"hour": rng.integers(0, 24, n),
                   "weekend": rng.integers(0, 2, n),
                   "temp": rng.uniform(-2, 35, n).round(1),
                   "humidity": rng.uniform(20, 100, n).round(),
                   "wind": rng.uniform(0, 40, n).round()})
h = df.hour
commute = np.exp(-(h-8)**2/3) + np.exp(-(h-17.5)**2/4)
leisure = 0.8 * np.exp(-(h-14)**2/12)
pattern = np.where(df.weekend == 1, leisure, commute)
comfort = 1 - ((df.temp - 22) / 25)**2 - 0.004*np.maximum(df.humidity - 70, 0) - 0.006*df.wind
df["rentals"] = (40 + 420*pattern*comfort.clip(0.1) + rng.normal(0, 20, n)).clip(0).round()
print(df.head())
X, y = df.drop(columns="rentals"), df["rentals"]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0)

# ---- Step 3 — Gradient boosting written by hand ----
F_tr = np.full(len(y_tr), y_tr.mean())
F_te = np.full(len(y_te), y_tr.mean())
lr = 0.1
for m in range(1, 201):
    resid = y_tr - F_tr
    t = DecisionTreeRegressor(max_depth=4).fit(X_tr, resid)
    F_tr += lr * t.predict(X_tr)
    F_te += lr * t.predict(X_te)
    if m in (1, 10, 50, 200):
        print(f"trees={m:3d}  train RMSE={rmse(y_tr, F_tr):6.1f}  test RMSE={rmse(y_te, F_te):6.1f}")

# ---- Step 4 — scikit-learn: learning rate versus number of trees ----
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for rate in [1.0, 0.1, 0.02]:
    gb = GradientBoostingRegressor(n_estimators=600, learning_rate=rate,
        max_depth=5, subsample=0.8, random_state=0).fit(X_tr, y_tr)
    errs = [rmse(y_te, p) for p in gb.staged_predict(X_te)]
    ax[0].plot(errs, label=f"learning rate {rate}")
    print(f"lr={rate:<4}: best test RMSE {min(errs):.1f} at {int(np.argmin(errs))+1} trees")
ax[0].set(ylim=(15, 80), xlabel="number of trees", ylabel="test RMSE", title="Shrinkage vs number of trees")
ax[0].legend()

# ---- Step 5 — Early stopping and comparison with other models ----
gb = GradientBoostingRegressor(n_estimators=2000, learning_rate=0.05, max_depth=5,
    subsample=0.8, validation_fraction=0.15, n_iter_no_change=30,
    random_state=0).fit(X_tr, y_tr)
print("Early stopping used", gb.n_estimators_, "trees")
models = {"Linear regression": LinearRegression(),
          "Random forest": RandomForestRegressor(300, min_samples_leaf=3, n_jobs=-1, random_state=0)}
for name, m in models.items():
    print(f"{name:<18} test RMSE = {rmse(y_te, m.fit(X_tr, y_tr).predict(X_te)):.1f}")
print(f"{'Gradient boosting':<18} test RMSE = {rmse(y_te, gb.predict(X_te)):.1f}")

# ---- Step 6 — What did it learn about a typical day? ----
day = pd.DataFrame({"hour": np.tile(np.arange(24), 2), "weekend": np.repeat([0, 1], 24),
                    "temp": 22.0, "humidity": 50.0, "wind": 10.0})
pred = gb.predict(day)
ax[1].plot(range(24), pred[:24], "o-", label="weekday")
ax[1].plot(range(24), pred[24:], "s-", label="weekend")
ax[1].set(xlabel="hour of day", ylabel="predicted rentals", title="Learned daily pattern (22 °C)")
ax[1].legend()
plt.show()
