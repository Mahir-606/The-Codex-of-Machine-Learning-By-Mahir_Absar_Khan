# ---- Step 1 — Tools ----
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier

# ---- Step 2 — Sensor readings from 2\,000 factory machines ----
X, y = make_classification(n_samples=2000, n_features=8,
    n_informative=5, n_redundant=1, flip_y=0.03,
    class_sep=0.8, random_state=4)
sensors = ["temp", "vibration", "pressure", "rpm", "voltage", "noise_db", "oil", "humidity"]
print("Machines that failed:", y.sum(), "of", len(y))
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0)

# ---- Step 3 — How good is one stump on its own? ----
stump = DecisionTreeClassifier(max_depth=1).fit(X_tr, y_tr)
print("One stump test accuracy:", round(stump.score(X_te, y_te), 3))

# ---- Step 4 — AdaBoost by hand (10 rounds) ----
yy = np.where(y_tr == 1, 1, -1)
w = np.full(len(yy), 1 / len(yy))
stumps, alphas = [], []
for m in range(10):
    st = DecisionTreeClassifier(max_depth=1).fit(X_tr, yy, sample_weight=w)
    pred = st.predict(X_tr)
    err = w[pred != yy].sum()
    alpha = 0.5 * np.log((1 - err) / err)
    w = w * np.exp(-alpha * yy * pred)
    w = w / w.sum()
    stumps.append(st); alphas.append(alpha)
    if m < 4:
        print(f"round {m+1}: error={err:.3f} alpha={alpha:.3f} splits on {sensors[st.tree_.feature[0]]}")
F = sum(a * s.predict(X_te) for a, s in zip(alphas, stumps))
print("Hand-made AdaBoost (10 stumps) accuracy:", round((np.sign(F) == np.where(y_te==1,1,-1)).mean(), 3))

# ---- Step 5 — scikit-learn AdaBoost with more rounds ----
for lr in [1.0, 0.3]:
    ada = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1),
        n_estimators=400, learning_rate=lr, random_state=0).fit(X_tr, y_tr)
    curve = [np.mean(p == y_te) for p in ada.staged_predict(X_te)]
    plt.plot(range(1, 401), curve, label=f"learning rate {lr}")
    print(f"lr={lr}: best test acc {max(curve):.3f} at round {int(np.argmax(curve))+1}, final {curve[-1]:.3f}")
plt.axhline(stump.score(X_te, y_te), ls=":", c="gray", label="one stump")
plt.xlabel("boosting rounds"); plt.ylabel("test accuracy"); plt.legend()
plt.title("AdaBoost: weak learners add up")
plt.show()

# ---- Step 6 — Which sensors matter? ----
imp = ada.feature_importances_
for i in np.argsort(imp)[::-1][:4]:
    print(f"{sensors[i]:<10} {imp[i]:.3f}")
