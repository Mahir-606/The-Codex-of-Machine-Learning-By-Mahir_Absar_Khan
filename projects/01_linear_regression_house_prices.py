# ---- Step 1 — Bring in the tools ----
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score

# ---- Step 2 — Create a small, realistic housing dataset ----
rng = np.random.default_rng(42)
size = rng.uniform(50, 250, 60)
noise = rng.normal(0, 25, 60)
price = 30 + 1.8 * size + noise
print("First 3 sizes :", size[:3].round(1))
print("First 3 prices:", price[:3].round(1))

# ---- Step 3 — Gradient descent written by hand ----
x = (size - size.mean()) / size.std()
w, b = 0.0, 0.0
lr = 0.1
n = len(x)
history = []
for step in range(200):
    y_hat = w * x + b
    error = y_hat - price
    cost = (error ** 2).mean() / 2
    history.append(cost)
    dw = (error * x).mean()
    db = error.mean()
    w = w - lr * dw
    b = b - lr * db
print(f"Cost: start={history[0]:.0f}  end={history[-1]:.0f}")
slope = w / size.std()
icept = b - slope * size.mean()
print(f"By hand : price = {icept:.1f} + {slope:.3f} x size")

# ---- Step 4 — The same thing with scikit-learn ----
X = size.reshape(-1, 1)
model = LinearRegression()
model.fit(X, price)
a, m = model.intercept_, model.coef_[0]
print(f"sklearn : price = {a:.1f} + {m:.3f} x size")
print(f"R^2 = {r2_score(price, model.predict(X)):.3f}")
new = np.array([[120]])
print(f"Predicted price of 120 m2: ${model.predict(new)[0]:.0f}k")

# ---- Step 5 — Draw the result ----
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].plot(history)
ax[0].set(title="Cost going downhill", xlabel="step", ylabel="cost J")
ax[1].scatter(size, price, s=18, alpha=.7)
line_x = np.linspace(50, 250, 100).reshape(-1, 1)
ax[1].plot(line_x, model.predict(line_x), color="k")
ax[1].set(title="Best-fit line", xlabel="size (m²)", ylabel="price ($1000s)")
plt.show()

# ---- Step 6 — Bonus: when a straight line is not enough (polynomial regression) ----
dist = rng.uniform(0, 20, 60)
price2 = 400 - 35*dist + 1.2*dist**2 + rng.normal(0, 15, 60)
D = dist.reshape(-1, 1)
for degree in [1, 2, 3]:
    poly = PolynomialFeatures(degree)
    D_poly = poly.fit_transform(D)
    pm = LinearRegression().fit(D_poly, price2)
    r2 = r2_score(price2, pm.predict(D_poly))
    print(f"degree {degree}: R^2 = {r2:.3f}")
