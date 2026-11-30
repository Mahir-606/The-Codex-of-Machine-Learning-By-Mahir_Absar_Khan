# ---- Step 1 — Tools ----
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons, load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier

# ---- Step 2 — Data: two interlocking moons ----
X, y = make_moons(n_samples=600, noise=0.2, random_state=0)
y = y.reshape(-1, 1)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=0)

# ---- Step 3 — Build the network: 2 inputs → 16 hidden neurons → 1 output ----
rng = np.random.default_rng(1)
W1 = rng.normal(0, 1, (2, 16)) * np.sqrt(1/2)
b1 = np.zeros((1, 16))
W2 = rng.normal(0, 1, (16, 1)) * np.sqrt(1/16)
b2 = np.zeros((1, 1))
sigmoid = lambda z: 1 / (1 + np.exp(-z))

# ---- Step 4 — Train with forward pass + backpropagation ----
lr, losses = 0.5, []
n = len(X_tr)
for epoch in range(3000):
    Z1 = X_tr @ W1 + b1
    A1 = np.tanh(Z1)
    Z2 = A1 @ W2 + b2
    A2 = sigmoid(Z2)
    loss = -np.mean(y_tr*np.log(A2) + (1-y_tr)*np.log(1-A2))
    losses.append(loss)
    dZ2 = (A2 - y_tr) / n
    dW2 = A1.T @ dZ2
    db2 = dZ2.sum(axis=0, keepdims=True)
    dA1 = dZ2 @ W2.T
    dZ1 = dA1 * (1 - A1**2)
    dW1 = X_tr.T @ dZ1
    db1 = dZ1.sum(axis=0, keepdims=True)
    W1 -= lr * dW1; b1 -= lr * db1
    W2 -= lr * dW2; b2 -= lr * db2

# ---- Step 5 — Test our home-made network ----
def predict(X):
    return sigmoid(np.tanh(X @ W1 + b1) @ W2 + b2)
acc = ((predict(X_te) > 0.5) == y_te).mean()
print(f"Loss: start {losses[0]:.3f} -> end {losses[-1]:.3f}")
print(f"Home-made network test accuracy: {acc:.3f}")

# ---- Step 6 — Pictures: loss curve and decision boundary ----
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].plot(losses); ax[0].set(title="Training loss", xlabel="epoch", ylabel="log-loss")
xx, yy = np.meshgrid(np.linspace(-2, 3, 300), np.linspace(-1.5, 2, 300))
P = predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
ax[1].contourf(xx, yy, P, levels=20, cmap="RdBu_r", alpha=0.6)
ax[1].scatter(X[:, 0], X[:, 1], c=y.ravel(), cmap="RdBu_r", s=8, edgecolor="k", lw=0.2)
ax[1].set_title("Learned decision boundary")
plt.show()

# ---- Step 7 — The same idea at scale: scikit-learn's MLP on digits ----
Xd, yd = load_digits(return_X_y=True)
Xd_tr, Xd_te, yd_tr, yd_te = train_test_split(Xd, yd, test_size=0.25, random_state=0)
sc = StandardScaler().fit(Xd_tr)
mlp = MLPClassifier(hidden_layer_sizes=(64, 32),
    activation="relu", solver="adam", alpha=1e-3,
    early_stopping=True, max_iter=500, random_state=0)
mlp.fit(sc.transform(Xd_tr), yd_tr)
print("MLP digits test accuracy:", round(mlp.score(sc.transform(Xd_te), yd_te), 3))
print("Epochs run before early stopping:", mlp.n_iter_)
