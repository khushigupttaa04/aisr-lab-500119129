# %% [markdown]
# # Experiment 6: A simple neural network (XOR, NumPy only)

# %%
import os, platform, sys
import numpy as np
import matplotlib.pyplot as plt

os.makedirs('figs', exist_ok=True)
print('Python', sys.version.split()[0], '| NumPy', np.__version__, '|', platform.platform())

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([[0], [1], [1], [0]], dtype=float)          # XOR

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

HIDDEN, EPOCHS, SEED = 4, 20000, 1
print(f'Network 2-{HIDDEN}-1 | sigmoid hidden and output | seed {SEED} | epochs {EPOCHS}')

# %% [markdown]
# ## Training (forward, backward, gradient descent)

# %%
def forward(params, x):
    W1, b1, W2, b2 = params
    h = sigmoid(x @ W1 + b1)
    return h, sigmoid(h @ W2 + b2)

def train_xor(lr, epochs=EPOCHS, seed=SEED, hidden=HIDDEN):
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0, 1, (2, hidden)); b1 = np.zeros((1, hidden))
    W2 = rng.normal(0, 1, (hidden, 1)); b2 = np.zeros((1, 1))
    loss = []
    for _ in range(epochs):
        h = sigmoid(X @ W1 + b1)                          # forward
        o = sigmoid(h @ W2 + b2)
        loss.append(float(np.mean((o - y) ** 2)))
        do = (o - y) * o * (1 - o)                        # backward
        dW2 = h.T @ do; db2 = do.sum(0, keepdims=True)
        dh = (do @ W2.T) * h * (1 - h)
        dW1 = X.T @ dh; db1 = dh.sum(0, keepdims=True)
        W2 -= lr * dW2; b2 -= lr * db2                    # gradient descent
        W1 -= lr * dW1; b1 -= lr * db1
    return (W1, b1, W2, b2), np.array(loss)

# %% [markdown]
# ## Table 6.2 and Figure 6.1: effect of learning rate

# %%
CONV_MSE = 1e-3     # definition used here: converged = final MSE < 1e-3 and all four outputs correct
results = {}
plt.figure(figsize=(9, 4))
for lr in (0.05, 0.5, 2.0):
    params, l = train_xor(lr)
    pred = forward(params, X)[1]
    correct = bool(np.all((pred > 0.5) == (y > 0.5)))
    converged = l[-1] < CONV_MSE and correct
    results[lr] = (params, l, pred)
    plt.semilogy(l, lw=1.0, label=f'learning rate = {lr}')
    print(f'lr={lr}: final MSE = {l[-1]:.2e} | outputs correct: {correct} | converged: {"Yes" if converged else "No"}')
plt.xlabel('epoch'); plt.ylabel('mean squared error (log scale)')
plt.grid(alpha=0.3, which='both'); plt.legend()
plt.tight_layout(); plt.savefig('figs/fig6_1_loss.png', dpi=150); plt.show()

# %% [markdown]
# ## Table 6.3: predictions of the best run (lowest final MSE)

# %%
best_lr = min(results, key=lambda k: results[k][1][-1])
best_params, best_loss, best_pred = results[best_lr]
print('best learning rate:', best_lr)
print(' x1  x2  target  predicted')
for xi, ti, pi in zip(X, y.ravel(), best_pred.ravel()):
    print(f'  {int(xi[0])}   {int(xi[1])}     {int(ti)}     {pi:.3f}')

# %% [markdown]
# ## Figure 6.2: decision boundary of the best run

# %%
gx, gy = np.meshgrid(np.linspace(-0.25, 1.25, 300), np.linspace(-0.25, 1.25, 300))
G = np.c_[gx.ravel(), gy.ravel()]
Z = forward(best_params, G)[1].reshape(gx.shape)
plt.figure(figsize=(5.2, 4.6))
cs = plt.contourf(gx, gy, Z, levels=np.linspace(0, 1, 11), cmap='Greys')
plt.colorbar(cs, label='network output')
plt.contour(gx, gy, Z, levels=[0.5], colors='r', linewidths=2)
plt.scatter(X[y.ravel() == 0, 0], X[y.ravel() == 0, 1], marker='o', s=90, fc='w', ec='k', label='class 0')
plt.scatter(X[y.ravel() == 1, 0], X[y.ravel() == 1, 1], marker='s', s=90, fc='k', ec='k', label='class 1')
plt.xlabel('x1 (input)'); plt.ylabel('x2 (input)'); plt.legend(loc='upper right')
plt.title(f'Decision boundary (red = 0.5), learning rate {best_lr}', fontsize=10)
plt.tight_layout(); plt.savefig('figs/fig6_2_boundary.png', dpi=150); plt.show()

# %% [markdown]
# ## Extra for the Discussion: learning rate 10.0 (the manual asks you to try it)

# %%
_, l10 = train_xor(10.0)
print(f'lr=10.0: final MSE = {l10[-1]:.2e}, max MSE over the run = {l10.max():.3f}')
