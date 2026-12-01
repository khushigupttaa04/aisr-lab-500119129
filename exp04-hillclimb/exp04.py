# %% [markdown]
# # Experiment 4: Hill climbing

# %%
import os, random, platform, sys
import numpy as np
import matplotlib.pyplot as plt

os.makedirs('figs', exist_ok=True)
print('Python', sys.version.split()[0], '| NumPy', np.__version__, '|', platform.platform())

# %% [markdown]
# ## Figure 4.1: a landscape with local maxima

# %%
xs = np.linspace(0, 10, 600)
fx = np.sin(xs) + 0.6 * np.sin(2.7 * xs) + 0.35 * np.sin(5.1 * xs) - 0.05 * (xs - 5) ** 2

# interior points higher than both neighbours = local maxima
is_peak = (fx[1:-1] > fx[:-2]) & (fx[1:-1] > fx[2:])
peaks = np.where(is_peak)[0] + 1
g = np.argmax(fx)
print('local maxima at x =', np.round(xs[peaks], 2), '| global maximum at x =', round(xs[g], 2))

plt.figure(figsize=(9, 3.5))
plt.plot(xs, fx, lw=1.1, color='0.1', label='f(x)')
plt.plot(xs[peaks], fx[peaks], 'ro', label='local maxima')
plt.plot(xs[g], fx[g], 'o', ms=12, mfc='none', mec='b', label='global maximum')
plt.xlabel('x (arbitrary units)'); plt.ylabel('f(x)'); plt.legend(); plt.grid(alpha=0.3)
plt.tight_layout(); plt.savefig('figs/fig4_1_landscape.png', dpi=150); plt.show()

# %% [markdown]
# ## Hill climbing on eight queens (steepest descent on the conflict count)

# %%
def conflicts(board):
    n = len(board); bad = 0
    for i in range(n):
        for j in range(i + 1, n):
            if board[i] == board[j] or abs(board[i] - board[j]) == abs(i - j):
                bad += 1
    return bad

def hill_climb(n=8, seed=0):
    """Steepest ascent. Returns True if a conflict-free board is reached."""
    r = random.Random(seed)
    board = [r.randrange(n) for _ in range(n)]          # complete random board
    while True:
        current = conflicts(board)
        if current == 0:
            return True
        best, move = current, None
        for c in range(n):                               # every single-queen move
            old = board[c]
            for row in range(n):
                if row == old:
                    continue
                board[c] = row
                v = conflicts(board)
                if v < best:
                    best, move = v, (c, row)
            board[c] = old
        if move is None:
            return False                                 # local minimum: stuck
        board[move[0]] = move[1]

def hill_climb_restarts(n=8, restarts=10, seed=0):
    for k in range(restarts):
        if hill_climb(n, seed=seed * 1000 + k):
            return True
    return False

# %% [markdown]
# ## Table 4.1: plain hill climbing

# %%
TRIALS_PLAIN = 1000
succ = sum(hill_climb(8, seed=s) for s in range(TRIALS_PLAIN))
p = succ / TRIALS_PLAIN
print(f'Number of starts: {TRIALS_PLAIN} | Successes: {succ} | p = {100*p:.1f}%')

# %% [markdown]
# ## Table 4.2 and Figure 4.2: restarts

# %%
TRIALS = 200
ks = [1, 2, 5, 10, 20]
measured, predicted = [], []
print(f"{'k':>3} {'trials':>7} {'measured %':>11} {'predicted %':>12}")
for k in ks:
    ok = sum(hill_climb_restarts(8, k, seed=1000 + s) for s in range(TRIALS)) / TRIALS
    pred = 1 - (1 - p) ** k
    measured.append(100 * ok); predicted.append(100 * pred)
    print(f'{k:>3} {TRIALS:>7} {100*ok:>11.1f} {100*pred:>12.1f}')

plt.figure(figsize=(6.5, 4))
plt.plot(ks, measured, 'o-', label=f'measured ({TRIALS} trials per point)')
plt.plot(ks, predicted, 's--', label=f'predicted 1-(1-p)^k, p = {p:.3f}')
plt.xlabel('number of random restarts k'); plt.ylabel('success rate (%)')
plt.ylim(0, 105); plt.grid(alpha=0.3); plt.legend()
plt.tight_layout(); plt.savefig('figs/fig4_2_restarts.png', dpi=150); plt.show()

# %% [markdown]
# ## Q3 helper: restarts needed for 99% success

# %%
import math
print('restarts for 99% at p =', round(p, 3), ':', math.ceil(math.log(0.01) / math.log(1 - p)))
