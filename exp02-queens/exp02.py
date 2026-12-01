# %% [markdown]
# # Experiment 2: The Eight Queens Problem
# Generate-and-test vs backtracking. Run top to bottom on a fresh kernel.

# %%
import os, time, platform, sys
from itertools import permutations
import matplotlib.pyplot as plt

os.makedirs('figs', exist_ok=True)
print('Python', sys.version.split()[0], '|', platform.platform(), '|', platform.processor())

# %% [markdown]
# ## Generate and test
# board[c] = row of the queen in column c. Permutations already give one queen
# per row and column, so only diagonals need testing.

# %%
def conflicts(board):
    """Count attacking pairs."""
    n = len(board); bad = 0
    for i in range(n):
        for j in range(i + 1, n):
            if board[i] == board[j] or abs(board[i] - board[j]) == abs(i - j):
                bad += 1
    return bad

def generate_and_test(n):
    return [p for p in permutations(range(n)) if conflicts(p) == 0]

t0 = time.perf_counter()
sols_gt = generate_and_test(8)
print(len(sols_gt), 'solutions in', round(time.perf_counter() - t0, 4), 's')
print('first:', sols_gt[0])

# %% [markdown]
# ## Backtracking with pruning

# %%
def is_safe(board, col, row):
    """Can a queen sit at (row, col), given columns 0..col-1 are placed?"""
    for c in range(col):                      # only columns to the left are filled
        if board[c] == row or abs(board[c] - row) == abs(c - col):
            return False
    return True

def solve(n=8):
    sols, nodes = [], [0]
    def place(board, col):
        if col == n:
            sols.append(tuple(board)); return
        for row in range(n):
            nodes[0] += 1                     # every (col, row) tried is a node
            if is_safe(board, col, row):
                board[col] = row              # place
                place(board, col + 1)
                board[col] = -1               # UNDO: the 'back' in backtracking
    place([-1] * n, 0)
    return sols, nodes[0]

sols_bt, nodes8 = solve(8)
print(len(sols_bt), 'solutions,', nodes8, 'nodes visited')
assert len(sols_bt) == len(sols_gt), 'solution counts differ!'
print('first (backtracking order):', sols_bt[0])

# %% [markdown]
# ## Table 2.1: n = 4 to 10

# %%
ns = list(range(4, 11))
rows = []
print(f"{'n':>3} {'solutions':>10} {'nodes':>10} {'backtrack(s)':>13} {'generate(s)':>12}  same?")
for n in ns:
    t0 = time.perf_counter(); s, nd = solve(n); tb = time.perf_counter() - t0
    t0 = time.perf_counter(); g = generate_and_test(n); tg = time.perf_counter() - t0
    same = len(s) == len(g)
    rows.append((n, len(s), nd, tb, tg))
    print(f'{n:>3} {len(s):>10} {nd:>10} {tb:>13.4f} {tg:>12.4f}  {same}')

# %% [markdown]
# ## Figure 2.1: first solution for n = 8, drawn as a board

# %%
first = sols_bt[0]
fig, ax = plt.subplots(figsize=(4.5, 4.5))
for r in range(8):
    for c in range(8):
        ax.add_patch(plt.Rectangle((c, 7 - r), 1, 1, color='0.8' if (r + c) % 2 else 'white', ec='0.4'))
for c, r in enumerate(first):
    ax.text(c + 0.5, 7 - r + 0.5, 'Q', ha='center', va='center', fontsize=18, fontweight='bold')
ax.set_xlim(0, 8); ax.set_ylim(0, 8); ax.set_aspect('equal')
ax.set_xticks([i + 0.5 for i in range(8)]); ax.set_xticklabels(range(8))
ax.set_yticks([i + 0.5 for i in range(8)]); ax.set_yticklabels(range(7, -1, -1))
ax.set_xlabel('column index'); ax.set_ylabel('row index')
ax.set_title(f'First solution (n = 8): rows by column = {list(first)}', fontsize=9)
plt.tight_layout(); plt.savefig('figs/fig2_1_board.png', dpi=150); plt.show()

# %% [markdown]
# ## Figure 2.2: run time against n (log scale)

# %%
plt.figure(figsize=(6, 4))
plt.semilogy(ns, [max(r[3], 1e-6) for r in rows], 'o-', label='backtracking')
plt.semilogy(ns, [max(r[4], 1e-6) for r in rows], 's--', label='generate and test')
plt.xlabel('board size n (queens)'); plt.ylabel('run time (s, log scale)')
plt.grid(True, which='both', alpha=0.3); plt.legend()
plt.tight_layout(); plt.savefig('figs/fig2_2_runtime.png', dpi=150); plt.show()
print('Speed-up at n = 10 (generate / backtrack):', round(rows[-1][4] / rows[-1][3], 1), 'x')
