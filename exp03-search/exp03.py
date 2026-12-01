# %% [markdown]
# # Experiment 3: Breadth-first and depth-first search

# %%
import os, random, platform, sys
import numpy as np
import matplotlib.pyplot as plt
from collections import deque

os.makedirs('figs', exist_ok=True)
print('Python', sys.version.split()[0], '| NumPy', np.__version__, '|', platform.platform())

# %% [markdown]
# ## Maze: carved with randomized depth-first search (1 = wall, 0 = open)
# 23 x 35 cells (odd sizes), so start (1,1) and goal (H-2, W-2) are always connected.

# %%
def carve_maze(H=23, W=35, seed=3, loop_prob=0.10):
    rng = random.Random(seed)
    m = np.ones((H, W), dtype=int)
    m[1, 1] = 0
    stack = [(1, 1)]
    while stack:
        r, c = stack[-1]
        options = []
        for dr, dc in ((-2, 0), (2, 0), (0, -2), (0, 2)):
            nr, nc = r + dr, c + dc
            if 0 < nr < H - 1 and 0 < nc < W - 1 and m[nr, nc] == 1:
                options.append((nr, nc, dr, dc))
        if options:
            nr, nc, dr, dc = rng.choice(options)
            m[r + dr // 2, c + dc // 2] = 0     # knock down the wall between
            m[nr, nc] = 0
            stack.append((nr, nc))
        else:
            stack.pop()
    # a carved maze has exactly one route; knock out some walls to create loops,
    # so that BFS and DFS can return different paths
    walls = [(r, c) for r in range(1, H - 1) for c in range(1, W - 1)
             if m[r, c] == 1 and ((m[r - 1, c] == 0 and m[r + 1, c] == 0) or
                                  (m[r, c - 1] == 0 and m[r, c + 1] == 0))]
    for r, c in walls:
        if rng.random() < loop_prob:
            m[r, c] = 0
    return m

maze = carve_maze()
H, W = maze.shape
START, GOAL = (1, 1), (H - 2, W - 2)
print('maze', H, 'x', W, '| open cells:', int((maze == 0).sum()))

# %% [markdown]
# ## Implicit graph: neighbours (bounds check FIRST)

# %%
def neighbours(cell):
    r, c = cell
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):   # up, down, left, right
        nr, nc = r + dr, c + dc
        if 0 <= nr < H and 0 <= nc < W:                 # BOUNDS FIRST
            if maze[nr, nc] == 0:                       # then contents
                yield (nr, nc)

# %% [markdown]
# ## One function, two algorithms

# %%
def search(start, goal, mode='bfs'):
    frontier = deque([start])
    parent = {start: None}          # doubles as the explored set (marked on enqueue)
    order = {}                      # cell -> step at which it was expanded
    frontier_sizes = []             # frontier size just before each expansion
    while frontier:
        frontier_sizes.append(len(frontier))
        node = frontier.popleft() if mode == 'bfs' else frontier.pop()
        # ^ THE ONLY DIFFERENCE BETWEEN THE TWO ALGORITHMS
        if node in order:
            continue
        order[node] = len(order)
        if node == goal:
            break
        for nxt in neighbours(node):
            if nxt not in parent:
                parent[nxt] = node
                frontier.append(nxt)
    path, cur = [], goal
    if goal in parent:
        while cur is not None:
            path.append(cur); cur = parent[cur]
    return order, path[::-1], frontier_sizes

def validate(path):
    """Starts at START, ends at GOAL, every step adjacent, no step on a wall."""
    if not path or path[0] != START or path[-1] != GOAL:
        return False
    for (r1, c1), (r2, c2) in zip(path, path[1:]):
        if abs(r1 - r2) + abs(c1 - c2) != 1:
            return False
    return all(maze[r, c] == 0 for r, c in path)

res = {}
for mode in ('bfs', 'dfs'):
    order, path, fs = search(START, GOAL, mode)
    res[mode] = (order, path, fs)
    print(f'{mode.upper()}: {len(order)} cells expanded | path = {len(path) - 1} steps '
          f'({len(path)} cells) | validated: {validate(path)}')

# %% [markdown]
# ## Table 3.1 values

# %%
print('Maze size (rows x cols):', f'{H} x {W}')
print('Open cells:', int((maze == 0).sum()))
for mode in ('bfs', 'dfs'):
    o, p, _ = res[mode]
    print(f'{mode.upper()}: expanded={len(o)}, path steps={len(p)-1}, validated={"Yes" if validate(p) else "No"}')

# %% [markdown]
# ## Figure 3.1: maze with BFS path and DFS path

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, mode in zip(axes, ['bfs', 'dfs']):
    order, path, _ = res[mode]
    grid = np.full(maze.shape, np.nan)
    for (r, c), k in order.items():
        grid[r, c] = k
    ax.imshow(maze, cmap='binary')
    im = ax.imshow(grid, cmap='viridis', alpha=0.6)
    ax.plot([c for _, c in path], [r for r, _ in path], lw=1.8, color='red', label='path')
    ax.plot(START[1], START[0], 'go', label='start'); ax.plot(GOAL[1], GOAL[0], 'b*', ms=10, label='goal')
    ax.set_title(f'{mode.upper()}: {len(order)} expanded, path {len(path)-1} steps')
    ax.set_xlabel('column (cells)'); ax.set_ylabel('row (cells)')
    ax.legend(loc='upper right', fontsize=7)
    plt.colorbar(im, ax=ax, label='expansion step', fraction=0.04)
plt.tight_layout(); plt.savefig('figs/fig3_1_paths.png', dpi=150); plt.show()

# %% [markdown]
# ## Figure 3.2: frontier size against expansion step

# %%
plt.figure(figsize=(6.5, 4))
for mode, st in (('bfs', '-'), ('dfs', '--')):
    plt.plot(res[mode][2], st, label=mode.upper())
plt.xlabel('expansion step'); plt.ylabel('frontier size (cells)')
plt.grid(alpha=0.3); plt.legend()
plt.tight_layout(); plt.savefig('figs/fig3_2_frontier.png', dpi=150); plt.show()
print('Peak frontier  BFS:', max(res['bfs'][2]), ' DFS:', max(res['dfs'][2]))
