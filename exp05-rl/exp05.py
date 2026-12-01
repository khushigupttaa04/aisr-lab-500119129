# %% [markdown]
# # Experiment 5: Reinforcement learning (tabular Q-learning)

# %%
import os, platform, sys
from collections import deque
import numpy as np
import matplotlib.pyplot as plt

os.makedirs('figs', exist_ok=True)
print('Python', sys.version.split()[0], '| NumPy', np.__version__, '|', platform.platform())

# %% [markdown]
# ## Environment (Table 5.1)

# %%
H, W = 5, 7
WALLS = {(1, 2), (2, 2), (3, 2), (1, 4), (2, 4)}
GOAL, PIT, START = (0, W - 1), (2, W - 1), (H - 1, 0)
A = [(-1, 0), (1, 0), (0, -1), (0, 1)]          # up, down, left, right
ARROW = {0: (0, -1), 1: (0, 1), 2: (-1, 0), 3: (1, 0)}   # (dx, dy) on screen, y down

def step(s, a):
    r, c = s; dr, dc = A[a]; nr, nc = r + dr, c + dc
    if not (0 <= nr < H and 0 <= nc < W) or (nr, nc) in WALLS:
        nr, nc = r, c                            # bumping a wall wastes the step
    ns = (nr, nc)
    if ns == GOAL: return ns, +10.0, True
    if ns == PIT:  return ns, -10.0, True
    return ns, -0.1, False                       # small cost per step

ALPHA, GAMMA, EPISODES, SEED, STEP_CAP = 0.5, 0.95, 600, 0, 120
print(f'Grid {H} x {W} | goal {GOAL} +10 | pit {PIT} -10 | step -0.1 | start {START}')
print(f'alpha={ALPHA} gamma={GAMMA} episodes={EPISODES} seed={SEED}')

# %% [markdown]
# ## Q-learning

# %%
def train(eps, episodes=EPISODES, alpha=ALPHA, gamma=GAMMA, seed=SEED):
    rng = np.random.default_rng(seed)
    Q = np.zeros((H, W, 4))
    curve = []
    for _ in range(episodes):
        s, total = START, 0.0
        for _ in range(STEP_CAP):
            if rng.random() < eps:
                a = int(rng.integers(4))                         # explore
            else:
                a = int(np.argmax(Q[s[0], s[1]]))                # exploit
            ns, r, done = step(s, a)
            total += r
            Q[s[0], s[1], a] += alpha * (
                r + gamma * np.max(Q[ns[0], ns[1]]) * (not done) - Q[s[0], s[1], a])
            s = ns
            if done:
                break
        curve.append(total)
    return Q, np.array(curve)

def smooth(v, k=25):
    return np.convolve(v, np.ones(k) / k, mode='valid')

# %% [markdown]
# ## Table 5.2 and Figure 5.1

# %%
EPS_LIST = (0.01, 0.10, 0.20, 0.50)
runs = {}
plt.figure(figsize=(9, 4))
for eps in EPS_LIST:
    Q, curve = train(eps)
    runs[eps] = (Q, curve)
    plt.plot(smooth(curve), lw=1.2, label=f'epsilon = {eps}')
    print(f'eps={eps}: mean return over last 100 episodes = {curve[-100:].mean():.2f}')
plt.xlabel('episode'); plt.ylabel('return per episode (25-episode mean)')
plt.grid(alpha=0.3); plt.legend()
plt.tight_layout(); plt.savefig('figs/fig5_1_learning_curves.png', dpi=150); plt.show()

# %% [markdown]
# ## Figure 5.2: greedy policy (epsilon = 0.20) and optimality check

# %%
Q = runs[0.20][0]
policy = np.argmax(Q, axis=2)

fig, ax = plt.subplots(figsize=(7, 4.6))
for r in range(H):
    for c in range(W):
        colour = 'white'
        if (r, c) in WALLS: colour = '0.6'
        if (r, c) == GOAL: colour = '#bfe5bf'
        if (r, c) == PIT: colour = '#555555'
        ax.add_patch(plt.Rectangle((c - .5, r - .5), 1, 1, fc=colour, ec='0.3'))
        if (r, c) not in WALLS and (r, c) not in (GOAL, PIT):
            dx, dy = ARROW[int(policy[r, c])]
            ax.arrow(c - dx * .25, r - dy * .25, dx * .5, dy * .5, head_width=.14,
                     length_includes_head=True, color='k')
ax.text(GOAL[1], GOAL[0], '+10', ha='center', va='center', fontsize=12)
ax.text(PIT[1], PIT[0], '-10', ha='center', va='center', color='w', fontsize=12)
ax.add_patch(plt.Rectangle((START[1] - .4, START[0] - .4), .8, .8, fc='none', ec='r', lw=2))
ax.set_xlim(-.5, W - .5); ax.set_ylim(H - .5, -.5); ax.set_aspect('equal')
ax.set_xticks(range(W)); ax.set_yticks(range(H))
ax.set_xlabel('column'); ax.set_ylabel('row')
ax.set_title('Greedy policy (epsilon = 0.20). Red square = start')
plt.tight_layout(); plt.savefig('figs/fig5_2_policy.png', dpi=150); plt.show()

# text policy grid for the report
sym = {0: '^', 1: 'v', 2: '<', 3: '>'}
print('Policy grid (# wall, G goal, P pit):')
for r in range(H):
    print(' '.join('#' if (r, c) in WALLS else 'G' if (r, c) == GOAL else 'P' if (r, c) == PIT
                   else sym[int(policy[r, c])] for c in range(W)))

# follow the greedy policy from START
s, path = START, [START]
for _ in range(60):
    s, _, done = step(s, int(policy[s]))
    path.append(s)
    if done: break
greedy_steps = len(path) - 1

# shortest route start -> goal by BFS, avoiding walls and the pit
dist, q = {START: 0}, deque([START])
while q:
    u = q.popleft()
    for a in range(4):
        v, _, _ = step(u, a)
        if v not in dist and v not in WALLS and v != PIT and v != u:
            dist[v] = dist[u] + 1; q.append(v)
print('greedy path:', path)
print(f'greedy steps to terminal = {greedy_steps} | reached goal: {path[-1] == GOAL} | '
      f'shortest possible = {dist.get(GOAL)}')
print('Optimal:', path[-1] == GOAL and greedy_steps == dist.get(GOAL))
