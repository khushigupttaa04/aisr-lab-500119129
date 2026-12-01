import matplotlib.pyplot as plt
c   = [0.2, 0.4, 0.5, 0.6, 0.8, 0.9, 1.0]
cov = [56, 77, 80, 81, 84, 86, 86]
stk = [0.3, 1.6, 29.9, 3.2, 4.0, 4.8, 6.1]
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(c, cov, 'o-', label='coverage (%)')
ax.set_xlabel('cruise (fraction of top speed)'); ax.set_ylabel('coverage (%)')
ax2 = ax.twinx(); ax2.plot(c, stk, 's--', color='r', label='worst-robot stuck (%)')
ax2.set_ylabel('worst-robot stuck (%)')
fig.legend(loc='lower center', ncol=2); ax.grid(alpha=0.3)
plt.tight_layout(rect=(0, 0.08, 1, 1)); plt.savefig('figs/fig7_4_cruise.png', dpi=150)