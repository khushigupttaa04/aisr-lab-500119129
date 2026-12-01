# %% [markdown]
# # Experiment 1: Time and frequency domain, and the pendulum

# %%
import os, platform, sys
import numpy as np, scipy
import matplotlib, matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

os.makedirs('figs', exist_ok=True)
print('Python', sys.version.split()[0], '| NumPy', np.__version__, '| SciPy', scipy.__version__,
      '| Matplotlib', matplotlib.__version__, '|', platform.platform())

# %% [markdown]
# ## Table 1.1 and Figure 1.1: the signal

# %%
fs, T = 500.0, 2.0
t = np.arange(0, T, 1 / fs)
N = t.size
rng = np.random.default_rng(0)
x = (1.00 * np.sin(2 * np.pi * 5 * t) + 0.50 * np.sin(2 * np.pi * 20 * t)
     + 0.25 * np.sin(2 * np.pi * 50 * t) + 0.20 * rng.standard_normal(N))
print(f'fs={fs} Hz  T={T} s  N={N}  df={fs/N} Hz  Nyquist={fs/2} Hz')

plt.figure(figsize=(8, 3.2))
m = t <= 0.5
plt.plot(t[m], x[m], lw=1)
plt.xlabel('time (s)'); plt.ylabel('amplitude (arb. units)'); plt.grid(alpha=0.3)
plt.tight_layout(); plt.savefig('figs/fig1_1_signal.png', dpi=150); plt.show()

# %% [markdown]
# ## Table 1.2 and Figure 1.2: one-sided amplitude spectrum

# %%
def amp_spectrum(sig, fs_):
    n = sig.size
    X = np.fft.rfft(sig)
    f = np.fft.rfftfreq(n, d=1 / fs_)
    a = np.abs(X) * 2.0 / n
    a[0] /= 2.0
    return f, a

f, amp = amp_spectrum(x, fs)
set_vals = {5: 1.00, 20: 0.50, 50: 0.25}
plt.figure(figsize=(8, 3.5))
plt.plot(f, amp, lw=1)
print('Set (Hz) | Measured (Hz) | Set amp | Measured amp')
for f0, a0 in set_vals.items():
    win = (f > f0 - 2) & (f < f0 + 2)
    k = np.argmax(np.where(win, amp, 0))
    print(f'{f0:>8} | {f[k]:>13.1f} | {a0:>7.2f} | {amp[k]:.2f}')
    plt.annotate(f'{f[k]:.0f} Hz', (f[k], amp[k]), xytext=(f[k] + 1.5, amp[k] + .03))
plt.xlim(0, 80)
plt.xlabel('frequency (Hz)'); plt.ylabel('amplitude (arb. units)'); plt.grid(alpha=0.3)
plt.tight_layout(); plt.savefig('figs/fig1_2_spectrum.png', dpi=150); plt.show()

# %% [markdown]
# ## Spectral leakage: record length T = 1.7 s (comment required by the guidelines)

# %%
t2 = np.arange(0, 1.7, 1 / fs)
x2 = (1.00 * np.sin(2 * np.pi * 5 * t2) + 0.50 * np.sin(2 * np.pi * 20 * t2)
      + 0.25 * np.sin(2 * np.pi * 50 * t2))          # noise-free to isolate the leakage
f2, a2 = amp_spectrum(x2, fs)
print(f'T=1.7 s: N={t2.size}, df={fs/t2.size:.4f} Hz')
for f0 in set_vals:
    win = (f2 > f0 - 2) & (f2 < f0 + 2)
    k = np.argmax(np.where(win, a2, 0))
    print(f'  {f0} Hz component: peak at {f2[k]:.3f} Hz, amplitude {a2[k]:.3f} (true {set_vals[f0]})')
plt.figure(figsize=(8, 3.2))
plt.plot(f2, a2, lw=1, label='T = 1.7 s'); plt.plot(f, amp, lw=0.8, alpha=0.6, label='T = 2.0 s (with noise)')
plt.xlim(0, 80); plt.xlabel('frequency (Hz)'); plt.ylabel('amplitude (arb. units)')
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig('figs/fig1_x_leakage.png', dpi=150); plt.show()

# %% [markdown]
# ## Figure 1.3: aliasing, 5 Hz sine sampled at 8 Hz

# %%
fs_a = 8.0
t_a = np.arange(0, 1.0, 1 / fs_a)
x_a = np.sin(2 * np.pi * 5 * t_a)
f_a, a_a = amp_spectrum(x_a, fs_a)
peak_alias = f_a[np.argmax(a_a)]
print('Nyquist =', fs_a / 2, 'Hz | aliased peak at', peak_alias, 'Hz')

tt = np.linspace(0, 1, 1000)
plt.figure(figsize=(8, 3.5))
plt.plot(tt, np.sin(2 * np.pi * 5 * tt), lw=1, label='true 5 Hz')
plt.plot(tt, -np.sin(2 * np.pi * 3 * tt), '--', lw=1, label='apparent 3 Hz')
plt.plot(t_a, x_a, 'ko', label='samples at 8 Hz')
plt.xlabel('time (s)'); plt.ylabel('amplitude (arb. units)'); plt.legend(loc='upper right', fontsize=8)
plt.grid(alpha=0.3); plt.tight_layout(); plt.savefig('figs/fig1_3_aliasing.png', dpi=150); plt.show()

# %% [markdown]
# ## Pendulum

# %%
g, L = 9.81, 1.0

def pendulum(t, y, b):                     # signature (t, y), not (y, t)
    theta, omega = y
    return [omega, -b * omega - (g / L) * np.sin(theta)]

def simulate(theta0_deg, b, T=20.0, n=4000):
    te = np.linspace(0, T, n)
    sol = solve_ivp(pendulum, [0, T], [np.deg2rad(theta0_deg), 0.0],
                    args=(b,), t_eval=te, rtol=1e-9, atol=1e-12)
    return sol.t, sol.y[0], sol.y[1]

T0 = 2 * np.pi * np.sqrt(L / g)
print('T0 =', round(T0, 4), 's  (L = 1 m, g = 9.81 m/s^2)')

# %% [markdown]
# ## Figures 1.4 and 1.5 (left): three damping values from 40 deg

# %%
damps = [(0.0, 'undamped b=0'), (0.3, 'light b=0.3'), (2.0, 'heavy b=2.0')]
sims = {b: simulate(40, b) for b, _ in damps}

plt.figure(figsize=(8, 3.6))
for b, lab in damps:
    plt.plot(sims[b][0], np.rad2deg(sims[b][1]), label=lab + ' 1/s')
plt.xlabel('time (s)'); plt.ylabel('angle (deg)'); plt.grid(alpha=0.3); plt.legend()
plt.tight_layout(); plt.savefig('figs/fig1_4_damping.png', dpi=150); plt.show()

# %% [markdown]
# ## Period by zero crossings and by spectrum (Table 1.3)

# %%
def period_zero_cross(tt, th):
    """Mean spacing of upward zero crossings, linearly interpolated."""
    idx = np.where((th[:-1] < 0) & (th[1:] >= 0))[0]
    tc = tt[idx] - th[idx] * (tt[idx + 1] - tt[idx]) / (th[idx + 1] - th[idx])
    return np.mean(np.diff(tc)) if tc.size >= 2 else np.nan

def period_spectrum(tt, th):
    fs_ = 1 / (tt[1] - tt[0])
    A = np.abs(np.fft.rfft(th))
    fr = np.fft.rfftfreq(th.size, 1 / fs_)
    return 1 / fr[1:][np.argmax(A[1:])]          # skip bin 0 (the mean)

def periods(a):
    tt, th, _ = simulate(a, 0.0, T=60.0, n=12000)
    return period_zero_cross(tt, th), period_spectrum(tt, th)

print('Initial angle (deg) | zero crossings (s) | spectrum (s) | ratio to T0')
for a in (5, 45, 95, 135, 175):
    pz, ps = periods(a)
    print(f'{a:>19} | {pz:>18.3f} | {ps:>12.3f} | {pz/T0:.2f}')

# %% [markdown]
# ## Figure 1.5: phase portrait (left), period against amplitude (right)

# %%
angles = np.arange(5, 176, 10)
pz_all = [periods(a)[0] for a in angles]

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for b, lab in damps:
    axes[0].plot(np.rad2deg(sims[b][1]), sims[b][2], label=lab)
axes[0].set_xlabel('angle (deg)'); axes[0].set_ylabel('angular velocity (rad/s)')
axes[0].grid(alpha=0.3); axes[0].legend(fontsize=8)
axes[1].plot(angles, pz_all, 'o-', label='measured (zero crossings)')
axes[1].axhline(T0, color='r', ls='--', label=f'small-angle T0 = {T0:.3f} s')
axes[1].set_xlabel('initial amplitude (deg)'); axes[1].set_ylabel('period (s)')
axes[1].grid(alpha=0.3); axes[1].legend(fontsize=8)
plt.tight_layout(); plt.savefig('figs/fig1_5_phase_period.png', dpi=150); plt.show()
