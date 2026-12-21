# rl/check_lqr.py
# Step 2e: run the LQR inside CartPoleEnv.
# It must hold 500 steps without termination, and gives the reference return.
import numpy as np
from cartpole import config
from rl.env import CartPoleEnv

# --- ADAPT these two lines by copying them from scripts/compare.py ---
from controllers.LQR import LQR
lqr = LQR()
# ---------------------------------------------------------------------

env = CartPoleEnv(theta_max=0.5)
returns, lengths, n_terminated = [], [], 0
all_states = []

for episode in range(100):
    obs, _ = env.reset(seed=episode)
    total, n, done = 0.0, 0, False
    while not done:
        force = lqr(env.state)                      # force in newtons
        action = np.array([np.clip(force / config.F_MAX, -1, 1)], dtype=np.float32)
        obs, r, terminated, truncated, _ = env.step(action)
        all_states.append(env.state.copy())
        total += r
        n += 1
        done = terminated or truncated
    returns.append(total)
    lengths.append(n)
    n_terminated += terminated

print(f"mean return : {np.mean(returns):.1f} (std {np.std(returns):.1f})")
print(f"mean length : {np.mean(lengths):.1f}")
print(f"terminated  : {n_terminated} / 100")
print("max |state| [x, dx, theta, dtheta]:", np.abs(np.array(all_states)).max(axis=0))