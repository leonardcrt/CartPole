# rl/eval_ppo.py
import time
import numpy as np
import matplotlib.pyplot as plt
from cartpole import config
from cartpole.simulator import step_RK4
from imitation.evaluate import evaluate
from controllers.LQR import LQR
from controllers.rl_policy import RLPolicy

ppo = RLPolicy()
lqr = LQR()

# (a) Success rate with the strict criterion
for theta_max in (0.5, 0.8):
    rate = evaluate(ppo, n=300, theta_max=theta_max)
    print(f"PPO success rate, theta0 in +-{theta_max}: {rate}")

# (c) Time per call over 1000 calls
state = np.array([0.0, 0.0, 0.1, 0.0])
start = time.perf_counter()
for _ in range(1000):
    ppo(state)
elapsed = time.perf_counter() - start
print(f"time per call: {elapsed:.3f} ms")   # 1000 calls in `elapsed` seconds = elapsed ms per call


# (b) theta(t) of PPO and LQR from theta0 = 0.2
def simulate(controller, theta0=0.2, n_steps=500):
    state = np.array([0.0, 0.0, theta0, 0.0])
    thetas = []
    for _ in range(n_steps):
        force = controller(state)
        state = step_RK4(state, force)
        thetas.append(state[2])
    return np.array(thetas)

time_axis = np.arange(500) * config.DT
plt.figure()
plt.plot(time_axis, simulate(lqr), label="LQR")
plt.plot(time_axis, simulate(ppo), label="PPO")
plt.axhline(0, color="gray", linewidth=0.5)
plt.xlabel("time (s)")
plt.ylabel("theta (rad)")
plt.legend()
plt.savefig("docs/rl_vs_lqr.png", dpi=150)
print("figure saved in docs/rl_vs_lqr.png")