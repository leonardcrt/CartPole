import os
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from rl.env import CartPoleEnv

LQR_RETURN = 497.5

def train(seed=0, total_timesteps=300_000, name="ppo_balance"):
    os.makedirs("logs", exist_ok=True)
    os.makedirs("models",exist_ok=True)

    env = Monitor(CartPoleEnv(), "logs/ppo_balance")
    model = PPO("MlpPolicy", env, seed=seed, device="cpu", verbose=1,policy_kwargs=dict(net_arch=[64, 64]))
    print(model.policy)
    print(model.learning_rate)

    model.learn(total_timesteps)
    model.save(f"models/{name}")
    return model


def plot_curve(name="ppo_balance", window=50):
    data = np.loadtxt(f"logs/{name}.monitor.csv", delimiter=",", skiprows=2)
    returns, lengths = data[:, 0], data[:, 1]

    steps = np.cumsum(lengths)[window - 1:]
    smooth = np.convolve(returns, np.ones(window) / window, mode="valid")

    plt.figure()
    plt.plot(steps, smooth, label="PPO")
    plt.axhline(LQR_RETURN, linestyle="--", color="gray", label="LQR")
    plt.xlabel("training steps")
    plt.ylabel("episode return (moving average)")
    plt.legend()
    plt.savefig("docs/rl_curve.png", dpi=150)


if __name__ == "__main__":
    train()
    plot_curve()