# controllers/rl_policy.py
# Wraps a trained PPO model as a controller: state -> force (N).
import numpy as np
from stable_baselines3 import PPO
from cartpole import config
from rl.env import scale_obs


class RLPolicy:
    def __init__(self, path="models/ppo_balance"):
        # Load once here, never in __call__
        self.model = PPO.load(path, device="cpu")

    def __call__(self, state):
        # 1. Same scaling as during training
        obs = scale_obs(np.asarray(state)).astype(np.float32)
        # 2. Deterministic action (the mean of the Gaussian), in [-1, 1]
        action, _ = self.model.predict(obs, deterministic=True)
        # 3. Convert to newtons and clip
        force = float(action[0]) * config.F_MAX
        return float(np.clip(force, -config.F_MAX, config.F_MAX))