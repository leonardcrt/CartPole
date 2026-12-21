# rl/sanity_check.py
# Check that stable-baselines3 works on the standard CartPole-v1.
import gymnasium
from stable_baselines3 import PPO

env = gymnasium.make("CartPole-v1")

# 1. Create and train PPO (about 1-2 minutes)
model = PPO("MlpPolicy", env, verbose=1, seed=0, device="cpu")
model.learn(total_timesteps=50_000)

# 2. Test: 10 episodes with the deterministic policy
for episode in range(10):
    obs, info = env.reset()
    n_steps = 0
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        n_steps += 1
        done = terminated or truncated
    print(f"episode {episode}: {n_steps} steps")