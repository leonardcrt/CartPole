import gymnasium
from gymnasium import spaces
import numpy as np 
from cartpole import config
from cartpole.simulator import step_RK4

def scale_obs(state):
        OBS_SCALE = np.array([3.0, 3.0, 1.0, 3.0])
        return state / OBS_SCALE

class CartPoleEnv(gymnasium.Env):

    def __init__(self,theta_max=0.5):
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(4,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1, high=1, shape=(1,), dtype=np.float32)
        self.theta_max = theta_max
        self.theta_fail = 1.5
        self.x_max = config.X_MAX

        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        low  = np.array([-0.1, -0.1, -self.theta_max, -0.1])
        high = -low
        self.state = self.np_random.uniform(low, high)
        self.n_step = 0
        return scale_obs(self.state).astype(np.float32), {}


    def step(self, action):
        a = float(action[0])
        force = a*config.F_MAX

        terminated = False
        truncated = False 

        self.state = step_RK4(self.state, force)
        x = self.state[0]
        dx = self.state[1]
        theta = self.state[2]
        dtheta = self.state[3]
        self.n_step += 1
        reward = 1 - (10*x**2 + dx**2 + 10*theta**2 + dtheta**2)/100 - 0.1*a**2

        if (np.abs(theta) > self.theta_fail or x > self.x_max or x < -self.x_max or not np.isfinite(self.state).all()):
            terminated = True
        if self.n_step >= 500:
            truncated = True 

        observation = scale_obs(self.state).astype(np.float32)

        return observation, reward, terminated, truncated, {}
