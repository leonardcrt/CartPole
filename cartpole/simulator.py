import numpy as np
from cartpole import config
from cartpole.dynamics import dynamics
import matplotlib.pyplot as plt
from cartpole.visualization import plot_states, animate
from controllers.pd import PD
from controllers.LQR import LQR
from controllers.MPC import MPC


dt=config.DT

s0 = np.array([0.0, 0.0, 0.5, 0.0])

def step_RK4(state,action):
    k1 = dynamics(state,action)
    k2 = dynamics(state + 0.5*dt*k1,action)
    k3 = dynamics(state + 0.5*dt*k2,action)
    k4 = dynamics(state + dt*k3,action)
    state_new = state + (k1 + 2*k2 + 2*k3 + k4)*dt/6
    return state_new

def episode(controller, s0, n_steps=500):
    state = s0
    historic = []
    for i in range(n_steps):
        action = controller(state)
        state = step_RK4(state,action)
        historic.append(state)
        if abs(state[2]) > 1.5 or not np.isfinite(state).all():
            break  # the pole has fallen or the simulation diverged
    return np.array(historic)

if __name__ == "__main__":
    from controllers.MPC import MPC   # only needed for the demo
    controller = MPC()                # or LQR() / PD
    historic = episode(controller, s_initial)
    plot_states(historic)
    anim = animate(historic)          # keep this variable, otherwise the animation disappears
    plt.show()