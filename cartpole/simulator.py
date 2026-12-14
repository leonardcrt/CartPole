import numpy as np
from cartpole import config
from cartpole.dynamics import dynamics
import matplotlib.pyplot as plt
from cartpole.visualization import plot_states, animate
from controllers.pd import PD
from controllers.LQR import LQR
from controllers.MPC import MPC


dt=config.DT

s_initial = np.array([0.0, 0.0, 0.5, 0.0])

def step(state,action):
    state_new = state + dynamics(state,action)*dt
    return state_new

if __name__ == "__main__":
    state = s_initial
    historic=[]
    action = 0
    controller = MPC() #MPC() // LQR() // pd()
    for i in range(500):
        action = controller(state)
        state = step(state,action)
        historic.append(state)
    historic = np.array(historic)
    plot_states(historic)
    anim = animate(historic)    # keep this variable, otherwise the animation disappears
    plt.show()                  # one single plt.show() for all the figures