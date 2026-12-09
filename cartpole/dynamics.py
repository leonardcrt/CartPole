import numpy as np
from cartpole import config

Mc=config.M_C
Mp=config.M_P
l=config.L
g=config.g
b=config.B_THETA

def dynamics(state,action):
    x=state[0]
    dx=state[1]
    theta=state[2]
    dtheta=state[3]
    ddtheta = (g*np.sin(theta)-np.cos(theta)*((action+Mp*l*dtheta**2*np.sin(theta))/(Mc+Mp))-b*dtheta/(Mp*l))/(l*(4/3-Mp*np.cos(theta)**2/(Mp+Mc)))
    ddx=(action+Mp*l*(dtheta**2*np.sin(theta)-ddtheta*np.cos(theta)))/(Mp+Mc)
    state_dot=np.array([dx,ddx,dtheta,ddtheta])
    return state_dot

if __name__ == "__main__":
    test_state = np.array([0.0, 0.0, 0.1, 0.0])
    print(dynamics(test_state, 0.0))