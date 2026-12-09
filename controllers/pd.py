import numpy as np
from cartpole import config

F_MAX=config.F_MAX

def PD(state):
    Kx_p=31.5
    Kx_d=11.5
    Ktheta_p=130
    Ktheta_d=13
    action = Kx_p*state[0]+Kx_d*state[1]+Ktheta_p*state[2]+Ktheta_d*state[3]
    action = np.clip(action, -F_MAX, F_MAX)
    return action