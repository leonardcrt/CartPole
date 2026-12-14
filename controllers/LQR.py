import numpy as np
from cartpole import config
from scipy.linalg import solve_continuous_are
import cvxpy as cp

class LQR:

    def __init__(self):

        A,B = linearize()
        Q = np.array([[10, 0, 0,  0],
                    [0,  1, 0,  0],
                    [0,  0, 20, 0],
                    [0, 0,  0,  1]])
        R = np.array([[0.1]])
        P = solve_continuous_are(A, B, Q, R)     # solves the Riccati equation
        self.K = np.linalg.inv(R) @ B.T @ P           # shape (1, 4)


    def __call__(self,state):

        action = -( self.K @ state)[0]
        action = np.clip(action, -config.F_MAX, config.F_MAX)

        return action 



def linearize():
        """Return A and B of the linearized cart-pole around the upright position.
        State: s = [x, dx, theta, dtheta], input: force F."""
        Mc = config.M_C
        Mp = config.M_P
        l = config.L
        g = config.g
        b = config.B_THETA

        M = Mc + Mp                  # total mass
        c = 4/3 - Mp/M               # recurring term in the denominator

        A = np.array([
            [0.0, 1.0, 0.0,              0.0],
            [0.0, 0.0, -Mp*g/(M*c),      b/(M*l*c)],
            [0.0, 0.0, 0.0,              1.0],
            [0.0, 0.0, g/(l*c),          -b/(Mp*l**2*c)],
        ])

        B = np.array([
            [0.0],
            [(1/M) * (1 + Mp/(M*c))],
            [0.0],
            [-1/(M*l*c)],
        ])

        return A, B