import numpy as np
from cartpole import config
import cvxpy as cp
from controllers.LQR import linearize
from scipy.linalg import solve_discrete_are

class MPC: 

    def __init__(self):
        dt=config.DT
        Q = np.array([[10, 0, 0,  0],
                    [0,  1, 0,  0],
                    [0,  0, 10, 0],
                    [0, 0,  0,  1]])
        R = np.array([[0.1]])
        A,B = linearize()
        Ad = np.eye(4)+A*dt
        Bd = B*dt
        N=50 #horizon
        P = solve_discrete_are(Ad, Bd, Q, R)      # terminal cost matrix
        self.Xmax = config.X_MAX

        s = cp.Variable((4, N + 1))     # predicted states: one column per time step
        u = cp.Variable((1, N))         # forces to find: one per time step
        s0 = cp.Parameter(4)            # the measured state, we will fill it at each step

        cost = 0
        constraints = [s[:, 0] == s0]   # the prediction starts from the measured state

        self.u = u
        self.s0 = s0

        for k in range(N):
            cost += cp.quad_form(s[:, k],Q) + cp.quad_form(u[:, k], R)
            constraints += [s[:, k+1] == Ad @ s[:, k] + Bd @ u[:, k]]
            constraints += [u[:, k] >= -config.F_MAX, u[:, k] <= config.F_MAX]
            constraints += [s[0, k] >= -config.X_MAX, s[0, k] <= config.X_MAX]
            
        cost += cp.quad_form(s[:, N], P)

        self.problem = cp.Problem(cp.Minimize(cost), constraints)


    def __call__(self,state):
        self.s0.value = state
        self.problem.solve()
        if self.u.value is None:        # the solver found no solution
            return 0.0
        return self.u.value[0, 0]
