import numpy as np
from cartpole import config
from controllers.pd import PD
from controllers.LQR import LQR
from controllers.bc_policy import BCPolicy
from controllers.MPC import MPC
from cartpole.simulator import episode

"""Evaluate a controller by running several episodes and computing statistics."""
# ca evalue juste les policy (MPC, LQR, BC, RL)



def evaluate(controller,n=100,theta_max=0.5,seed=0):
    rng = np.random.default_rng(seed)
    theta_init = rng.uniform(-theta_max, theta_max, size=n) # j'ai 100 theta initiaux 
    succes = 0
    for theta0 in theta_init:
        s0 = np.array([0, 0, theta0, 0])
        historic = episode(controller,s0)
        if len(historic)==500 and np.abs(historic[-1][2])<0.02 and np.abs(historic[-1][0])<0.05:
            succes+=1
    taux_succes = succes/n
    return taux_succes

if __name__ == "__main__":
    lqr = LQR()
    bc = BCPolicy()          # on charge le modèle une seule fois

    print("theta_max   LQR    BC")
    for theta_max in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        taux_lqr = evaluate(lqr, theta_max=theta_max)
        taux_bc = evaluate(bc, theta_max=theta_max)
        print(theta_max, taux_lqr, taux_bc)

