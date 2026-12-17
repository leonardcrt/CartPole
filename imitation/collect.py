import os
import numpy as np
from cartpole.simulator import step_RK4
from cartpole import config
from controllers.LQR import LQR
import matplotlib.pyplot as plt

'''simule n épisodes avec LQR et enregistre pour chaque pas l'état/ force/ numéro d'épisode.  Trois tableaux : S (N, 4), A (N,) et E (N,).'''


def collect(n_episodes, theta_max=0.5, seed=1,sigma=5):
    controller = LQR()
    rng = np.random.default_rng(seed)                                   # the only rng, created once
    theta_init = rng.uniform(-theta_max, theta_max, size=n_episodes)    # one initial theta per episode
    n_steps = 500                                                       # CHANGED: defined here
    S_list = []                  # CHANGED: lists, one entry per episode
    A_list = []
    E_list = []
    episode_number = 0           # CHANGED: renamed, "episode" was an imported function
    for theta0 in theta_init:
        historic_state = []      # CHANGED: python lists, so append works
        historic_action = []
        historic_episode = []
        state = np.array([0, 0, theta0, 0])
        for i in range(n_steps):             # CHANGED: range(n_steps)
            action = controller(state)

            historic_state.append(state)
            historic_action.append(action)
            historic_episode.append(episode_number)

            # CHANGED: no new rng here, we reuse the one above
            a_applied = np.clip(action + rng.normal(0, sigma), -config.F_MAX, config.F_MAX)
            state = step_RK4(state, a_applied)

        # CHANGED: keep this episode's arrays, concatenate later
        S_list.append(np.array(historic_state))      # (500, 4)
        A_list.append(np.array(historic_action))     # (500,)
        E_list.append(np.array(historic_episode))    # (500,)
        episode_number += 1

    # CHANGED: one single concatenation, after all the episodes
    S = np.concatenate(S_list)    # (N, 4)
    A = np.concatenate(A_list)    # (N,)
    E = np.concatenate(E_list)    # (N,)
    return S, A, E


if __name__ == "__main__":
    S, A, E = collect(200)
    print(S.shape, A.shape, E.shape, np.isnan(S).any())
    os.makedirs("data", exist_ok=True)       # CHANGED: creates data/ if it does not exist
    np.savez("data/expert_lqr.npz", S=S, A=A, E=E)