import os
import numpy as np
import matplotlib.pyplot as plt
from cartpole.simulator import step_RK4
from controllers.LQR import LQR
from controllers.bc_policy import BCPolicy
from imitation.collect import collect
from imitation.train import train
from imitation.evaluate import evaluate
from imitation.shift_experiment import save_model


def rollout(policy, expert, n_episodes, theta_max, seed, first_episode):
    # C'est le RÉSEAU (policy) qui pilote le simulateur.
    # L'expert ne pilote pas : il dit seulement quelle force il aurait appliquée.
    rng = np.random.default_rng(seed)
    theta_init = rng.uniform(-theta_max, theta_max, size=n_episodes)
    S_list = []
    A_list = []
    E_list = []
    for k, theta0 in enumerate(theta_init):
        state = np.array([0.0, 0.0, theta0, 0.0])
        states = []
        actions = []
        for i in range(500):
            states.append(state)
            actions.append(expert(state))       # étiquette = force de l'expert
            force = policy(state)               # force réellement appliquée = celle du réseau
            state = step_RK4(state, force)
            if abs(state[2]) > 1.5 or not np.isfinite(state).all():
                break                           # le pendule est tombé
        S_list.append(np.array(states))
        A_list.append(np.array(actions))
        E_list.append(np.full(len(states), first_episode + k))
    return np.concatenate(S_list), np.concatenate(A_list), np.concatenate(E_list)


if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)
    os.makedirs("docs", exist_ok=True)
    expert = LQR()
    n_iterations = 8

    # itération 0 : on part des données étroites de l'expert
    S, A, E = collect(200, theta_max=0.15, sigma=0)

    rates_05 = []
    rates_08 = []
    for it in range(n_iterations + 1):
        # 1) entraîner sur toutes les données accumulées
        model, mean, std, train_losses, val_losses = train(S, A, E, n_epochs=20)
        save_model(model, mean, std, "models/bc_dagger.pt")
        policy = BCPolicy("models/bc_dagger.pt")

        # 2) mesurer en boucle fermée (mêmes conditions initiales à chaque itération)
        rate_05 = evaluate(policy, n=300, theta_max=0.5, seed=0)
        rate_08 = evaluate(policy, n=300, theta_max=0.8, seed=0)
        rates_05.append(rate_05)
        rates_08.append(rate_08)
        print("ITERATION", it, "| nb d'états :", len(S),"| succès ±0.5 :", rate_05, "| succès ±0.8 :", rate_08)

        # 3) le réseau pilote, l'expert étiquette, on ajoute aux données
        if it < n_iterations:
            S_new, A_new, E_new = rollout(policy, expert, 50, 0.5,seed=100 + it, first_episode=E.max() + 1)
            S = np.concatenate([S, S_new])
            A = np.concatenate([A, A_new])
            E = np.concatenate([E, E_new])

    # courbe de succès en fonction de l'itération
    plt.plot(rates_05, marker="o", label="angles dans ±0.5")
    plt.plot(rates_08, marker="o", label="angles dans ±0.8")
    plt.xlabel("itération DAgger")
    plt.ylabel("taux de succès")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.savefig("docs/bc_dagger.png")
    plt.show()