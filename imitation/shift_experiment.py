import os
import torch
from imitation.collect import collect
from imitation.train import train
from imitation.evaluate import evaluate
from controllers.bc_policy import BCPolicy


def save_model(model, mean, std, path):
    # même format que dans train.py, pour que BCPolicy puisse le relire
    torch.save({"weights": model.state_dict(),
                "mean": torch.from_numpy(mean).float(),
                "std": torch.from_numpy(std).float()}, path)


if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)

    # 1) données étroites (angles dans ±0.15) et sans bruit
    S, A, E = collect(200, theta_max=0.15, sigma=0)

    # 2) entraînement du réseau étroit
    model, mean, std, train_losses, val_losses = train(S, A, E, n_epochs=40)
    save_model(model, mean, std, "models/bc_narrow.pt")
    print("perte de validation (étroit) :", val_losses[-1])

    # 3) on charge les deux réseaux
    wide = BCPolicy("models/bc_lqr.pt")       # données ±0.5 avec bruit
    narrow = BCPolicy("models/bc_narrow.pt")  # données ±0.15 sans bruit

    # 4) même balayage pour les deux
    print("theta_max   large   étroit")
    for theta_max in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        taux_wide = evaluate(wide, n=300, theta_max=theta_max)
        taux_narrow = evaluate(narrow, n=300, theta_max=theta_max)
        print(theta_max, taux_wide, taux_narrow)