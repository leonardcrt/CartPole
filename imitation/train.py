import numpy as np
from cartpole import config
import torch
import os
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from imitation.model import PolicyNet
import matplotlib.pyplot as plt



def train(S,A,E,n_epochs=40): #On passe 40 fois sur TOUTES les données d'entrainement 
    torch.manual_seed(0)

    n_episodes = E.max() + 1                       # 200 episodes (numbered 0 to 199)
    n_train_episodes = int(0.8 * n_episodes)       # 160

    # épisodes de validation tirés au hasard (et non les derniers)
    episode_ids = np.unique(E)
    rng = np.random.default_rng(0)
    rng.shuffle(episode_ids)
    n_train_episodes = int(0.8 * len(episode_ids))
    train_ids = episode_ids[:n_train_episodes]
    train_mask = np.isin(E, train_ids)    # True pour les lignes d'un épisode d'entraînement
    val_mask = ~train_mask

    S_train, A_train = S[train_mask], A[train_mask]
    S_val, A_val = S[val_mask], A[val_mask]

    #On normalise 
    mean = S_train.mean(axis=0)
    std = S_train.std(axis=0)
    S_train_n = (S_train - mean) / std
    S_val_n = (S_val - mean) / std

    A_train_n = A_train / config.F_MAX
    A_val_n = A_val / config.F_MAX

    #ENTRAINEMENT-------------------------------------------
    # 1) On met les données sous forme de tensseurs 
    X_train = torch.from_numpy(S_train_n).float()          # (N, 4)
    y_train = torch.from_numpy(A_train_n).float().reshape(-1, 1)   # (N, 1)
    dataset = TensorDataset(X_train, y_train)     # pairs each x with its y
    loader = DataLoader(dataset, batch_size=256, shuffle=True)  # créé un baatch de 256 paire state action venant d'episode different

    X_val = torch.from_numpy(S_val_n).float()
    y_val = torch.from_numpy(A_val_n).float().reshape(-1, 1)

    #2) Model 
    model = PolicyNet()
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    train_losses, val_losses = [], [] # Pour suivre l'avancé de l'entrainement

    #3) La boucle 
    for epoch in range(n_epochs):
        total = 0.0              #On initialise la loss a 0
        for xb, yb in loader:
            prediction = model(xb)
            loss = loss_fn(prediction, yb)
            optimizer.zero_grad()
            loss.backward()    # gradiant de la perte sur le batch
            optimizer.step()

            # Pour pouvoir voir l'avancer de l'entrainement 
            total += loss.item() * len(xb)
        train_losses.append(total / len(X_train))
        with torch.no_grad():
            val_loss = loss_fn(model(X_val), y_val).item()
        val_losses.append(val_loss)
        print(epoch, train_losses[-1], val_loss)

    return model, mean, std, train_losses, val_losses

if __name__ == "__main__":
    data = np.load("data/expert_lqr.npz")
    S, A, E = data["S"], data["A"], data["E"]
    model, mean, std, train_losses, val_losses = train(S, A, E)
    os.makedirs("models", exist_ok=True)       # creates the folder if it does not exist
    torch.save({"weights": model.state_dict(),
                "mean": torch.from_numpy(mean).float(),
                "std": torch.from_numpy(std).float()}, "models/bc_lqr.pt")

    #train_losses et val_losses : Pour tracer la courbe d'apprentissage 
    #mean et std : On les renvoi car BCPolicy en aura besoin pour ses input



    #claud : 
    # (c) Référence : un réseau qui prédit toujours la moyenne a une MSE égale à la variance de la cible
    baseline = (A / config.F_MAX).var()
    print("variance de la cible :", baseline)
    print("perte de validation finale :", val_losses[-1])
    print("rapport :", baseline / val_losses[-1])   # doit être > 50

    # (d) Courbes de perte
    plt.plot(train_losses, label="train")
    plt.plot(val_losses, label="validation")
    plt.yscale("log")
    plt.xlabel("époque")
    plt.ylabel("MSE")
    plt.legend()
    os.makedirs("docs", exist_ok=True)
    plt.savefig("docs/bc_loss.png")
    plt.show()