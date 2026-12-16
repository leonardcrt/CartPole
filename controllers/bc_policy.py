import numpy as np
from cartpole import config
import torch
from imitation.model import PolicyNet

class BCPolicy:
    
    def __init__(self,path="models/bc_lqr.pt"):
        checkpoint = torch.load(path)          # le dictionnaire sauvegardé
        self.model = PolicyNet()               # réseau vide, poids aléatoires
        self.model.load_state_dict(checkpoint["weights"])   # on y met les poids appris
        self.mean = checkpoint["mean"]         # tenseur de forme (4,)
        self.std = checkpoint["std"]           # tenseur de forme (4,)
        self.model.eval()

    def __call__(self,state):
        state_tensor = torch.from_numpy(state).float()
        #normalise
        state_tensor = (state_tensor - self.mean) / self.std
        with torch.no_grad():
            action_tensor = self.model(state_tensor)
        action = action_tensor.item() * config.F_MAX
        action = np.clip(action, -config.F_MAX, config.F_MAX)
        return action