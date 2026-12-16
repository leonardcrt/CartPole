import numpy as np
import torch
import torch.nn as nn

'''On crée le reseau de neurones'''

class PolicyNet(nn.Module):

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 64),nn.Tanh(),nn.Linear(64, 1))


    def forward(self,s):
        action = self.net(s)
        return action

if __name__ == "__main__":
    model = PolicyNet()
    y = model(torch.randn(5, 4))
    print(y.shape)                                    # expected: torch.Size([5, 1])
    print(sum(p.numel() for p in model.parameters())) # expected: 4545