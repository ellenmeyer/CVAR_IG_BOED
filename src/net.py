import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

class Net(nn.Module):
    def __init__(self, buildings):
        super().__init__()
        # Define the NN
#         dimnsNN = [4, 40, 80, 40, 20, 10, 1]
        dimnsNN = [4, 100, 200, 100, 50, 20, 1]
        activate = nn.ReLU()
        layers = []
        for i in range(len(dimnsNN) - 1):
            layers.append(nn.Linear(dimnsNN[i], dimnsNN[i + 1]))
            if i < len(dimnsNN) - 2:
                layers.append(activate)
        # layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)
        self.buildings = buildings

    def in_buildings(self, x, y):
        out_buildings = torch.ones(len(x)).to(torch.bool).to(x.device)
        for b in self.buildings:
            tf = (x > b[0]) * (x < b[2]) * (y > b[1]) * (y < b[3])
            out_buildings *= ~tf
        return ~out_buildings
        
    def forward(self, X):
        pred = self.net(X)
        pred[self.in_buildings(X[:, 2], X[:, 3])] = 0
        return pred