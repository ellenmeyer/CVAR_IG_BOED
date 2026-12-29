import os
import sys
import time

sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
)

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)


import numpy as np
import matplotlib.pyplot as plt
from src.oed4 import Experiment
from src.oed4 import opt_for_alpha
from src.modelPrior import GaussianModel, GaussianPrior
from src.analyticals import analyticalEIG, analyticalSQ, analyticalKL
from scipy.special import logsumexp



#problem set up
m_prior = 0
var_prior = 2
var_noise = 0.0001
seed = np.random.randint(0, 10_000_000)
d = 3

alpha = 0
num_samples = 10000

myprior = GaussianPrior(m_prior,var_prior)
mymodel = GaussianModel

def utils_batched(N, d,batch_size = 128):
    # generate samples from the prior
    theta = myprior(N,seed)
    G = mymodel(theta, d)
    y_dim = np.size(G, axis = 1)
    
    
    #generate noise samples
    noise_rng = np.random.default_rng()
    epsilon = noise_rng.normal(0,np.sqrt(var_noise),size = (N, y_dim))
    #print("Epsilon",epsilon)
    
    Y = G + epsilon
    
    log_const = 0.5 * y_dim * np.log(2 * np.pi * var_noise)
    
    util = np.empty(N)
    
    #evaluate evidence
    for start in range(0, N, batch_size):
        stop = min(start + batch_size, N)

        Y_batch = Y[start:stop]            # shape (B, y_dim)

        # pairwise differences: (B, N, y_dim)
        diff = Y_batch[:, None, :] - G[None, :, :]

        # squared distances: (B, N)
        sqdist = np.sum(diff**2, axis=2)
        
        del diff

        # log p(y_i | theta_j, d)
        loglikes = -0.5 * sqdist / var_noise - log_const

        logsum = logsumexp(loglikes, axis=1)
        log_evidence = logsum - np.log(N)
        weights = np.exp(loglikes - logsum[:,None])
        term1 = np.sum(weights * loglikes, axis=1)

        # utility
        util[start:stop] = term1-log_evidence
        

    return Y, util

Y, util = utils_batched(10000, 3)
analytical = analyticalKL(Y, 3, m_prior, var_prior, var_noise)


fig, ax = plt.subplots()
ax.scatter(Y, analytical, label = "analytical")
ax.scatter(Y, util, label = "util_full reuse")
ax.legend()
plt.show()




        
     