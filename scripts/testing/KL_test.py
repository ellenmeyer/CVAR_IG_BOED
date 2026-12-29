import os
import sys
import time

sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
)

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

DATA_DIR = os.path.join(BASE_DIR, "data/1d")
os.makedirs(DATA_DIR, exist_ok=True)

import numpy as np
import matplotlib.pyplot as plt
from src.oed2 import Experiment
from src.oed import opt_for_alpha
from src.modelPrior import GaussianModel, GaussianPrior
from src.analyticals import analyticalEIG, analyticalSQ, analyticalKL


##Compares. 

#problem set up
m_prior = 0
var_prior = 2
var_noise = 0.5
seed = np.random.randint(0, 10_000_000)
d = 3

alpha = 0
num_samples = 10000

myprior = GaussianPrior(m_prior,var_prior)
mymodel = GaussianModel

#-------------------------------compare the superquantile for a range of alpha values----------------------------------

exp = Experiment(myprior, mymodel, var_noise, seed)
utils = exp.utils_batched(num_samples,d)

# generate samples from the prior
theta = myprior(num_samples, seed+1)
G = mymodel(theta, d)
y_dim = np.size(G, axis = 1)
        
#generate noise samples
noise_rng = np.random.default_rng(seed)
epsilon = noise_rng.normal(0,np.sqrt(var_noise),size = (num_samples, y_dim))
        
Y = G + epsilon

KL = analyticalKL(Y,d,m_prior, var_prior, var_noise)


utils = np.ravel(utils)
KL = np.ravel(KL)

SQ_0 = np.mean(utils)
EIG = np.mean(KL)
Analytical_EIG = analyticalEIG(d,var_prior, var_noise)
Analytical_SQ = analyticalSQ(0.0002,d,var_prior, var_noise)
print("SQ_0", SQ_0)
print("EIG",EIG)
print("Analytical EIG", Analytical_EIG)
print("Analytical SQ", Analytical_SQ)

#plot
# Choose bins based on combined data
all_data = np.concatenate([utils, KL])
bins = np.histogram_bin_edges(all_data, bins=50)
hist_utils, _ = np.histogram(utils, bins=bins, density=True)
hist_KL, _    = np.histogram(KL, bins=bins, density=True)
plt.figure()

plt.hist(utils, bins=bins, density=True, alpha=0.5, label='Estimated KL')
plt.hist(KL, bins=bins, density=True, alpha=0.5, label='Analytical KL')

plt.legend()
plt.xlabel("Value")
plt.ylabel("Density")
plt.title("Histogram Comparison")
plt.show()



        
     