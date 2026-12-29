import os
import sys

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
from src.oed2 import opt_for_alpha
from src.modelPrior import TestModel_1D, UniformPrior


##Generates Data and Plots for 1D Test Problem for superquantile. 

#problem set up
a = 0 # uniform prior between 0 and 1
b = 1
var_noise = 1e-4
seed = 2457
d = np.linspace(0,1, 101)

alphas = np.array([0, .25, 0.5, 0.75,0.9])
num_samples = 1000

myprior = UniformPrior(a, b)
mymodel = TestModel_1D

#-------------------------------compare the superquantile for a range of alpha values----------------------------------
sq = np.zeros((alphas.size, d.size))
util_data = np.zeros((num_samples, d.size))


exp = Experiment(myprior, mymodel, var_noise, seed)
for i, n in enumerate(d):
    util = exp.utils_batched(num_samples,n)
    util_data[:,i] = util
    for j, a in enumerate(alphas):
        sq[j, i] = opt_for_alpha(util,a)
    if i % 10 == 0: 
        print("Iteration: ", i)
        
#plot     
plt.figure()
plt.title("Superquantile Risk")
for j, a in enumerate(alphas):
    plt.plot(d, sq[j,:], label = r'$\alpha= $ %f' % a )
plt.xlabel(r'$\xi$')
plt.ylabel(r'$\bar{Q}(\xi)$')
plt.legend()
plt.show()

# save data
run_name = f"SQ_noise_{var_noise}_samples_{num_samples}_seed_{seed}.npz"
filename = os.path.join(DATA_DIR, run_name)
np.savez_compressed(
    filename,
    utils=util_data,
    sq=sq,
    alphas=alphas,
    d=d,
    a=a,
    b=b,
    noise=var_noise,
    seed=seed,
    num_samples=num_samples
)
     