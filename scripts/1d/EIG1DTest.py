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
from src.modelPrior import TestModel_1D, UniformPrior


##Generates Data and Plots for 1D Test Problem for EIG approach. 

#problem set up
a = 0 # uniform prior between 0 and 1
b = 1
var_noise = 1e-4
seed = 2457
d = np.linspace(0,1, 101)

num_samples = 100

myprior = UniformPrior(a, b)
mymodel = TestModel_1D

#-------------------------------EIG----------------------------------
eig = np.zeros(d.size)
exp = Experiment(myprior, mymodel, var_noise, seed)
for i, n in enumerate(d):
    eig[i] = exp.EIG_batched(num_samples,n)
    if i % 10 == 0: 
        print("Iteration: ", i)
        
#plot     
plt.figure()
plt.title("EIG")
plt.plot(d, eig)
plt.xlabel(r'$\xi$')
plt.ylabel("EIG")
plt.show()

# save data
run_name = f"EIG_noise_{var_noise}_samples_{num_samples}_seed_{seed}.npz"
filename = os.path.join(DATA_DIR, run_name)
np.savez_compressed(
    filename,
    eig=eig,
    d=d,
    a=a,
    b=b,
    noise=var_noise,
    seed=seed,
    num_samples=num_samples
)

      