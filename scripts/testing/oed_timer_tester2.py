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
from src.oed2 import Experiment
from src.oed2 import opt_for_alpha
from src.oed2 import opt_for_alpha_ordered_stats
from src.modelPrior import UniformPrior, TestModel_1D
from src.analyticals import analyticalEIG, analyticalSQ



#problem set up
a = 0 # uniform prior between 0 and 1
b = 1
var_noise = 1e-4
seed = 2457
d = np.linspace(0,1, 101)

alphas = np.array([0, .25, 0.5, 0.75,0.9])
num_samples = 1000

alpha = .9
num_samples = 10000

myprior = UniformPrior(a, b)
mymodel = TestModel_1D


exp = Experiment(myprior, mymodel, var_noise, seed)
theta_vals = np.linspace(a,b, 10)
res1 = np.zeros(10)
for i in np.arange(10):
    res1[i] = exp.EIG_fixed_theta(theta_vals[i], 1000, 0.2 )
    print(res1[i])
avg = np.average(res1)
print("Average:", avg)
plt.figure()
plt.plot(theta_vals, res1)
plt.show()





        
     