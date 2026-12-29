import numpy as np
from scipy.stats import norm

def analyticalSQ(alpha,d, var_prior, var_noise):
    # model is G(theta, d) = theta * d 

    # Intermediate variables
    #m_post encorporated into expression
    var_post = var_prior - (d**2 * var_prior**2)/(d**2 * var_prior + var_noise)
    #m_y = d*m_prior
    #var_y = d**2 * var_prior + var_noise

    b = d**2 * var_prior / (d**2 * var_prior + var_noise) /2

    #c = 0.5 * np.log(var_prior/var_post) + (var_post/2/var_prior) -0.5
    c = 0.5 * np.log(var_prior/var_post) - d**2 * var_prior / (d**2 * var_prior + var_noise) /2
    
    if(alpha == 0):
        return c  + b
    
    invercdf = norm.ppf((1-alpha/2)) 

    #SQ Benchmark
    #SQpart1 = 1 - 1/alpha + (2 * invercdf * np.exp(-invercdf**2 / 2))/(alpha*np.sqrt(2*np.pi))
    SQpart1 = -alpha/(1-alpha) + 1/(1-alpha) - (2 * invercdf * np.exp(-invercdf**2 / 2))/((1-alpha)*np.sqrt(2*np.pi)) 
    SQ = b * SQpart1 + c 
    return SQ

def analyticalEIG(d, var_prior, var_noise):
    
    var_post = var_prior - (d**2 * var_prior**2)/(d**2 * var_prior + var_noise)
    EIG = 0.5 * np.log(var_prior/var_post)
    return EIG

def analytical_post_var(d, var_prior, var_noise):
    var_post = var_prior - (d**2 * var_prior**2)/(d**2 * var_prior + var_noise)
    return var_post


#alpha = 0.0001
#m_prior = 0
#var_prior = 2
#var_noise = 1e-4
#d = np.linspace(0,3, 100) 
#sq = analyticalSQ(alpha, d, var_prior, var_noise)
#eig = analyticalEIG(d, var_prior, var_noise)
#print(sq)
#print(eig)

def analyticalKL(y,d, m_prior, var_prior, var_noise):
    
    var_post = var_prior - (d**2 * var_prior**2)/(d**2 * var_prior + var_noise)
    b = d**2 * var_prior / (d**2 * var_prior + var_noise) /2
    c = 0.5 * np.log(var_prior/var_post) - d**2 * var_prior / (d**2 * var_prior + var_noise) /2
    
    KL = (b*(y-d*m_prior)**2)/(d**2*var_prior + var_noise) + c
    return KL
