import numpy as np
from scipy.stats import multivariate_normal, norm
from scipy.optimize import minimize

def opt_for_alpha(utilities, alpha):
    #define funciton with gamma
    def fxn(gam):
        f = -gam - utilities
        f[f < 0] = 0
        return gam + (1 / (1 - alpha)) * np.sum(f) / utilities.size
    
    #optimize over gamma
    opt = minimize(fxn, -utilities[0])

    sq = opt.fun
    #print(sq)
    return sq

def opt_for_alpha2(utilities, alpha):
    #define funciton with gamma
    def fxn(gam):
        f = gam - utilities
        f[f < 0] = 0
        return -gam + (1 / (1 - alpha)) * np.sum(f) / utilities.size
    
    #optimize over gamma
    opt = minimize(fxn, utilities[0])

    sq = -opt.fun
    #print(sq)
    return sq


class Experiment():
    def __init__(self,prior, eval_model, std_noise, seed):
        self.prior = prior
        self.eval_model = eval_model
        self.std_noise = std_noise
        self.seed = seed
    
    def EIG(self, N, d):
        # generate samples from the prior
        theta = self.prior(N, self.seed)
        #print("Theta",theta)
        # evaluate the model
        G = self.eval_model(theta, d)
        #print("G",G)
        y_dim = np.size(G, axis = 1)
        #print(y_dim)
        
        cov = np.identity(y_dim)*self.std_noise ** 2
        
        #generate noise samples (REGULAR)
        noise_rng = np.random.default_rng(self.seed)
        mean = np.zeros(y_dim)
        epsilon = noise_rng.multivariate_normal(mean,cov,size = N)
        #print("Epsilon",epsilon)
        
        #generate noise samples (CONSTANT NOISE)
        #noise_rng = np.random.default_rng(self.seed)
        #one_epsilon = noise_rng.normal(0, self.std_noise, (N,1))
        #epsilon = np.repeat(one_epsilon,y_dim, axis = 1)
        #print("Epsilon",epsilon)
        
        Y = G + epsilon
        #print("Y", Y)
        
        # evaluate log likelihood
        logpdf = multivariate_normal.logpdf(epsilon,mean=None,cov=cov)
        #print("logg",logpdf)
        #sum_part1 = np.sum(logpdf)/N
        #print(sum_part1)
        
        #evaluate evidence
        differ = Y[:,np.newaxis,:] - G[np.newaxis, :, :]
        #print("dif",differ)
        evalpdf = np.exp(-0.5 * np.sum(differ**2, axis=2)/self.std_noise/self.std_noise)/((2 * np.pi * self.std_noise * self.std_noise) ** (y_dim/2))
        #print(evalpdf)
        evidence = np.sum(evalpdf, axis = 1)/N
        #print("evid", evidence)

        eig = np.sum(logpdf - np.log(evidence))/N
        #print(eig)
        return eig
    
        
    def SQ(self, alpha, N, d):
        # generate samples from the prior
        theta = self.prior(N, self.seed)
        #print("Theta",theta)
        # evaluate the model
        G = self.eval_model(theta, d)
        #print("G",G)
        y_dim = np.size(G, axis = 1)
        #print(y_dim)
        
        cov = np.identity(y_dim)*self.std_noise ** 2
        
        #generate noise samples (REGULAR)
        noise_rng = np.random.default_rng(self.seed)
        mean = np.zeros(y_dim)
        epsilon = noise_rng.multivariate_normal(mean,cov,size = N)
        #print("Epsilon",epsilon)
        
        #generate noise samples (CONSTANT NOISE)
        #noise_rng = np.random.default_rng(self.seed)
        #one_epsilon = noise_rng.normal(0, self.std_noise, (N,1))
        #epsilon = np.repeat(one_epsilon,y_dim, axis = 1)
        #print("Epsilon",epsilon)
        
        Y = G + epsilon
        #print("Y", Y)
        
        # evaluate log likelihood
        #logpdf = multivariate_normal.logpdf(epsilon,mean=None,cov=cov)
        #print("logg",logpdf)
        #sum_part1 = np.sum(logpdf)/N
        #print(sum_part1)
        
        #evaluate evidence
        differ = Y[:,np.newaxis,:] - G[np.newaxis, :, :]
        #print("dif",differ)
        evalpdf = np.exp(-0.5 * np.sum(differ**2, axis=2)/self.std_noise/self.std_noise)/((2 * np.pi * self.std_noise * self.std_noise) ** (y_dim/2))
        evallogpdf = (-0.5 * np.sum(differ**2, axis=2)/self.std_noise/self.std_noise) - np.log((2 * np.pi * self.std_noise * self.std_noise)) * (y_dim/2) 
        
        part1 = np.sum(evallogpdf*evalpdf, axis = 1)/N
    
        evidence = np.sum(evalpdf, axis = 1)/N
        
        util = part1/evidence - np.log(evidence)
        
        #define funciton with gamma
        def fxn(gam):
            f = -gam - util
            f[f < 0] = 0
            return gam + (1 / (1 - alpha)) * np.sum(f) / N
        
        #optimize over gamma
        opt = minimize(fxn, -util[0])

        sq = opt.fun
        #print(sq)
        return -sq
    

    def SQ_some_reuse(self, alpha, N, M, d):
        # generate samples from the prior for Y samples
        thetaN = self.prior(N, self.seed)
        # evaluate the model
        GN = self.eval_model(thetaN, d)
        y_dim = np.size(GN, axis = 1)
        #print(y_dim)
        
        #generate samples from the prior for use in KL divergence
        GM = np.zeros((N,M,y_dim))
        for i in np.arange(N):
            #theta = self.prior(M-1,self.seed)
            thetaM = self.prior(M,self.seed+1+i)
            #print(theta.shape)
            #print(thetaN[i])
            #theta = np.concatenate((theta, np.array([thetaN[i]])),axis = 0)
            GM[i, :,:] = self.eval_model(thetaM,d)
        
        
        cov = np.identity(y_dim)*self.std_noise ** 2
        
        #generate noise samples (REGULAR)
        noise_rng = np.random.default_rng(self.seed)
        mean = np.zeros(y_dim)
        epsilon = noise_rng.multivariate_normal(mean,cov,size = N)
        
        Y = GN + epsilon
        #print(np.shape(Y))
        Y = Y[:,np.newaxis,:]
        #print(np.shape(Y))
        Ystack = np.repeat(Y, M, axis = 1)
        #print("Y", Y)
        
        #evaluate evidence
        differ = Ystack - GM
        #print("dif",differ)
        #print(np.shape(differ))
        evalpdf = np.exp(-0.5 * np.sum(differ**2, axis=2)/self.std_noise/self.std_noise)/((2 * np.pi * self.std_noise * self.std_noise) ** (y_dim/2))
        evallogpdf = (-0.5 * np.sum(differ**2, axis=2)/self.std_noise/self.std_noise) - np.log((2 * np.pi * self.std_noise * self.std_noise)) * (y_dim/2) 
        
        part1 = np.sum(evallogpdf*evalpdf, axis = 1)/M
    
        evidence = np.sum(evalpdf, axis = 1)/M
        
        util = part1/evidence - np.log(evidence)
        
        #define funciton with gamma
        def fxn(gam):
            f = -gam - util
            f[f < 0] = 0
            return gam + (1 / (1 - alpha)) * np.sum(f) / N
        
        #optimize over gamma
        opt = minimize(fxn, -util[0])

        sq = opt.fun
        #print(sq)
        return -sq

    def SQ_no_reuse(self, alpha, N, M, L, d):
        # generate samples from the prior for Y samples
        thetaN = self.prior(N, self.seed)
        # evaluate the model
        GN = self.eval_model(thetaN, d)
        y_dim = np.size(GN, axis = 1)
        #print(y_dim)
        
        #generate samples from the prior for use in KL divergence and the evidence
        GM = np.zeros((N,M,y_dim))
        GL = np.zeros((N,L,y_dim))
        for i in np.arange(N):
            thetaM = self.prior(M,self.seed+1+i)
            GM[i, :,:] = self.eval_model(thetaM,d)
            thetaL = self.prior(L,self.seed+N+1+i)
            GL[i, :,:] = self.eval_model(thetaL,d)
        
        cov = np.identity(y_dim)*self.std_noise ** 2
        
        #generate noise samples (REGULAR)
        noise_rng = np.random.default_rng(self.seed)
        mean = np.zeros(y_dim)
        epsilon = noise_rng.multivariate_normal(mean,cov,size = N)
        
        Y = GN + epsilon
        #print(np.shape(Y))
        Y = Y[:,np.newaxis,:]
        #print(np.shape(Y))
        YstackM = np.repeat(Y, M, axis = 1)
        YstackL = np.repeat(Y, L, axis = 1)
        
        #evaluate evidence
        differM = YstackM - GM
        differL = YstackL - GL
        evalpdfM = np.exp(-0.5 * np.sum(differM**2, axis=2)/self.std_noise/self.std_noise)/((2 * np.pi * self.std_noise * self.std_noise) ** (y_dim/2))
        evallogpdfM = (-0.5 * np.sum(differM**2, axis=2)/self.std_noise/self.std_noise) - np.log((2 * np.pi * self.std_noise * self.std_noise)) * (y_dim/2) 
        evalpdfL = np.exp(-0.5 * np.sum(differL**2, axis=2)/self.std_noise/self.std_noise)/((2 * np.pi * self.std_noise * self.std_noise) ** (y_dim/2))
        
        part1 = np.sum(evallogpdfM*evalpdfM, axis = 1)/M
    
        evidence = np.sum(evalpdfL, axis = 1)/L
        
        util = part1/evidence - np.log(evidence)
        
        #define funciton with gamma
        def fxn(gam):
            f = -gam - util
            f[f < 0] = 0
            return gam + (1 / (1 - alpha)) * np.sum(f) / N
        
        #optimize over gamma
        opt = minimize(fxn, -util[0])

        sq = opt.fun
        #print(sq)
        return -sq

    def y_gen_theta(self, N, d):
        # generate samples from the prior
        theta = self.prior(N, self.seed)
        #print("Theta",theta)
        # evaluate the model
        G = self.eval_model(theta, d)
        #print("G",G)
        y_dim = np.size(G, axis = 1)
        #print(y_dim)
        
        cov = np.identity(y_dim)*self.std_noise ** 2
        
        #generate noise samples (REGULAR)
        noise_rng = np.random.default_rng(self.seed)
        mean = np.zeros(y_dim)
        epsilon = noise_rng.multivariate_normal(mean,cov,size = N)
        #print("Epsilon",epsilon)
        
        Y = G #+ epsilon
        #print("Y", Y)
        
        # evaluate log likelihood
        #logpdf = multivariate_normal.logpdf(epsilon,mean=None,cov=cov)
        #print("logg",logpdf)
        #sum_part1 = np.sum(logpdf)/N
        #print(sum_part1)
        
        #evaluate evidence
        differ = Y[:,np.newaxis,:] - G[np.newaxis, :, :]
        #print("dif",differ)
        evalpdf = np.exp(-0.5 * np.sum(differ**2, axis=2)/self.std_noise/self.std_noise)/((2 * np.pi * self.std_noise * self.std_noise) ** (y_dim/2))
        evallogpdf = (-0.5 * np.sum(differ**2, axis=2)/self.std_noise/self.std_noise) - np.log((2 * np.pi * self.std_noise * self.std_noise)) * (y_dim/2) 
        
        part1 = np.sum(evallogpdf*evalpdf, axis = 1)/N
    
        evidence = np.sum(evalpdf, axis = 1)/N
        
        util = part1/evidence - np.log(evidence)
        

        return theta, util
    
    def utils(self, N, d):
        # generate samples from the prior
        theta = self.prior(N, self.seed)
        G = self.eval_model(theta, d)
        #print("G",G)
        y_dim = np.size(G, axis = 1)
        #print(y_dim)
        
        cov = np.identity(y_dim)*self.std_noise ** 2
        
        #generate noise samples (REGULAR)
        noise_rng = np.random.default_rng(self.seed)
        mean = np.zeros(y_dim)
        epsilon = noise_rng.multivariate_normal(mean,cov,size = N)
        #print("Epsilon",epsilon)
        
        Y = G + epsilon
        #print("Y", Y)
        
        # evaluate log likelihood
        #logpdf = multivariate_normal.logpdf(epsilon,mean=None,cov=cov)
        #print("logg",logpdf)
        #sum_part1 = np.sum(logpdf)/N
        #print(sum_part1)
        
        #evaluate evidence
        differ = Y[:,np.newaxis,:] - G[np.newaxis, :, :]
        #print("dif",differ)
        evalpdf = np.exp(-0.5 * np.sum(differ**2, axis=2)/self.std_noise/self.std_noise)/((2 * np.pi * self.std_noise * self.std_noise) ** (y_dim/2))
        evallogpdf = (-0.5 * np.sum(differ**2, axis=2)/self.std_noise/self.std_noise) - np.log((2 * np.pi * self.std_noise * self.std_noise)) * (y_dim/2) 
        
        part1 = np.sum(evallogpdf*evalpdf, axis = 1)/N
    
        evidence = np.sum(evalpdf, axis = 1)/N
        
        util = part1/evidence - np.log(evidence)
        
        return util
    
    def utils2(self, N, d):
        theta = self.prior(N, self.seed)
        G = self.eval_model(theta, d)

        y_dim = G.shape[1]
        sigma2 = self.std_noise**2

        noise_rng = np.random.default_rng(self.seed)
        epsilon = noise_rng.normal(0, self.std_noise, size=(N, y_dim))
        Y = G + epsilon

        from scipy.spatial.distance import cdist
        sqdist = cdist(Y, G, metric="sqeuclidean")

        log_const = np.log(2*np.pi*sigma2)*(y_dim/2)

        evalpdf = np.exp(-0.5 * sqdist / sigma2 - log_const)
        evallogpdf = -0.5 * sqdist / sigma2 - log_const

        evidence = evalpdf.mean(axis=1)
        part1 = (evallogpdf * evalpdf).mean(axis=1)

        util = part1 / evidence - np.log(evidence)

        return util
    
    def utils_some_reuse(self, N, M, d):
        # generate samples from the prior for Y samples
        thetaN = self.prior(N, self.seed)
        # evaluate the model
        GN = self.eval_model(thetaN, d)
        y_dim = np.size(GN, axis = 1)
        #print(y_dim)
        
        #generate samples from the prior for use in KL divergence
        GM = np.zeros((N,M,y_dim))
        for i in np.arange(N):
            #theta = self.prior(M-1,self.seed)
            thetaM = self.prior(M,self.seed+1+i)
            #print(theta.shape)
            #print(thetaN[i])
            #theta = np.concatenate((theta, np.array([thetaN[i]])),axis = 0)
            GM[i, :,:] = self.eval_model(thetaM,d)
        
        
        cov = np.identity(y_dim)*self.std_noise ** 2
        
        #generate noise samples (REGULAR)
        noise_rng = np.random.default_rng(self.seed)
        mean = np.zeros(y_dim)
        epsilon = noise_rng.multivariate_normal(mean,cov,size = N)
        
        Y = GN + epsilon
        #print(np.shape(Y))
        Y = Y[:,np.newaxis,:]
        #print(np.shape(Y))
        Ystack = np.repeat(Y, M, axis = 1)
        #print("Y", Y)
        
        #evaluate evidence
        differ = Ystack - GM
        #print("dif",differ)
        #print(np.shape(differ))
        evalpdf = np.exp(-0.5 * np.sum(differ**2, axis=2)/self.std_noise/self.std_noise)/((2 * np.pi * self.std_noise * self.std_noise) ** (y_dim/2))
        evallogpdf = (-0.5 * np.sum(differ**2, axis=2)/self.std_noise/self.std_noise) - np.log((2 * np.pi * self.std_noise * self.std_noise)) * (y_dim/2) 
        
        part1 = np.sum(evallogpdf*evalpdf, axis = 1)/M
    
        evidence = np.sum(evalpdf, axis = 1)/M
        
        util = part1/evidence - np.log(evidence)
        
        return util
    
    def utils_no_reuse(self, N, M, L, d):
        # generate samples from the prior for Y samples
        thetaN = self.prior(N, self.seed)
        # evaluate the model
        GN = self.eval_model(thetaN, d)
        y_dim = np.size(GN, axis = 1)
        #print(y_dim)
        
        #generate samples from the prior for use in KL divergence and the evidence
        GM = np.zeros((N,M,y_dim))
        GL = np.zeros((N,L,y_dim))
        for i in np.arange(N):
            thetaM = self.prior(M,self.seed+1+i)
            GM[i, :,:] = self.eval_model(thetaM,d)
            thetaL = self.prior(L,self.seed+N+1+i)
            GL[i, :,:] = self.eval_model(thetaL,d)
        
        cov = np.identity(y_dim)*self.std_noise ** 2
        
        #generate noise samples (REGULAR)
        noise_rng = np.random.default_rng(self.seed)
        mean = np.zeros(y_dim)
        epsilon = noise_rng.multivariate_normal(mean,cov,size = N)
        
        Y = GN + epsilon
        #print(np.shape(Y))
        Y = Y[:,np.newaxis,:]
        #print(np.shape(Y))
        YstackM = np.repeat(Y, M, axis = 1)
        YstackL = np.repeat(Y, L, axis = 1)
        
        #evaluate evidence
        differM = YstackM - GM
        differL = YstackL - GL
        evalpdfM = np.exp(-0.5 * np.sum(differM**2, axis=2)/self.std_noise/self.std_noise)/((2 * np.pi * self.std_noise * self.std_noise) ** (y_dim/2))
        evallogpdfM = (-0.5 * np.sum(differM**2, axis=2)/self.std_noise/self.std_noise) - np.log((2 * np.pi * self.std_noise * self.std_noise)) * (y_dim/2) 
        evalpdfL = np.exp(-0.5 * np.sum(differL**2, axis=2)/self.std_noise/self.std_noise)/((2 * np.pi * self.std_noise * self.std_noise) ** (y_dim/2))
        
        part1 = np.sum(evallogpdfM*evalpdfM, axis = 1)/M
    
        evidence = np.sum(evalpdfL, axis = 1)/L
        
        util = part1/evidence - np.log(evidence)
        
        return util
    











