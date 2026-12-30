import numpy as np
import torch
import torch.optim as optim
from src.net import Net


# priors
def GaussianPrior(m_prior, var_prior):
    def prior(num_samples, seed):
        prior_rng = np.random.default_rng(seed)
        prior_samples = prior_rng.normal(m_prior,np.sqrt(var_prior),num_samples)
        return np.reshape(prior_samples, (1, -1)).T
    return prior

def UniformPrior(a,b):
    def prior(num_samples,seed):
        prior_rng = np.random.default_rng(seed)
        prior_samples = prior_rng.uniform(a,b,num_samples)
        return np.reshape(prior_samples, (1, -1)).T
    return prior


def BuildingPrior(building_num):
    # read in buildings
    idx_building = building_num
    buildings = open(f'./buildings(1)/buildings_{idx_building} (1).txt')
    buildings = buildings.readlines()[1:]
    buildings = [[float(b) for b in building.split()] for building in buildings]
    buildings = np.array(buildings)
    def prior(num_samples,seed):
        prior_rng = np.random.default_rng(seed)
        prior_samples_x = prior_rng.uniform(0,1,num_samples)
        prior_samples_y = prior_rng.uniform(0,1,num_samples)
        loc = np.concatenate((np.reshape(prior_samples_x,(-1,1)), np.reshape(prior_samples_y, (-1,1))), axis = 1)
        for i, xy in enumerate(loc):
            needs_check = True
            while needs_check:
                needs_check = False
                for b in buildings:
                    if((xy[0]>= b[0]) and (xy[0] <= b[2]) and (xy[1]>= b[1]) and (xy[1] <= b[3])):
                        loc[i, 0] = prior_rng.uniform(0,1)
                        loc[i, 1] = prior_rng.uniform(0,1)
                        #a = prior_rng.uniform(0,1)
                        #loc[i, 0] = a
                        #loc[i, 1] = a
                        xy = loc[i,:]
                        needs_check = True
        return loc 
    return prior
        


#-------------------------------------------------------------------------------------------------------------------------

# models
def GaussianModel(theta,d):
    return theta * d

def TestModel_1D(theta, d):
    return theta ** 3 * d ** 2 + theta * np.exp(-np.abs(0.2-d))

def BuildingModel(building_num): #use this one for OED (one location, many thetas)
        # read in buildings
    idx_building = building_num
    buildings = open(f'./buildings(1)/buildings_{idx_building} (1).txt')
    buildings = buildings.readlines()[1:]
    buildings = [[float(b) for b in building.split()] for building in buildings]
    buildings = np.array(buildings)
    
    if torch.cuda.is_available():
        dev = 'cuda:0'
    else:
        dev = 'cpu'
    device = torch.device(dev)
    dtype = torch.float32

    net = Net(buildings).to(dtype).to(device)

    net = torch.load(
        f'./buildings(1)/diff_net_buildings_{idx_building} (1).pt', 
        map_location=torch.device('cpu'),
        weights_only=False
    )
    
    def model(theta,d):
        num_samples = np.size(theta, axis = 0)
        #theta = np.reshape(theta, (-1, 2))
        d = np.reshape(d, (-1, 2))
        d_dim = np.size(d, axis = 0)
        #print(d_dim)
        #print(d.shape)
        Input = np.zeros((num_samples*d_dim, 4))
        Input[:, :2] = np.tile(theta, (d_dim, 1)) #source location 
        for i in np.arange(d_dim):
            Input[i*num_samples:(i+1)*num_samples, 2:] = np.repeat(np.reshape(d[i,:], (1, -1)), num_samples, axis = 0) #sensor location (design variable)
        #print(Input)
        I_nput = torch.from_numpy(Input).to(dtype)
        pred = net(I_nput).detach().cpu().double().numpy()
        pred = np.reshape(pred, (num_samples, d_dim), order="F")
        #print(pred)
        return pred
    return model

def BuildingModel2(building_num): # use this one for running the model (one theta, many locations)
        # read in buildings
    idx_building = building_num
    buildings = open(f'./buildings(1)/buildings_{idx_building} (1).txt')
    buildings = buildings.readlines()[1:]
    buildings = [[float(b) for b in building.split()] for building in buildings]
    buildings = np.array(buildings)
    
    if torch.cuda.is_available():
        dev = 'cuda:0'
    else:
        dev = 'cpu'
    device = torch.device(dev)
    dtype = torch.float32

    net = Net(buildings).to(dtype).to(device)

    net = torch.load(
        f'./buildings(1)/diff_net_buildings_{idx_building} (1).pt', 
        map_location=torch.device('cpu'),
        weights_only=False
    )
    
    def model(theta,d):
        theta = np.tile(theta, (len(d),1))
        num_samples = np.size(theta, axis = 0)
        print(num_samples)
        Input = np.zeros((num_samples, 4))
        Input[:, :2] = theta #source location
        Input[:, 2:] = d #sensor location (design variable)
        #print(Input)
        I_nput = torch.from_numpy(Input).to(dtype)
        pred = net(I_nput).detach().cpu().double().numpy()
        return pred
    return model
