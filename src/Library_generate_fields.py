######################################
# Import                             #
######################################
import firedrake as fd

import numpy as np
from scipy.spatial.distance import cdist
from scipy.linalg import cholesky

import gc                                               #garbage collect
from tqdm import tqdm

from typing import Union, Callable
######################################
# Create Random Field                #
######################################

class SAMPLE_grf:
    name = "GRF"
    def __init__(self,V: Union[fd.FunctionSpace, fd.VectorFunctionSpace], parameters: dict):
        """
        Takes (fd.FunctionSpace or fd.VectorFunctionSpace) V and (dict) parameters and compute L for Gaussian random field with cholesky 
        Args:
            V (fd.FunctionSpace or fd.VectorFunctionSpace): Function Space (vector or scalar)
            parameters (dict): parameters for the GRF example : {"sigma": float, "m": Union[float, list[float]], "l": float}
        """
        mesh = V.mesh()
    
        # Get coordinates
        W = fd.VectorFunctionSpace(mesh, V.ufl_element().family(), V.ufl_element().degree())
        coords = fd.assemble(fd.__future__.interpolate(mesh.coordinates, W)).dat.data_ro
        self.len_ = coords.shape[0]
        
        # Build the squared exponential covariance matrix
        def squared_exp_kernel(x, y, sigma, ell):
            d2 = cdist(x, y, 'sqeuclidean')
            return sigma**2 * np.exp(-d2 / (2 * ell**2))
    
        K = squared_exp_kernel(coords, coords , parameters["sigma"], parameters["l"])
        self.L = cholesky(K + 1e-10 * np.eye(self.len_), lower=True)
        self.m = parameters["m"]
        self.V = V
        self.dim = V.value_size
        
    def __call__(self, seed: int) -> fd.Function:
        """
        Takes a (int) seed and returns a  (fd.Function) f within the distribution of parameters
        Args:
            seed (int) : seed to compute z
        Returns
            f (fd.Function): such thaht vect{f} = Lz 
        """
        f = fd.Function(self.V)
        f.rename(str(seed))
        np.random.seed(seed)
        if self.dim == 1:
            z = np.random.randn(self.len_)                
            f.dat.data[:] = self.L @ z + self.m
        else:
            seeds = np.random.randint(low=0, high=2**31 - 1, size=self.dim)
            for  i in range(self.dim):
                np.random.seed(seeds[i])
                z = np.random.randn(self.len_)
                f.dat.data[...,i] = self.L @ z + self.m[i]
        return f
        
def generate_GRF_field(V: Union[fd.FunctionSpace, fd.VectorFunctionSpace], parameters_data: object) -> list[fd.Function]:
    """
    Takes (fd.FunctionSpace or fd.VectorFunctionSpace) V and (dict) parameters_data and returns (list[fd.Function]) fields, the random fields associeted to parameters_data.
    Args:
        V (fd.FunctionSpace or fd.VectorFunctionSpace):
        parameters_data (object): parameters grf and N and seed and k_garbage_collect
    Returns:
        fields (list[fd.Function]): N function within the distribution of parameters grf 
    """
    N, seed_init, k_garbage_collect = parameters_data.N, parameters_data.seed, parameters_data.k_garbage_collect
    parameters_grf = parameters_data.parameters
    sample_grf = SAMPLE_grf(V, parameters = parameters_grf)
    
    print("Generating fields")
    fields = []
    seeds = np.random.randint(low=0, high=2**31 - 1, size=N)
    for k in tqdm(range(N)):
        seed = seeds[k]
        f = sample_grf(seed=seed)
        fields.append(f)
        if k % k_garbage_collect == 0:
            gc.collect()
        
    return fields