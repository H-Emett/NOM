######################################
# Import                             #
######################################

import torch
import torch.nn as nn
from torch.nn import Module, ModuleList, Sequential, Linear, ReLU, LeakyReLU, Tanh, Sigmoid, SiLU, GELU, ELU, Softplus
from torch import Tensor, tensor

from Library_utils import *
from typing import Union, Callable

######################################
# Linear Neural Network              #
######################################

activation_dict = {
    "relu": ReLU(),
    "leaky_relu": LeakyReLU(),
    "tanh": Tanh(),
    "sigmoid": Sigmoid(),
    "silu": SiLU(), 
    "gelu": GELU(),
    "elu": ELU(),
    "softplus": Softplus(),
}

class HyperparametersNN:
    def __init__(self, params: dict, device = 'cuda' if torch.cuda.is_available() else 'cpu'):
        
        self.k = params["k"]
        self.depth = params["depth"]
        self.width = params["width"]
        self.name_activation = params["name_activation"]

        self.device = device
    def __call__(self):
        return [self.k, self.width, self.depth, self.name_activation]
    def __str__(self):
        return str(self())
        
class MLP(Module):
    def __init__(self, input_dims: int, output_dims: int, depth: int, hidden_dim: int, activation: Module):
        super().__init__()
        layers = []

        in_features = input_dims
        for _ in range(depth):
            layers.append(Linear(in_features, hidden_dim))
            layers.append(activation)
            in_features = hidden_dim

        layers.append(Linear(in_features, output_dims))

        self.model = Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        x = self.model(x)
        return x

class LinearNN(Module):
    name_model = "LinearNN"
    def __init__(self, dim : int, dim_p : int,  hyperparameters_nn: HyperparametersNN) -> None:
        super(LinearNN, self).__init__()
        k,width, depth, name_activation = hyperparameters_nn()
        activation = activation_dict[name_activation]
        self.encoder = Linear(dim, k, bias=False)
        self.trunk  = Linear(k, k, bias=False)
        self.branch = Linear(k, dim, bias=False)
        
    def forward(self, x: Tensor, p: Tensor) -> Tensor:
        y = self.encoder(x)
        y = self.trunk(y)
        y = self.branch(y)
        return y
        
    def fun(self, p: Tensor) -> Callable:
        def fun_nn(x: Tensor):
            return self.forward(x, p)
        return fun_nn
    
class LDOnet(Module):
    name_model = "LDOnet"
    def __init__(self, dim : int, dim_p : int,  hyperparameters_nn: HyperparametersNN) -> None:
        super(LDOnet, self).__init__()
        k,width, depth, name_activation = hyperparameters_nn()
        activation = activation_dict[name_activation]
        
        self.trunk = nn.ModuleList([MLP(dim_p, dim, depth, width, activation) for _ in range(k) ])
        self.branch = nn.ModuleList([MLP(dim_p, dim, depth, width, activation) for _ in range(k)])
        
        self.save_trunks  = None
        self.save_branchs = None
        self.save_index = {}
        self.p_list_index = None

    def forward_precompute(self, x: Tensor,  trunks_out: Tensor, branchs_out: Tensor) -> Tensor:
        #x shape : (batch_size, rank_size ,dim_size)
        coefficients = torch.sum(x* trunks_out, dim= 2, keepdim=True)
        return  torch.sum(coefficients * branchs_out, dim=1)

    def precompute_index_p(self, list_p: list[Tensor]) -> None :
        for i in range(len(list_p)):
            self.save_index[tensor_to_hash(list_p[i])] = i
            
    def precompute_list_p(self, list_p: list[Tensor]) :
        # Precompute the trunk and the branch for each parameter of list_p
        p = torch.stack(list_p, dim = 0)
        self.save_trunks  = torch.stack([trunk(p) for trunk in self.trunk], dim=1)
        self.save_branchs = torch.stack([branch(p) for branch in self.branch], dim=1)
        
    def reset_p(self):
        self.save_trunks  = None
        self.save_branchs = None
        self.p_list_index  = None
        
    def forward(self, x: Tensor, p: Tensor) -> Tensor:
        self.p_list_index = [self.save_index[tensor_to_hash(p[i])] for i in range(len(p))]
        return self.forward_precompute(x,  self.save_trunks[ self.p_list_index], self.save_branchs[ self.p_list_index])
        
    def fun(self, p: Tensor) -> Callable:
        # forward without precompute
        trunks_out = torch.stack([trunk(p) for trunk in self.trunk], dim=1)
        branchs_out = torch.stack([branch(p) for branch in self.branch], dim=1)
        
        return lambda x : self.forward_precompute(x, trunks_out, branchs_out)

neural_networks_dict = {"LDOnet":LDOnet , "LinearNN": LinearNN}

######################################
#Create/ Load neural network         #
######################################


def create_load_neural_network(model: Module, hyperparameters_nn: object, parameters_data: object, PDEs: object, path_nn: Union[None, str] = None) -> list[str, Module]:
    if path_nn == None:
        path_nn = os_path.join(src_data,model.name_model+"_"+ generate_hash_key("PDE_"+str(PDEs)+"_with_"+str(parameters_data)+"_weights_"+str(hyperparameters_nn))+".pth")
    if os_path.isfile(path_nn):
        neural_network = model(dim = PDEs.U.dim(), dim_p = PDEs.parameters_pde.dim_p, hyperparameters_nn = hyperparameters_nn).to(torch.double)
        neural_network.load_state_dict(torch.load(path_nn))
        neural_network.train()
        print("Already exist")
    else:
        neural_network = model(dim = PDEs.U.dim(),dim_p = PDEs.parameters_pde.dim_p, hyperparameters_nn = hyperparameters_nn ).to(dtype = torch.double, device = hyperparameters_nn.device)
        neural_network.train()
        print("Neural network created")
    return path_nn, neural_network

######################################
# NN matrix                          #
######################################


def nn_to_array(model: Module, p: Tensor) -> Tensor:
    p = p.clone().to(dtype = torch.double)[None, :]
    if model.name_model == "LDOnet":
        trunk = model.trunk
        trunk_l = [k(p).squeeze() for k in trunk]
        mat_trunk = torch.stack(trunk_l)

        branch = model.branch
        branch_l = [d(p).squeeze() for d in branch]
        mat_branch = torch.stack(branch_l).T
        mat_encoder = torch.eye(mat_branch.shape[0], dtype = torch.double)
        
    elif model.name_model == "LinearNN":
        mat_encoder = model.encoder.weight.data
        mat_branch = model.branch.weight.data
        mat_trunk = model.trunk.weight.data
    A = mat_branch @ mat_trunk @ mat_encoder
    return A.detach()

######################################
# Testing   NN                       #
######################################

def fun_NN(model: Module, b: Tensor, p : Union[None, Tensor] = None) -> Tensor:
    b = b[None, :]
    if p ==None: 
        return model(b)
        
    p = torch.tensor(p, dtype = torch.double)[None, :]
    m = model.fun(p)
    return m(b)