######################################
# Import                             #
######################################

import firedrake as fd
from firedrake.ml.pytorch import from_torch, to_torch

import numpy as np
from tqdm import tqdm
import torch
import random

from torch.utils.data import Dataset, DataLoader

from Library_generate_fields import *
from Library_utils import *

from typing import Union

######################################
#  Class                             #
######################################

class ParametersResiduals:
    def __init__(self, n_field, n_residuals, parameters, type_, name = "exp_residuals", seed : int = 2003 ):
        self.n_field = n_field
        self.n_residuals = n_residuals
        self.parameters = parameters
        self.type_ = type_
        self.name = name
        self.seed = seed
    def __str__(self):
        return self.name + "_n_res_" +str(self.n_residuals) +"_n_field_" + str(self.n_field) + "_grf_field_" + str(self.parameters)+"_method_"+self.type_
        

class ParametersDATA:
    def __init__(self, type_data : str , N : int , batch_size : int = 0 , parameters : dict = {}, seed : int = 2025, k_garbage_collect : int = 100):
        self.N = N
        self.batch_size = batch_size
        self.parameters = parameters
        self.seed = seed
        self.k_garbage_collect = k_garbage_collect
        self.type_data = type_data
        
    def __str__(self):
        return "N_"+str(self.N)+"field"+generate_hash_key(str(self.parameters), 5)+"_seed_"+str(self.seed)

class ParametersPARAMETERS:
    def __init__(self, seeds : list , parameters : dict, class_):
        self.seeds = seeds
        self.class_ = class_
        self.parameters = parameters
        self.U = None

    def generate(self):
        list_fun = []
        sample_grf = SAMPLE_grf(self.U, parameters = self.parameters)
        for seed in self.seeds:
            list_fun.append([sample_grf(seed=seed)])
        return list_fun

    def __str__(self):
        return "generate_p:"+self.class_.name+f"{str(self.parameters)}"
        
class DatasetML(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]

######################################
#  Generate Residuals                #
######################################


def generate_load_residuals(fields: list[fd.Function], PDEs: object, parameters_generate_res: ParametersResiduals, parameters_residuals: ParametersDATA) -> list[fd.Function]:
    """
    Takes (list[fd.Function]) fields, (ClassPDEs) PDEs, (ParametersResiduals) parameters_generate_res, (ParametersDATA) parameters_residuals and returns (list[fd.Function]) fields_residuals.
    Args:
        fields (list[fd.Function]): initial input to generate the residuals
        PDEs (ClassPDEs): a PDE
        parameters_generate_res (ParametersResiduals) : parameters to generate the residuals (n_field, type_, n_residuals, str)
        parameters_residuals (ParametersDATA) : parameters to generate the residuals (N)
    Returns:
        fields_residuals (list[fd.Function]): a list of residuals generated from PDEs 
    """
    random.seed(parameters_generate_res.seed)
    path_residuals = os_path.join(src_data,"Residuals_"+generate_hash_key(str(PDEs) + str(parameters_generate_res))+".h5")
    
    if not os_path.isfile(path_residuals):
        parameters_pde = PDEs.parameters_pde
        fields_residuals = []
        print("Generating residuals")
        
        with fd.CheckpointFile(path_residuals, 'w') as afile:
            afile.save_mesh(PDEs.mesh)
            for i_p in range(parameters_pde.l):
                p = parameters_pde.i_to_p(i_p)
                
                print(f"Param: {i_p+1}/{parameters_pde.l}")
                list_res = []
                def fun_id(x):
                    list_res.append(x)
                    return x
                for f in tqdm(random.sample(fields, parameters_generate_res.n_field)):
                        solver = fd.LinearSolver(PDEs.list_A[i_p],
                                              solver_parameters={
                                                  # FGMRES important
                                                  "ksp_type": parameters_generate_res.type_,
                                                  "pc_type": "python",
                                                  "pc_python_type": "Library_preconditioning_nn.PC",
                                                  #"ksp_monitor_true_residual": None,
                                                  "ksp_max_it": parameters_generate_res.n_residuals
                                              },
                                              appctx={"T": fun_id})
                        try:
                            u_init = fd.Function(PDEs.U)
                            solver.solve(u_init, PDEs.co_fun(f))
                        except:
                            pass
                            
            
                print("Converting residuals vect_co_f -> f")
                fields_exp_res = []
                for vect_co_f_res in tqdm(list_res):
                    f_res = from_torch(vect_co_f_res,PDEs.U.dual()).riesz_representation()
                    f_res = fd.assemble(f_res/fd.norm(f_res))
                    fields_exp_res.append(f_res)
                
                print("Saving residuals")
                for i,f_res in tqdm(list(enumerate(fields_exp_res))):
                    f_res.rename("res_"+ str(i_p) +"_" +str(i))
                    fields_residuals.append(f_res)
                    afile.save_function(f_res)
        return fields_residuals
    else:
        print("Extracting fields res")
        fields_residuals = []
        N, l  = parameters_residuals.N, PDEs.parameters_pde.l
        with fd.CheckpointFile(path_residuals, 'r') as afile:
            mesh = afile.load_mesh(PDEs.mesh.name)
            params = PDEs.parameters_pde.list_params
            for i_p, p in enumerate(params):
                print(f"Param: {i_p+1}/{l}")
                for i in tqdm(range(N)):
                    name = "res_"+ str(i_p) +"_"+str(i)
                    nf = afile.load_function(mesh, name)
                    f = fd.Function(PDEs.U ) #.interpolate(nf)
                    f.dat.data[:] = nf.dat.data[:]
                    f.rename(name)
                    fields_residuals.append(f)
        return fields_residuals

######################################
# Create Load Dataset                #
######################################

def create_load_fields_mesh(parameters_data: ParametersDATA, mesh: fd.Mesh, U: Union[fd.FunctionSpace, fd.VectorFunctionSpace], parameters_function_space: object,  path: Union[None, str] = None) -> list[fd.Function]:
    """
    Takes (ParametersDATA) parameters_data, (fd.Mesh) mesh, (fd.FunctionSpace or fd.VectorFunctionSpace) U, (ParametersFunctionSpace) parameters_function_space, (str) path and returns (list[fd.Function]) fields.
    Args:
        parameters_data (ParametersDATA): parameters of the dataset
        mesh (fd.Mesh): mesh
        U (fd.FunctionSpace or fd.VectorFunctionSpace): Function space, scalars or vectors
        parameters_function_space (ParametersFunctionSpace): parameters of the function space
        path (str): path to the the fields
    Returns:
        fields (list[fd.Function]): list of functions generated within the distibution of parameters_data with GRF
    """
    if path == None:
        path = os_path.join(src_fields,"Fields_"+generate_hash_key(mesh.name+"_"+str(parameters_data)+"_functions_"+str(parameters_function_space))+".h5")
        
    if os_path.isfile(path):
        print("Extracting fields")
        fields = []
        with fd.CheckpointFile(path, 'r') as afile:
            mesh = afile.load_mesh(mesh.name)                
            for i in tqdm(range(parameters_data.N)):
                nf = afile.load_function(mesh, str(i))
                f = fd.Function(U) #.interpolate(nf)
                f.dat.data[:] = nf.dat.data[:]
                fields.append(f)
    else:
        fields = generate_GRF_field(U, parameters_data)
        with fd.CheckpointFile(path, 'w') as afile:
            print("Save field")
            afile.save_mesh(mesh)
            for i,f in tqdm(list(enumerate(fields))):
                f.rename(str(i))
                afile.save_function(f)
    return fields
    

def create_load_dataset(fields: list[fd.Function], parameters_data: ParametersDATA, PDEs: object, seed: int) -> DatasetML:
    """
    Takes (list[fd.Function]) fields,(ParametersDATA) parameters_data, (ClassPDEs) PDEs and (int) seed and returns (DatasetML) Dataset.
    Args:
        fields (list[fd.Function]): Input f
        parameters_data (ParametersDATA): parameters of the Dataset (N, type_data)
        PDEs (ClassPDEs): a PDE (str, parameters_pde, solv, co_fun)
        seed (int) : a seed
    Returns:
        Dataset (DatasetML) : A dataset (f, co_f, solution(PDE,p,f), p)
    """
    path = os_path.join(src_data,"Dataset_"+generate_hash_key(str(PDEs)+"_fields_dataset_Batch_"+str(parameters_data))+".dat")
    
    if os_path.isfile(path):
        print("Extracting dataset")
        dataset  = torch.load(path, weights_only = False)
    else:
        random.seed(seed)
        print("Generating dataset")
        dataset = []
        parameters_pde = PDEs.parameters_pde
        
        if parameters_data.type_data == "field" or parameters_data.type_data == "test":
            n_fields = parameters_data.N
        if parameters_data.type_data == "res":
            n_fields = parameters_data.N*parameters_pde.l
        list_fields = random.sample(fields, n_fields)
        for f in tqdm(list_fields):
            torch_f = to_torch(f)
            torch_co_f = to_torch(PDEs.co_fun(f))
            name = f.name()
        
            if parameters_data.type_data == "field" or parameters_data.type_data == "test":
                for i_p in range(parameters_pde.l):
                    dataset.append((torch_f, torch_co_f, to_torch(PDEs.solv(f, i_p)), parameters_pde.i_to_p_tensor(i_p)))
            if parameters_data.type_data == "res":
                i_p = int(name.split('_')[1])
                dataset.append((torch_f, torch_co_f, to_torch(PDEs.solv(f, i_p)), parameters_pde.i_to_p_tensor(i_p)))
        
        torch.save(dataset, path)
        
    Dataset = DatasetML(dataset)

    print("Done")
    return Dataset