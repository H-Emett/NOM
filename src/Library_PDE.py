######################################
# Import                             #
######################################
from Library_utils import *

import firedrake as fd
from firedrake.ml.pytorch import from_torch, to_torch

import numpy as np
import torch

from typing import Union, Callable
from petsc4py import PETSc

######################################
#  PDE                               #
######################################

def petsc_to_numpy(mat: PETSc.Mat) -> np.ndarray:
    size = mat.getSize()
    A_np = np.zeros(size)
    for i in range(size[0]):
        row_vals = mat.getValues(i, range(size[1]))
        A_np[i, :] = row_vals
    return A_np

class ParametersFunctionSpace:
    def __init__(self, params: dict):
        self.type_fun = params["type_fun"]
        self.family = params["family"]
        self.degree = params["degree"]
        
        if self.type_fun == "scalar":
            self.U_mesh = lambda m : fd.FunctionSpace(m, self.family, self.degree)
        if self.type_fun == "vector":
            self.U_mesh = lambda m : fd.VectorFunctionSpace(m, self.family, self.degree)
            
    def __str__(self):
        return str([self.type_fun, self.family,self.degree])

class ParametersPDEs:
    def __init__(self, params: list, str_params: str, parameters_function_space: ParametersFunctionSpace, fun : Union[None, Callable] = None):

        self.params = params
        self.str_params = str_params
        self.l = len(params)
        self.parameters_function_space = parameters_function_space
        self.fun = fun
        
    def update(self):
        self.list_params,self.name_params   = [], []
        for parameter in self.params:
            tensor_parameter = []
            name_parameter = ""
            for p in parameter:
                if isinstance(p, fd.Function):
                    tensor_parameter.append(to_torch(p).squeeze())
                    name_parameter += "f"+p.name()
                elif isinstance(p, (float, int)):
                    tensor_parameter.append(torch.tensor([p], dtype = torch.double))
                    name_parameter += "c"+str(p)
                else:
                    print("Error type parameter")
            self.list_params.append(torch.cat(tensor_parameter, dim = 0))
            self.name_params.append(name_parameter)
        
        self.txt = "|".join(self.name_params)     
        self.i_to_name = lambda i_p:  self.name_params[i_p]
        self.i_to_p_tensor = lambda i_p:  self.list_params[i_p]
        self.i_to_p  = lambda i_p:  self.params[i_p]
        self.dim_p = len(self.list_params[0])
        
    def __str__(self):
        return "params" + self.txt + self.str_params
        
class ClassPDEs:
    def __init__(self, name: str, hyperparams: list, a_fun: Callable, U: Union[fd.FunctionSpace, fd.VectorFunctionSpace] , mesh: fd.Mesh, parameters_pde: ParametersPDEs, list_bcs : Union[None, list[int]] = None):
        self.name = name
        self.hyperparams = hyperparams
        self.a_fun = a_fun
        self.mesh = mesh
        self.U    = U
        self.mesh = mesh
        
        self.parameters_pde  = parameters_pde
        self.parameters_pde.update()
        
        self.list_bcs = list_bcs
        self.update()
        
    def update(self):
        v = fd.TestFunction(self.U)
        u = fd.TrialFunction(self.U)
                
        self.a    = lambda p : self.a_fun( u ,v, p, self.hyperparams)
        if self.list_bcs == []:
            self.bcs = None
            self.str_bcs = "[]"
        else:
            if self.list_bcs != None :
                self.bcs = [fd.DirichletBC(self.U.sub(0), fd.Constant(0), tuple(self.list_bcs))]
                self.str_bcs = str(list(self.list_bcs))
            else:
                self.bcs = [fd.DirichletBC(self.U.sub(0), fd.Constant(0), "on_boundary")]
                self.str_bcs = "on_boundary"
    
            
        self.A     = lambda p : fd.assemble(self.a(self.parameters_pde.fun(p)), bcs=self.bcs)
        self.A_mat = lambda p : self.A(p).M.handle
        self.A_np  = lambda p : petsc_to_numpy(self.A_mat(p))
            
        self.list_A = []

        for i_p in range(self.parameters_pde.l):
            p = self.parameters_pde.i_to_p(i_p)
            self.list_A.append(fd.assemble(self.a(self.parameters_pde.fun(p)), bcs=self.bcs))
                
        self.co_fun       = lambda f :     self.Co_fun(f)
        self.solv_param   = lambda f, p  : self.Solver_exact_param(f, p)
        self.solv         = lambda f, i_p  : self.Solver_exact(f, i_p)
        
    def Co_fun(self, f: fd.Function) -> fd.Cofunction:
        v = fd.TestFunction(f.function_space())
        return fd.assemble(fd.inner(f, v) * fd.dx, bcs = self.bcs)
    
    def Solver_exact(self,f: fd.Function, i_p: int) -> fd.Function:
        b = self.co_fun(f)
        u_sol = fd.Function(self.U)
        fd.solve(self.list_A[i_p] == b,u_sol)
        return u_sol
        
    def Solver_exact_param(self, f: fd.Function, p: fd.Function) -> fd.Function:
        b = self.co_fun(f)
        u_sol = fd.Function(self.U)
        fd.solve(self.A(p) == b,u_sol)
        return u_sol
        
    def __str__(self):
        return "hyperparams_" + str(self.hyperparams) +"_mesh_"+ self.mesh.name +"_bcs_"+self.str_bcs+"_"+str(self.parameters_pde)+"_functions_"+str(self.parameters_pde.parameters_function_space)




######################################
# Loss  firedrake                    #
######################################

def mass_matrix(V: Union[fd.FunctionSpace, fd.VectorFunctionSpace]) -> torch.sparse_csr_tensor:
    u = fd.TrialFunction(V)
    v = fd.TestFunction(V)
    M = fd.assemble(fd.inner(u, v) * fd.dx)
    return torch.sparse_csr_tensor(*M.petscmat.getValuesCSR(), dtype=torch.double)



    
    
    
    
