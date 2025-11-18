######################################
# Import                             #
######################################
from petsc4py import PETSc

from firedrake.preconditioners import PCBase
from Library_visualize import *

import numpy as np
import torch

from typing import Union, Callable

######################################
# Preconditioning Firedrake          #
######################################    

class PC(PCBase):
    def initialize(self, pc:PETSc.PC):
        # Setup the mass matrix or any other required structure
        self.iteration = 0
        pass

    def update(self, pc: PETSc.PC):
        # Rebuild or update the matrix if necessary
        pass  

    def apply(self, pc: PETSc.PC, x: PETSc.Vec, y: PETSc.Vec):
        # Compute Tx and store the results in y
        self.iteration += 1
        iteration_number = self.iteration
        appctx    = self.get_appctx(pc)
        x_tensor = torch.tensor(x.getArray(readonly=True))
        y_tensor = appctx["T"](x_tensor[None,:])
        y.setArray(y_tensor)
        self.update(pc)
    def applyTranspose(self, pc: PETSc.PC, x: PETSc.Vec, y: PETSc.Vec):
        # Apply the transpose of the inverse if needed
        print("Alert")
        pass

######################################
# NOM matrix                         #
######################################
    
def Precond_Mat(T: Union[np.ndarray, torch.Tensor]) -> Callable:
    """
    Takes np.ndarray or torch.Tensor matrix T and returns x -> Tx

    Args:
        T (np.ndarray or torch.Tensor): Preconditioner
    Returns:
        Callable: x -> Tx
    """
    
    if not isinstance(T, torch.Tensor):
        T_tensor = torch.tensor(T)
    else:
        T_tensor = T
        
    def fun_T(x: torch.Tensor) -> torch.Tensor:
        x = x.squeeze()
        return T_tensor@x
    return fun_T

def Precond_formula_mix(A: np.ndarray, Tn: np.ndarray, Tm: np.ndarray, formula: Callable) -> [Callable, np.ndarray]:
    """
    Takes np.ndarray matrix A, Tn, Tm, compute T_mix = formula(Tm, Tn, Id, A) and returns x-> T_mix x and T_mix

    Args:
        A (np.ndarray): matrix A
        Tn (np.ndarray): matrix Tn, neural network
        Tm (np.ndarray): matrix Tm, mathematical
    Returns:
        Callable: x -> T_mix x
        np.ndarray: T_mix
    """
    Id = np.eye(len(A))
    T_mix = formula(Tm, Tn, Id, A)
    def fun_T_mix(x):
        x = x.squeeze().numpy()
        y = T_mix @ x
        return torch.tensor(y)
    return fun_T_mix   , T_mix
    
######################################
# NOM matrix free                    #
######################################
def fun_precond_mix(fun_A: Callable, fun_N: Callable, fun_M: Callable) -> Callable:
    """
    Takes Callable fun_A, Callable fun_N, Callable fun_M and returns the multiplicative combination of fun_N and fun_M.

    Args:
        fun_A (Callable): x -> Ax
        fun_N (Callable): linear neural network
        fun_M (Callable): mathematical preconditioner
    Returns:
        Callable: x : Tensor -> T_comb x: Tensor, NOM
    """
    def fun_comb(x : torch.Tensor) -> torch.Tensor:
        y_N = fun_N(x)
        return y_N + fun_M(x - fun_A(y_N))
    return fun_comb
    
class Precond_petsc_MATRIX:
    def __init__(self, A: PETSc.Mat, pc : Union[None, PETSc.PC] = None):
        """
        Takes PETSc.Mat A and  PETSc.PC pc and create a class matrix multiplication.
    
        Args:
            A (PETSc.Mat): matrix to precondition
            pc (PETSc.PC): preconditioner
        """
        
        self.u = A.createVecRight()
        self.v = A.createVecRight()
        self.pc = pc
        
        if pc == None:
            # If we just want to get the action from A
            type_ = "petscmat"
            M = A
        else:
            # If we want to obtain the action of the preconditioner
            M = pc
            type_ = "ksp_pc"
            
        self.M = M
        self.type_ = type_
        
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """
        Takes torch.Tensor x, compute y = Mx and returns torch.Tensor y  
    
        Args:
            x (torch.Tensor): input
        Returns:
            y (torch.Tensor): y = Mx
        """
        u, v = self.u, self.v
        u.setArray(x)
        
        if self.type_ == "petscmat":
            self.M.mult(u, v)
        else:
            self.M.apply(u, v)
        y = torch.tensor(v.getArray(readonly=True), dtype = torch.double)
        return y

class Precond_mf_NN:
    def __init__(self, model_param: torch.nn.Module, p_tensor: torch.Tensor):
        """
        Takes torch.nn.Module model_param and  torch.Tensor p_tensor and precompute model = model_param(p_tensor)
    
        Args:
            model_param (torch.nn.Module): neural network
            p_tensor (torch.Tensor): parameter
        """
        self.model = model_param.fun(p_tensor)
        
    def __call__(self,x: torch.Tensor) -> torch.Tensor:
        """
        Takes torch.Tensor x and returns y = model(x)
    
        Args:
            model_param (torch.nn.Module): neural network
        Returns:
            y (torch.Tensor) : y = model(x)
        """
        # Returns model(p_tensor)(x)
        y = self.model(x[None, :])[0].detach()
        return y
        