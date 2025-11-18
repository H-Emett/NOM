######################################
# Import                             #
######################################

import scipy
import numpy as np

from petsc4py import PETSc
from typing import Callable

######################################
#  Preconditioning                   #
######################################

def compute_inverse_matrix(A_np: np.ndarray) -> np.ndarray:
    return np.linalg.pinv(A_np)

def truncated_svd_k(A: np.ndarray , k: int)  -> np.ndarray:
    """
    Takes a np.ndarray matrix as input and returns the associated np.ndarray A_k.

    Args:
        A_np (PETSc.Mat): The system matrix.
        k (int) : The rank.
    Returns:
        np.ndarray: The numpy k-truncated SVD, A_k.
    """
    U, S, Vt = np.linalg.svd(A, full_matrices=False)
    U_k = U[:, :k]
    S_k = S[:k]
    Vt_k = Vt[:k, :]
    A_k = U_k @ np.diag(S_k) @ Vt_k
    return A_k
    
def k_randomized_svd(fun_A: Callable, fun_A_T: Callable, shape_T: [int, int], k: int) -> np.ndarray:
    """
    Takes  x -> Ax and x -> A^Tx and returns np.ndarray (QQ^T A)_k.

    Args:
        fun_A (Callable): x -> Ax
        fun_A_T (Callable): x -> A^Tx
        k (int) : The rank.
    Returns:
        np.ndarray: (QQ^T A)_k
    """
    n, m = shape_T
    X = np.random.randn(n, k)
    Y = np.stack([fun_A(X[:, i]) for i in range(k)], axis=1)    # Y = AX
    Q, _ = np.linalg.qr(Y, mode='reduced')                      # Y = QR
    Z = np.stack([fun_A_T(Q[:, i]) for i in range(k)], axis=1)  # Z = A^T Q
    
    return Q@Z.T

    
def inverse_diagonale(A_np: np.ndarray)  -> np.ndarray:
    diag = np.diag(A_np)
    inv_diag = np.where(diag != 0, 1 / diag, 0)
    A_diag_inv = np.diag(inv_diag)
    return A_diag_inv
    
def inverse_triangular_parts(A_np: np.ndarray) -> list[np.ndarray]:
    L, U , I= np.tril(A_np), np.triu(A_np), np.eye(A_np.shape[0])
    L_inv = scipy.linalg.solve_triangular(L, I, lower=True)
    U_inv = scipy.linalg.solve_triangular(U, I, lower=False)
    return L_inv, U_inv

def inverse_lump(A: np.ndarray) -> np.ndarray:
    row_abs_sums = np.sum(np.abs(A), axis=1)
    diag = np.diag(A)
    signs = np.where(diag != 0, np.sign(diag), 1)
    lump = row_abs_sums * signs
    
    inv_lump = np.where(lump != 0, 1 / lump, 0)
    T_lump = np.diag(inv_lump)
    return T_lump
    
def SOR_and_SSOR_compute(A_np: np.ndarray, w : float = 1.15) -> tuple[np.ndarray] :
    E, F, I, D= -np.tril(A_np, -1), -np.triu(A_np, 1), np.eye(A_np.shape[0]), np.diag(np.diag(A_np))
    SOR_E, SOR_F = (D - w*E), (D - w*F)
    SOR_E_inv = scipy.linalg.solve_triangular(SOR_E, I, lower=True)
    SOR_F_inv = scipy.linalg.solve_triangular(SOR_F, I, lower=False)
    SSOR_inv = w*(2-w)*SOR_F_inv @ D @ SOR_E_inv
    return w*SOR_E_inv, w*SOR_F_inv, SSOR_inv

######################################
#  Ksp preconditioner                #
######################################

def create_ksp_pc(A: PETSc.Mat, solver_parameters: dict) -> PETSc.PC:
    """
    Creates a PETSc.KSP object configured with the matrix A and solver parameters,
    and returns the associated PETSc.PC preconditioner.

    Args:
        A (PETSc.Mat): The system matrix.
        solver_parameters (dict): PETSc solver options
    Returns:
        PETSc.PC: The configured preconditioner object.
    """
    prefix = "PC_Tm"

    opts = PETSc.Options()
    for key, value in solver_parameters.items():
        opts[prefix + key] = value

    ksp = PETSc.KSP().create()
    ksp.setOperators(A)
    ksp.setOptionsPrefix(prefix)
    ksp.setFromOptions()
    ksp.setUp()

    return ksp.getPC()

def approximate_preconditioned_matrix(A:PETSc.Mat, pc:PETSc.PC) -> np.ndarray:
    """
    Takes a PETSc.PC preconditioner as input and returns the associated np.ndarray preconditioner.

    Args:
        A (PETSc.Mat): The system matrix.
        pc (PETSc.PC): PETSc preconditioner
    Returns:
        np.ndarray: The numpy preconditioner.
    """
    n = A.getSize()[0]
    u, v, w = A.createVecRight(), A.createVecRight(), A.createVecRight()
    cols = []

    for i in range(n):
        u.set(0)
        u.setValue(i, 1)
        u.assemble()
        pc.apply(u, w)
        w_np = w.getArray(readonly=True).copy() 
        cols.append(w_np)

    Tm = np.column_stack(cols)
    return Tm

