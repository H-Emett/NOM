######################################
# Import                             #
######################################

import firedrake as fd
from firedrake.ml.pytorch import from_torch, to_torch

import numpy as np
import random

from Library_preconditioning_nn import *
from Library_nn import *
from Library_preconditioning_math import *
from Library_generate_fields import *
from Library_utils import *

from typing import Union, Callable

######################################
# Experiments     Firedrake          #
######################################

def get_threshold(list_norm: list[float], list_threshold: list[float], print_: bool = True) -> list[int]:
    index_thresholds = [float("+inf") for _ in range(len(list_threshold))]
    j = 0
    list_norm_res = np.array(list_norm) / list_norm[0]
    for i,norm_res in enumerate(list_norm_res):
        if norm_res < list_threshold[j]:
            if print_ : 
                print(f"Treshold {list_threshold[j]:.2e} , index {i}")
            index_thresholds[j] = i
            j+= 1
    return index_thresholds
    

def experiment_preconditioner(precond: Union[Callable, list], A: fd.Matrix, b: fd.Cofunction, u_0: fd.Function, thresholds: list[float], max_it : int = 1e4, ksp_type: str = "gmres") -> list[list[float], fd.Function]:
    u_solve = u_0.copy()
    
    if isinstance(precond, list):
        solver_parameters={"ksp_max_it": max_it,
                            "ksp_type": ksp_type,
                            "ksp_pc_side": "left",
                            "pc_type" : precond[0].replace("ssor", "sor"),
                            "ksp_initial_guess_nonzero": True,
                            "ksp_rtol": thresholds[-1]}
        if precond[0] == "ssor":
            solver_parameters |= {"pc_sor_omega": precond[1], "pc_sor_symmetric": True}

    
        solver = fd.LinearSolver(A, solver_parameters= solver_parameters)
    else:
        solver_parameters={"ksp_type": ksp_type,
                            "pc_type": "python",
                            "pc_python_type": "Library_preconditioning_nn.PC",
                            "ksp_max_it": max_it,
                            "ksp_pc_side": "left",
                            "ksp_initial_guess_nonzero": True,
                            #'ksp_monitor_true_residual': None,
                            "ksp_rtol": thresholds[-1]}
        solver = fd.LinearSolver(A, solver_parameters = solver_parameters , appctx={"T":precond})
    
    list_norm_residuals = []
    def monitor(ksp, its, rnorm):
        list_norm_residuals.append(rnorm)
    solver.ksp.setMonitor(monitor)

    try:
        solver.solve(u_solve, b)
    except:
        pass
    index_thresholds = get_threshold(list_norm_residuals, thresholds, print_ = False)
    return index_thresholds, u_solve




def experiments_thresholds(initial_seed: int, n_seed: int, PDEs, thresholds: list[float], list_precond: list[str], appctx:dict) -> str:
    random.seed(initial_seed)
    np.random.seed(initial_seed)
    seeds_f, seeds_p = np.random.randint(low=0, high=2**31 - 1, size=(2,n_seed))
    
    
    path_file = os_path.join(src_results, "Exp_"+ generate_hash_key("_".join(list_precond) + "_initial_seed_"+ str(initial_seed) + appctx["ksp_type"] +appctx["title_info"])+".csv" )
    create_csv_file(path_file)
    add_row_to_csv(path_file, "Data", ["_".join(list_precond), str(initial_seed), appctx["ksp_type"], appctx["title_info"]])
    add_row_to_csv(path_file, "tresholds", thresholds)

    dict_iterates_tresholds = { t : {id_precond : [] for id_precond in list_precond} for t in thresholds}
    

    sample_grf_f = SAMPLE_grf(PDEs.U, parameters = appctx["f_parameters"])
    sample_grf_p = SAMPLE_grf(PDEs.U, parameters = appctx["p_parameters"])

    if "list_params" in appctx:
        sample_p = random.choices(appctx["list_params"],k=n_seed)
    
    for i_seed in range(n_seed):

        p_seed_test,f_seed_test = seeds_p[i_seed], seeds_f[i_seed]
        f_test = sample_grf_f(seed=f_seed_test)
        b = PDEs.co_fun(f_test)
        u_0 = fd.Function(PDEs.U)
        
        if appctx["parameterized"] or  i_seed == 0:
            print("p_seed_test: ",p_seed_test,"f_seed_test:", f_seed_test)
            add_row_to_csv(path_file, "Seeds p/f", [p_seed_test, f_seed_test])
            if "list_params" in appctx:
                p_test = sample_p[i_seed]
            else:
                p_test = [sample_grf_p(seed=p_seed_test)]
            p_tensor_test = to_torch(p_test[0])
            A = PDEs.A(p_test)
        else:
            print("f_seed_test:", f_seed_test)
            add_row_to_csv(path_file, "Seed f", [f_seed_test])
        
        for id_precond in list_precond:
            split_id_precond = id_precond.split("|")
            type_, method = split_id_precond[:2]
            if type_ == "0":
                if method == "ssor":
                    precond = [method ,  float(split_id_precond[2])]
                else:
                    precond = [method]
            if type_ == "NOM":
                
                solver_parameters_m = {"ksp_type": appctx["ksp_type"] ,"pc_type": method.replace("ssor", "sor")}
                if method == "ssor":
                    solver_parameters_m |= {"pc_sor_omega": float(id_precond.split("|")[2]), "pc_sor_symmetric": True}
                fun_M = Precond_petsc_MATRIX(A.petscmat ,create_ksp_pc(A.petscmat, solver_parameters_m))
                    
                fun_N = Precond_mf_NN(appctx["model"], p_tensor_test)
                fun_A = Precond_petsc_MATRIX(A.petscmat)
                precond = fun_precond_mix(fun_A, fun_N, fun_M)
                
            index_thresholds, _ = experiment_preconditioner(precond, A, b, u_0, thresholds, max_it = 10000, ksp_type = appctx["ksp_type"])
            print(id_precond, index_thresholds)
            for i_t, t in enumerate(thresholds):
                dict_iterates_tresholds[t][id_precond].append(index_thresholds[i_t])    
            
                
            add_row_to_csv(path_file, id_precond, index_thresholds)
        print("------------")

    add_row_to_csv(path_file, "", [])
    data = ""
    
    for id_precond in list_precond:
        add_row_to_csv(path_file, id_precond, thresholds)
        data += id_precond+"\t" + "\t".join(list(map(str,thresholds))) +"\n"
        list_mean = []
        list_std = []
        for i_t, t in enumerate(thresholds):
            list_mean.append(np.mean(dict_iterates_tresholds[t][id_precond]))
            list_std.append(np.std(dict_iterates_tresholds[t][id_precond]))
        add_row_to_csv(path_file, "MEAN", list_mean)
        add_row_to_csv(path_file, "STD", list_std)
        data += "MEAN\t" + "\t".join(list(map(str,list_mean))) +"\n"
        data += "STD\t" + "\t".join(list(map(str,list_std))) +"\n"
    return data




######################################
# Experiment preconditioner          #
######################################

def extract_blocks(mat: np.ndarray, k:int) -> list[np.ndarray]:
    d = mat.shape[0]

    top_left = mat[:d-k, :d-k]
    top_right = mat[:d-k, d-k:]
    bottom_left = mat[d-k:, :d-k]
    bottom_right = mat[d-k:, d-k:]
    return top_left, top_right, bottom_left, bottom_right
    
def test_preconditioner_hypothesis(T_m: np.ndarray, A: np.ndarray, k: int) -> None:
    U,Sigma,Vt = np.linalg.svd(A)
    n = A.shape[0]
    C = Vt@T_m@A@Vt.T
    C_inv = np.linalg.pinv(C)
    a,b,c,d = extract_blocks(C , k)
    print("Shape of blocks: a :", a.shape, "b : ", b.shape,"c : " ,c.shape, "d : ", d.shape)
    e,f,g,h = extract_blocks(C_inv , k)
    norm = lambda x : np.linalg.norm(x, ord=2)
    print("Norm a :", norm(a), "b: ", norm(b), "c: ", norm(c), "d: ", norm(d))
    print("Norm e :", norm(e), "f: ", norm(f), "g: ", norm(g), "h: ", norm(h))

    d_inv = np.linalg.pinv(d)
    a_inv = np.linalg.pinv(a)
    
    
    print("Ratio of conditioning number -> to diagonal:")
    print("Real ratio: ", max(norm(e),norm(h))/max(norm(a_inv), norm(d_inv)))

    ca_inv = c@a_inv
    bd_inv = b@d_inv
    print("Th ratio: ",  1 - ((norm(ca_inv)*norm(bd_inv))/(1 - norm(bd_inv@ca_inv)) ))

    s1 , s2 = np.linalg.svd(a, compute_uv=False) , np.linalg.svd(d, compute_uv=False)
    print("Singular values diagonal: s_max(a):",  max(s1), "s_min(a):" ,min(s1) , "s_max(d):", max(s2),"s_min(d):", min(s2)  )
    s3 = np.linalg.svd(C, compute_uv=False) 
    print("Original singular values: s_1(T_mA):", s3[0],"s_{d-k}(T_mA):", s3[n-k],"s_d(T_mA):", s3[n-1] )


def dim_list_fun(fonctions: fd.Function, epsilon: float = 1e-10) -> int:
    dof_vectors = np.array([f.dat.data_ro[:] for f in fonctions])
    matrice = np.vstack(dof_vectors)
    S = np.linalg.svd(matrice, compute_uv=False)
    rang_eps = np.sum(S > epsilon)

    return rang_eps


