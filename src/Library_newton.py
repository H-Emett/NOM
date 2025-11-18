######################################
# Import                             #
######################################

from Library_linear import *

######################################
# Newton                             #
######################################

class CustomPC_newton(PCBase):
    def initialize(self, pc: PETSc.PC) -> None:
        self.T_mix             = None
        self.update(pc)

    def update(self, pc: PETSc.PC) -> None:
        appctx = self.get_appctx(pc)
        u = appctx["u"]
        A, P = pc.getOperators()

        method = appctx["method"]
        solver_parameters_m = {"ksp_type": "gmres" ,"pc_type": method.replace("ssor", "sor")}
        if method == "ssor":
            solver_parameters_m |= {"pc_sor_omega": appctx["method_param"], "pc_sor_symmetric": True}
            
        fun_M = Precond_petsc_MATRIX(A, create_ksp_pc(A, solver_parameters_m))
        fun_A = Precond_petsc_MATRIX(A)
        fun_N = Precond_mf_NN(appctx["model"], to_torch(u))
        
        self.T_mix = fun_precond_mix(fun_A, fun_N, fun_M)    
        
    def apply(self, pc: PETSc.PC, x: PETSc.Vec, y: PETSc.Vec) -> None:
        x_fun = torch.tensor(x.getArray(readonly=True))
        y_fun = self.T_mix(x_fun)
        y.setArray(y_fun)
    
    def applyTranspose(self, pc: PETSc.PC, x: PETSc.Vec, y: PETSc.Vec) -> None:
        # Apply the transpose of the inverse if needed
        print("Alert")
        pass
        
def nonlinear_temporal_solver(H: Callable, u_0: fd.Function, n: int, bcs: list, solver_parameters: dict, appctx: dict = {}) -> list[fd.Function]:
    U = u_0.function_space()
    u_sol, u_ = fd.Function(U), fd.Function(U)
    appctx["u"] = u_sol
    u_.assign(u_0)
    list_u = [u_0]
    
    for i in range(n):
        u_sol.assign(u_)
        problem = fd.NonlinearVariationalProblem(H(u_sol, u_), u_sol, bcs = bcs)
        solver = fd.NonlinearVariationalSolver(problem, solver_parameters=solver_parameters, appctx = appctx)
        solver.solve()
        u_sol.rename(f"Iterate_n_{i+1}")
        list_u.append(u_sol.copy(deepcopy=True))
        u_.assign(u_sol)
        
    return list_u