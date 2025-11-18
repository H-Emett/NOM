######################################
# Import                             #
######################################

import firedrake as fd

######################################
# Config                             #
######################################


parameters_function_space_dict = {"type_fun": 'scalar', "family": 'CG', "degree": 2}
hyperparameters_nn_dict = {"k": 60, "depth": 4, "width": 100, "name_activation": 'relu'}
LOSS = "FROError"
model_nn_txt = "LDOnet"

hyperparams_pde = [1.5, 1e-2]

def fun_H(v, hyperparams):
    m, delta_t = fd.Constant(hyperparams[0]), fd.Constant(hyperparams[1])
    F =  lambda u : fd.inner(fd.grad(u*abs(u)**(m-1)), fd.grad(v)) * fd.dx
    H =  lambda w, w_ :  fd.inner((w - w_),v) *fd.dx + delta_t*F(w)
    return H
    
def a_pde(u , v, p, hyperparams):
    H = fun_H(v, hyperparams)
    return fd.derivative(H(p, 0*p), p , u) 

fun_parameters_pde = lambda p : p[0]
    
name_pde = "PME"
list_bcs =  []

file_mesh = "Q1_regular_square_16.h5"

p_parameters     = {"sigma": 1, "l": 0.5, "m": 2}
f_test_parameters = {"sigma": 1, "l": 0.1, "m": 0}

"""
others examples:

#Burgers

parameters_function_space_dict = {"type_fun": 'vector', "family": 'CG', "degree": 2}
hyperparameters_nn_dict = {"k": 60, "depth": 3, "width": 100, "name_activation": 'relu'}
LOSS = "FROError"
model_nn_txt = "LDOnet"

hyperparams_pde = [1, 0.1]

def fun_H(v, hyperparams):
    nu = fd.Constant(hyperparams[0])
    delta_t = fd.Constant(hyperparams[1])
    
    F = lambda u : fd.inner(fd.dot(u,fd.nabla_grad(u)), v)*fd.dx + nu * fd.inner(fd.grad(u), fd.grad(v)) * fd.dx
    H = lambda w, w_ :  fd.inner((w - w_),v) *fd.dx + delta_t*F(w) 
    return H

def a_pde(u , v, p, hyperparams):
    H = fun_H(v, hyperparams)
    return fd.derivative(H(p, 0*p), p , u) 

fun_parameters_pde = lambda p : p[0]
    
name_pde = "Linearized_burgers"
list_bcs =  []

file_mesh = "Q1_regular_square_16.h5"

p_parameters     = {"sigma": 2, "l": 0.2, "m": [1,1]}
f_test_parameters = {"sigma": 1, "l": 0.1, "m": [0,0]}

### Helmholtz

parameters_function_space_dict = {"type_fun": 'scalar', "family": 'CG', "degree": 1}
hyperparameters_nn_dict = {"k": 60, "depth": 4, "width": 100, "name_activation": 'relu'}
LOSS = "FROError"
model_nn_txt = "LDOnet"

hyperparams_pde = []
    
def a_pde(u ,v , p ,hyperparams):    
    return (-fd.inner(fd.grad(u), fd.grad(v)) + (p**2) * u*v ) * fd.dx

fun_parameters_pde = lambda p : p[0]
    
name_pde = "Helmholtz"
list_bcs =  [1,2,3,4]

file_mesh = "Q1_regular_square_32.h5"

p_parameters     = {"sigma": 0.5, "l": 0.3, "m": 6}
f_test_parameters = {"sigma": 1, "l": 0.1, "m": 0}

### Darcy flow

parameters_function_space_dict = {"type_fun": 'scalar', "family": 'CG', "degree": 2}
hyperparameters_nn_dict = {"k": 60, "depth": 4, "width": 100, "name_activation": 'relu'}
LOSS = "FROError"
model_nn_txt = "LDOnet"

hyperparams_pde = []
    
def a_pde(u , v, p, hyperparams):
    return fd.inner(p*fd.grad(u),fd.grad(v))*fd.dx

fun_parameters_pde = lambda p : p[0]
    
name_pde = "Darcy_flow"
list_bcs =  [1,2]

file_mesh = "Q1_regular_square_16.h5"

p_parameters     = {"sigma": 1, "l": 0.5, "m": 5}
f_test_parameters = {"sigma": 1, "l": 0.1, "m": 0}


### PME

parameters_function_space_dict = {"type_fun": 'scalar', "family": 'CG', "degree": 2}
hyperparameters_nn_dict = {"k": 60, "depth": 4, "width": 100, "name_activation": 'relu'}
LOSS = "FROError"
model_nn_txt = "LDOnet"

hyperparams_pde = [1.5, 1e-2]

def fun_H(v, hyperparams):
    m, delta_t = fd.Constant(hyperparams[0]), fd.Constant(hyperparams[1])
    F =  lambda u : fd.inner(fd.grad(u*abs(u)**(m-1)), fd.grad(v)) * fd.dx
    H =  lambda w, w_ :  fd.inner((w - w_),v) *fd.dx + delta_t*F(w)
    return H
    
def a_pde(u , v, p, hyperparams):
    H = fun_H(v, hyperparams)
    return fd.derivative(H(p, 0*p), p , u) 

fun_parameters_pde = lambda p : p[0]
    
name_pde = "PME"
list_bcs =  []

file_mesh = "Q1_regular_square_16.h5"

p_parameters     = {"sigma": 1, "l": 0.5, "m": 2}
f_test_parameters = {"sigma": 1, "l": 0.1, "m": 0}


"""