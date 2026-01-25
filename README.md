# NOM: Neural Operator Mixing

This code allows you to train and test a neural network using the NOM method. Project carried out as part of an internship supervised by Nicolas Boullé and co-supervised by Samuel Otto at Imperial College.

---

## Table of Contents
- [Introduction](#introduction)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Code structure](#code-structure)
- [Licence](#licence)

---

## Introduction

Nowadays, solving PDEs is a fundamental challenge in many fields, but due to the complexity of the linear systems that emerge in practical applications, iterative solvers are often preferred over direct methods.  For the solver to be efficient, or even able to converge, it often requires a good preconditioner.  Recently, many have tried to replace the preconditioner, which is often expensive to compute, with a neural operator. In fact, a good preconditioner choice is a compromise between low computing cost and efficiency. In the field of neural operator, many focuses on non-linear preconditioners, which come at the price of abandoning the theoretical guarantees ofthe linear world. This is why we propose to mix a linear neural network spectral preconditioner focusing on low singular values, as it is easier to learn and can be assimilated in certain cases to low frequencies, and an algebraic preconditioner focusing on solving the highest singular values of the linear system.  We introduce Neural Operator Mixing (NOM), a method to use a neural network to create a linear preconditioner.

---

## Requirements
The code was developed and tested under the following environment:

 - Python 3.12.3
 - Firedrake 2025.4.0.post0
 - Pytorch, Numpy, Scipy, Jupyter Lab
 - ...
   
All required Python packages are listed in `requirement.txt`.

---

## Installation

To install the project, follow these steps:

1. Clone the repository
2. The installation of [Firedrake](https://www.firedrakeproject.org/) must be performed **separately**, as it involves a custom environment and complex dependencies. To install Firedrake, please follow the official instructions provided at: [https://www.firedrakeproject.org/install.html](https://www.firedrakeproject.org/install.html)
3. Install the dependencies listed in `requirement.txt`.
4. Excecute in a terminal:
   ```bash
   . venv-firedrake/bin/activate
   jupyter lab
   
---

## Usage

To test the ideal case without having to train the neural network, simply run the Jupyter notebook PDE/main_star.ipynb .  
To try out an example of a parameterized linear PDE, fill in PDE/config_pde.py and then use  simply run the Jupyter notebook PDE/main.ipynb .  
To try a non-linear example, fill in the PDE/config_pde.py in the same way and run PDE/main.ipynb then PDE/main_newtonls.ipynb.

## Code structure

```diff
NOM/
│
├── Mesh/                                # Mesh
│   ├── L_shape_1.msh                    # Example of an L-shaped mesh
│   ├── Q1_regular_square_16.h5          # Example of a square-shaped mesh
│   └── ...
├── Fields/                              # Random function fields
├── src/                                 # Source code
│   ├── Library_PDE.py                   # Creates the environment for manipulating an PDE
│   ├── Library_dataset.py               # Creates datasets
│   ├── Library_experiments.py           # To conduct experiments
│   ├── Library_generate_fields.py       # Allows you to generate random function fields
│   ├── Library_linear.py                # Allows you to work with linear PDEs
│   ├── Library_mesh.py                  # Load meshes
│   ├── Library_newton.py                # Modified Newton method
│   ├── Library_nn.py                    # Neural networks and loss
│   ├── Library_preconditioning_math.py  # Function for mathematically preconditioning a solver
│   ├── Library_preconditioning_nn.py    # Function for preconditioning a solver with a neural network
│   ├── Library_training.py              # Function for training neural networks
│   ├── Library_utils.py                 # Utility function
│   └── Library_visualize.py             # Function for viewing functions, meshes, and spectrums
├── PDE/                                 # PDE
│   ├── Data/                            # File where datasets and neural networks are stored
│   ├── Results/                         # File where the results of the experiments are stored
│   ├── config_pde.py                    # File where you can modify the PDE settings
│   ├── main.ipynb                       # Linear or linearized example
│   ├── main_newtonls.ipynb              # Example of Newton's method with line search
│   └── main_star.ipynb                  # Simple example using truncated SVD or randomized SVD
├── LICENCE                              # Licence
├── requirements.txt                     # Python dependencies
└── README.md                            # This file
```

---

## Licence
GPL - v3
