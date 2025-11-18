######################################
# Import                             #
######################################

from tqdm import tqdm


import torch
import torch.nn as nn
from torch import Tensor, tensor
from torch.nn import Module
import torch.optim as optim

from Library_utils import *
from typing import Union

######################################
# Loss                               #
######################################



class FROError(Module):
    def __init__(self, G: torch.sparse_csr_tensor) -> None:
        super(FROError, self).__init__()
        self.G = G
        
    def forward(self, u: torch.Tensor, w: torch.Tensor, p_matrix_index: torch.Tensor) -> torch.Tensor:
        """
        Takes (torch.Tensor) u and w and (torch.Tensor) p_matrix_index and return the (torch.double) loss.
        Args:
            u (torch.Tensor): an input tensor
            w (torch.Tensor): another input tensor
            p_matrix_index (torch.Tensor): the matrix of the indices of the parameters
        Returns:
            loss (torch.double) : E_p ( E_f(|u - w|_G^2) / E_f(|w|_G^2) )
        """
        u, w = torch.squeeze(u), torch.squeeze(w)
        if u.dim() == 1:
            u = u[None, :]
            w = w[None, :]
            
        z = u - w

        norm_z = torch.sparse.mm(z, torch.sparse.mm(self.G, z.T))
        norm_z = torch.abs(norm_z.diagonal())
        norm_w = torch.sparse.mm( w, torch.sparse.mm(self.G, w.T))
        norm_w = torch.abs(norm_w.diagonal())
        
        norm = torch.sqrt((torch.matmul(p_matrix_index,norm_z)) / (torch.matmul(p_matrix_index, norm_w) + 1e-16 ))
        return norm.mean()

class FEMError(Module):
    def __init__(self, G: torch.sparse_csr_tensor) -> None:
        super(FEMError, self).__init__()
        self.G = G
        
    def forward(self, u: torch.Tensor, w: torch.Tensor, p_matrix_index: torch.Tensor = None) -> torch.Tensor:
        """
        Takes (torch.Tensor) u and w and (torch.Tensor) p_matrix_index and return the (torch.double) loss.
        Args:
            u (torch.Tensor): an input tensor
            w (torch.Tensor): another input tensor
            p_matrix_index (torch.Tensor): the matrix of the indices of the parameters
        Returns:
            loss (torch.double) : E ( |u - w|_G / |w|_G^2 )
        """
        u,w = torch.squeeze(u), torch.squeeze(w)
        if u.dim() == 1:
            u = u[None, :]
            w = w[None, :]
            
        z = u - w
        norm = torch.sparse.mm(z, torch.sparse.mm(self.G, z.T)) / torch.sparse.mm( w, torch.sparse.mm(self.G, w.T) )
        norm = torch.sqrt(torch.abs(norm.diagonal()))
        return norm.mean()

dict_loss = {"FROError": FROError, "FEMError": FEMError}

######################################
# Training                           #
######################################

class ParametersTraining:
    def __init__(self, n_epochs: int, start_lr: float, lr_min: float, patience: int, gamma, device = 'cuda' if torch.cuda.is_available() else 'cpu'):
        self.n_epochs = n_epochs
        self.patience = patience
        self.gamma = gamma
        self.start_lr = start_lr
        self.device = device
        self.lr_min = lr_min


def get_lr(optimizer):
    """
    Takes the (torch.optim.Optimizer) optimizer and return the (float) learning rate
    Args:
        optimizer (torch.optim.Optimizer): an optimizer
    Returns:
        lr (float) : learning rate
    """
    for param_group in optimizer.param_groups:
        return param_group['lr']
    
def train_NN(Linear_nn: Module, train_dataloader, test_dataloader, Loss: Union[FROError, FEMError], optimizer, scheduler, path_nn: str, hyperparameters: ParametersTraining, list_p: Union[None, list[Tensor]] = None):
    best_error = float('+inf')
    train_steps = len(train_dataloader)
    test_steps  = len(test_dataloader)
    device = hyperparameters.device
    
    for epoch in range(hyperparameters.n_epochs + 1):
        total_loss = 0.0
        with tqdm(train_dataloader, desc=f'Epoch {epoch}') as pbar:
            for batch_num, batch in enumerate(pbar):
                Linear_nn.zero_grad()
                f, co_f, sol_exact,p = batch
                f, co_f, sol_exact, p = f.to(device = device), co_f.to(device = device), sol_exact.to(device = device), p.to(device = device)
                sol = Linear_nn(co_f, p)
                loss_train = Loss(sol, sol_exact)             
                total_loss += loss_train.item()
                
                loss_train.backward()
                optimizer.step()
                
                pbar.set_postfix({'loss': f'{loss_train.item():.4f}'})
                
        scheduler.step(total_loss/train_steps)
            
        total_loss_test = 0
        with torch.no_grad():
            for batch in test_dataloader:
                f, co_f, sol_exact, p  = batch
                f, co_f, sol_exact, p = f.to(device = device), co_f.to(device = device), sol_exact.to(device = device), p.to(device = device)
                sol = Linear_nn(co_f, p)
                loss_test = Loss(sol, sol_exact)             
                total_loss_test += loss_test.item()
                
        test_error = total_loss_test/test_steps
        train_error = total_loss/train_steps
        
        if train_error < best_error:
            best_error = train_error
            torch.save(Linear_nn.state_dict(), path_nn)
            
        
        print(f"Epoch: {epoch} : Training loss: {train_error:.6e}, Test error {test_error:.6e}, Learning rate: {get_lr(optimizer):.2e}, Best error : {best_error:.6e}")
        
        
        if get_lr(optimizer) <= hyperparameters.lr_min:
            break
    print(f"\n Best error: {best_error:.5e}")

def train_NN2(Linear_nn, train_dataloader, test_dataloader, Loss, optimizer, scheduler, path_nn, hyperparameters, list_p):
    """
    Takes (Module) Linear_nn, (Dataset) train_dataloader, (Dataset) test_dataloader, (class) Loss,  optimizer, scheduler, (str) path_nn, hyperparameters, (list) list_p and train the neural network

    Args:
        Linear_nn (torch.nn.Module): Linear neural network
        train_dataloader, test_dataloader (Dataset): Dataset training, test
        Loss (class super): u,v, p -> loss(u,v,p)
        optimizer (torch.optim.Optimizer) : optimizer
        scheduler (torch.optim.lr_scheduler._LRScheduler): scheduler
        path_nn (str): path to the neural network
        hyperparameters (dict): training hyperparameters: device, n_epochs, lr_min
        list_p (list[torch.Tensor]): list of parameters
    """
    
    best_error = float('+inf')
    train_steps = len(train_dataloader)
    test_steps  = len(test_dataloader)
    device = hyperparameters.device

    Linear_nn.precompute_index_p(list_p)
    
    for epoch in range(hyperparameters.n_epochs + 1):
        total_loss = 0.0
        with tqdm(train_dataloader, desc=f'Epoch {epoch}') as pbar:
            
            for batch_num, batch in enumerate(pbar):
                Linear_nn.zero_grad()
                #print("precompute")
                Linear_nn.precompute_list_p(list_p)
                
                #print("compute")
                f, co_f, sol_exact, p = batch
                f, co_f, sol_exact, p = f.to(device = device), co_f.to(device = device), sol_exact.to(device = device), p.to(device = device)
                
                sol = Linear_nn(co_f, p)
                #print("loss")
                p_matrix_index = nn.functional.one_hot(torch.tensor(Linear_nn.p_list_index), num_classes= len(list_p)).to(dtype = torch.double).T
                loss_train = Loss(sol, sol_exact, p_matrix_index)  
                
                total_loss += loss_train.item()

                #print("backward")
                loss_train.backward()
                optimizer.step()
                Linear_nn.reset_p()
                
                pbar.set_postfix({'loss': f'{loss_train.item():.4f}'})
                
        scheduler.step(total_loss/train_steps)
        
        total_loss_test = 0
        with torch.no_grad():
            Linear_nn.precompute_list_p(list_p)
            
            
            for batch in test_dataloader:
                f, co_f, sol_exact, p  = batch
                f, co_f, sol_exact, p = f.to(device = device), co_f.to(device = device), sol_exact.to(device = device), p.to(device = device)
                
                sol = Linear_nn(co_f, p)
                p_matrix_index = nn.functional.one_hot(torch.tensor(Linear_nn.p_list_index), num_classes= len(list_p)).to(dtype = torch.double).T
                loss_test = Loss(sol, sol_exact, p_matrix_index)  
                total_loss_test += loss_test.item()
                
            Linear_nn.reset_p()
                
        test_error = total_loss_test/test_steps
        train_error = total_loss/train_steps
        
        if train_error < best_error:
            best_error = train_error
            torch.save(Linear_nn.state_dict(), path_nn)
            
        
        print(f"Epoch: {epoch} : Training loss: {train_error:.6e}, Test error {test_error:.6e}, Learning rate: {get_lr(optimizer):.2e}, Best error : {best_error:.6e}")
        
        
        if get_lr(optimizer) <= hyperparameters.lr_min:
            break
    print(f"\n Best error: {best_error:.5e}")



    