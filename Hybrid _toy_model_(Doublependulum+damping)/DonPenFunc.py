import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
import torch.nn as nn

# DATASET LOADING

def load_dataset(csv_path):
    df = pd.read_csv(csv_path) #Read CSV and turns it into a data frame where every column is a physical variable.

    # Inputs; Angle and angular speed.
    X = df[["theta1", "theta2", "omega1", "omega2"]].values

    # Targets: Angular acceleration.
    Y = df[["alpha1", "alpha2"]].values
    # .values turns the columns into numpy arays
    return X, Y


#  NORMALIZATION
def normalize_data(X, Y):
    X_mean = X.mean(axis=0) # Each feature's mean
    X_std = X.std(axis=0) + 1e-8 #Standrd deviation 

    Y_mean = Y.mean(axis=0)
    Y_std = Y.std(axis=0) + 1e-8
    # Gaussian scaling
    X_norm = (X - X_mean) / X_std
    Y_norm = (Y - Y_mean) / Y_std
    #Everything saved for the inference and  desnormalization of the output
    norm_params = {
        "X_mean": X_mean,
        "X_std": X_std,
        "Y_mean": Y_mean,
        "Y_std": Y_std
    }

    return X_norm, Y_norm, norm_params


#  TRAIN / VALIDATION SPLIT; We separate dataset for training and validation
def train_val_split(X, Y, val_ratio=0.2):
    N = len(X)
    idx = np.random.permutation(N) # Random mix of index to avoid temporal bias

    split = int(N * (1 - val_ratio)) # Where to cut
    # Index division
    train_idx = idx[:split]
    val_idx = idx[split:]
    #Selection
    X_train, Y_train = X[train_idx], Y[train_idx]
    X_val, Y_val = X[val_idx], Y[val_idx]

    return X_train, Y_train, X_val, Y_val

#  PYTORCH DATASET; Transformation from Numpy to Pytorch
def create_dataloaders(X_train, Y_train, X_val, Y_val, batch_size=64):
# Tranformation to a tensor
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    Y_train_t = torch.tensor(Y_train, dtype=torch.float32)

    X_val_t = torch.tensor(X_val, dtype=torch.float32)
    Y_val_t = torch.tensor(Y_val, dtype=torch.float32)
    # Data packs
    train_dataset = TensorDataset(X_train_t, Y_train_t)
    val_dataset = TensorDataset(X_val_t, Y_val_t)
    # Automatic creation of batches
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader

# Complete pipeline, Shortcut

def get_dataloaders(csv_path, batch_size=64, val_ratio=0.2):

    X, Y = load_dataset(csv_path)

    X, Y, norm_params = normalize_data(X, Y)

    X_train, Y_train, X_val, Y_val = train_val_split(X, Y, val_ratio)

    train_loader, val_loader = create_dataloaders(
        X_train, Y_train, X_val, Y_val, batch_size
    )

    return train_loader, val_loader, norm_params


#  LAGRANGIAN NETWORK
class LagrangianNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(4, 64), # 4; Dimension of the input
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

    def forward(self, q, q_dot): #Separation of coordenates and speeds
        x = torch.cat([q, q_dot], dim=-1)   # [batch, 4]
        L = self.net(x)                     # [batch, 1], computation of the Lagrangian
        return L



#  LAGRANGIAN DYNAMICS (EULER-LAGRANGE)
def lagrangian_dynamics(model, q, q_dot):
   #Dynamics from the obtained Lagrangian
    q.requires_grad_(True)
    q_dot.requires_grad_(True)

    # Lagrangian
    L = model(q, q_dot)

    # ∂L/∂q
    dL_dq = torch.autograd.grad(
        L.sum(), q, create_graph=True
    )[0]

    # ∂L/∂q_dot
    dL_dqdot = torch.autograd.grad(
        L.sum(), q_dot, create_graph=True
    )[0]

    # d/dt(∂L/∂q_dot)
    ddt_dL_dqdot = [] # We save the temporal derivative 

    for i in range(q_dot.shape[1]): # We cover the coordenates,  in this case the 2 angles
        grad_q = torch.autograd.grad(
            dL_dqdot[:, i].sum(), q, create_graph=True
        )[0]

        grad_qdot = torch.autograd.grad(
            dL_dqdot[:, i].sum(), q_dot, create_graph=True
        )[0]

        # regla de la cadena
        total = grad_q * q_dot + grad_qdot
        total = total.sum(dim=1)

        ddt_dL_dqdot.append(total)

    ddt_dL_dqdot = torch.stack(ddt_dL_dqdot, dim=1)

    # Ecuación final
    q_ddot = ddt_dL_dqdot - dL_dq

    return q_ddot



#  LIQUID NEURAL NETWORK 
class LiquidNN(nn.Module):
    def __init__(self, input_size=4, hidden_size=32, output_size=2):
        super().__init__()

        self.hidden_size = hidden_size

        self.fc_in = nn.Linear(input_size, hidden_size)
        self.fc_hidden = nn.Linear(hidden_size, hidden_size)

        self.tau = nn.Parameter(torch.ones(hidden_size))  # Adaptative times, each neuron has its own temporal dynamic.

        self.fc_out = nn.Linear(hidden_size, output_size)

    def forward(self, x, h):
        """
        x: [batch, 4]
        h: [batch, hidden]
        """

        # dinámica continua aproximada
        dh = torch.tanh(self.fc_in(x) + self.fc_hidden(h) - h) / self.tau

        h_next = h + dh # Euler type integration

        y = self.fc_out(h_next)

        return y, h_next



#  HYBRID MODEL (LAGRANGIAN + LIQUID)
class HybridModel(nn.Module):
    def __init__(self):
        super().__init__()
        # Two independent models
        self.lagrangian = LagrangianNN()
        self.liquid = LiquidNN()
    def forward(self, x, h, use_lagrangian=True):
        q = x[:, :2]
        q_dot = x[:, 2:]
        if use_lagrangian:
            q_ddot_phys = lagrangian_dynamics(self.lagrangian, q, q_dot)
        else:
            q_ddot_phys = None
        q_ddot_pred, h_next = self.liquid(x, h)
        
        return q_ddot_pred, q_ddot_phys, h_next
        



#  UTILITY: INIT HIDDEN STATE
def init_hidden(batch_size, hidden_size, device):
    return torch.zeros(batch_size, hidden_size).to(device)

def f_dynamics(model, x, h, X_mean, X_std, Y_mean, Y_std):
    with torch.no_grad():
        q_ddot_pred, _, h = model(x, h, use_lagrangian=False)
    
    # pasar a físico
    q_ddot = q_ddot_pred * Y_std + Y_mean

    x_real = x * X_std + X_mean

    q = x_real[:, :2]
    q_dot = x_real[:, 2:]

    dxdt = torch.cat([q_dot, q_ddot], dim=1)

    return dxdt, h

def rollout(X_mean, X_std, Y_mean, Y_std, device, model, x0, steps, dt):

    model.eval()

    # normalizar estado inicial
    x = (x0 - X_mean) / X_std

    x = x.unsqueeze(0).to(device)  # [1,4]

    h = init_hidden(1, 32, device)

    trajectory = []

    for _ in range(steps):
        x_real = x * X_std + X_mean
        k1, _ = f_dynamics(model, x, h, X_mean, X_std, Y_mean, Y_std)
        k2, _ = f_dynamics(model, x + 0.5 * dt * k1, h, X_mean, X_std, Y_mean, Y_std)
        k3, _ = f_dynamics(model, x + 0.5 * dt * k2, h, X_mean, X_std, Y_mean, Y_std)
        k4, _ = f_dynamics(model, x + dt * k3, h, X_mean, X_std, Y_mean, Y_std)
        x_real = x_real + (dt / 6) * (k1 + 2*k2 + 2*k3 + k4)
        # volver a normalizado
        x = (x_real - X_mean) / X_std
        trajectory.append(x.cpu().numpy())
    return trajectory