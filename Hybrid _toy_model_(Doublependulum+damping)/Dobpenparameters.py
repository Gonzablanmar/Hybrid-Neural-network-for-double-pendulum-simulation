import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

epochs = 20
batch_size = 64
lr = 1e-3
dt = 0.02   # Has to be the same as the dataset, in case of sensors the sonsor's time-step
