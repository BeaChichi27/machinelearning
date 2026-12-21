from typing import Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from model import MLPClassifier

def compute_layer_gradient_norms(

model: MLPClassifier,

fixed_batch: Tuple[torch.Tensor, torch.Tensor],

criterion: nn.Module,

device: torch.device,

) -> Tuple[float, float]:
    pass



# Calcola forward e backward sul mini-batch fisso SENZA aggiornare i pesi.

# Restituisce la norma L2 dei gradienti di:

# primo hidden layer (model.fc1.weight.grad)
# ultimo hidden layer (model.fc3.weight.grad)

def train_one_epoch(

model: MLPClassifier,

train_loader: DataLoader,

criterion: nn.Module,

optimizer: torch.optim.Optimizer,

device: torch.device,

) -> float:
    pass

# Esegue un'epoca di training e restituisce la training loss media.


def evaluate(

model: MLPClassifier,

val_loader: DataLoader,

criterion: nn.Module,

device: torch.device,

) -> Tuple[float, float]:
    pass

# Valuta il modello su val_loader e restituisce (val_loss, val_accuracy).
