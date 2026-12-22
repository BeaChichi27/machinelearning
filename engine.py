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
    """
    Calcola forward e backward sul mini-batch fisso SENZA aggiornare i pesi.
    Restituisce la norma L2 (Frobenius) dei gradienti di:
    - primo hidden layer (model.fc1.weight.grad)
    - ultimo hidden layer (model.fc3.weight.grad)
    """
    model.eval()
    model.zero_grad()

    images, labels = fixed_batch
    images = images.to(device)
    labels = labels.to(device)

    # Forward e backward pass sul mini-batch fisso (senza optimizer.step)
    logits = model(images)
    loss = criterion(logits, labels)
    loss.backward()

    # Estrazione della norma L2 dei gradienti di W^(1) e W^(3)
    grad_first = model.fc1.weight.grad
    grad_last = model.fc3.weight.grad

    norm_first = grad_first.norm(2).item() if grad_first is not None else 0.0
    norm_last = grad_last.norm(2).item() if grad_last is not None else 0.0

    # Pulizia dei gradienti per non sporcare i passi successivi
    model.zero_grad()

    return norm_first, norm_last


def train_one_epoch(
    model: MLPClassifier,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Esegue un'epoca di training e restituisce la training loss media."""
    model.train()
    running_loss = 0.0
    total_samples = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        # 1. Azzera i gradienti del passo precedente
        optimizer.zero_grad()

        # 2. Forward pass + calcolo Cross-Entropy Loss
        logits = model(images)
        loss = criterion(logits, labels)

        # 3. Backpropagation + aggiornamento dei pesi
        loss.backward()
        optimizer.step()

        # Accumula la loss pesata sul numero di esempi nel batch
        batch_size = images.size(0)
        running_loss += loss.item() * batch_size
        total_samples += batch_size

    return running_loss / total_samples


def evaluate(
    model: MLPClassifier,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """Valuta il modello su val_loader e restituisce (val_loss, val_accuracy)."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total_samples = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            batch_size = images.size(0)
            running_loss += loss.item() * batch_size

            # Classe predetta = indice del logit massimo
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total_samples += batch_size

    val_loss = running_loss / total_samples
    val_accuracy = correct / total_samples

    return val_loss, val_accuracy