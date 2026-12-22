from typing import Tuple
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms # type: ignore


def prepare_data(
    batch_size: int,
    train_size: int,
    val_size: int,
    seed: int,
    data_dir: str = "data",
) -> Tuple[DataLoader, DataLoader, Tuple[torch.Tensor, torch.Tensor]]:
    """
    Carica MNIST, applica la normalizzazione standard, crea gli split train/validation
    in modo riproducibile e restituisce:
    - train_loader: DataLoader per il training
    - val_loader: DataLoader per la validazione
    - fixed_eval_batch: tupla (images, labels) fissa per la misura dei gradienti.
    """
    # Trasformazione standard per MNIST: tensore [0, 1] -> normalizzato (media 0, std 1)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])

    # Scarica (se non presente) il dataset di training ufficiale di MNIST (60.000 immagini)
    full_train_dataset = datasets.MNIST(
        root=data_dir,
        train=True,
        download=True,
        transform=transform,
    )

    if train_size + val_size > len(full_train_dataset):
        raise ValueError(
            f"train_size ({train_size}) + val_size ({val_size}) supera "
            f"la dimensione di MNIST ({len(full_train_dataset)})."
        )

    # Permutazione casuale ma riproducibile degli indici
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(full_train_dataset), generator=generator).tolist()

    train_indices = indices[:train_size]
    val_indices = indices[train_size : train_size + val_size]

    train_subset = Subset(full_train_dataset, train_indices)
    val_subset = Subset(full_train_dataset, val_indices)

    # DataLoader: shuffle=True per il training (con generator fisso), False per la validazione
    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
    )

    # Estrae un singolo mini-batch fisso dal validation set per misurare i gradienti
    # sempre sugli stessi identici esempi in tutti e 6 gli esperimenti
    fixed_images, fixed_labels = next(iter(val_loader))
    fixed_eval_batch = (fixed_images.clone(), fixed_labels.clone())

    return train_loader, val_loader, fixed_eval_batch