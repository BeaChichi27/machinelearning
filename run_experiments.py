from typing import Dict, List, Tuple
import torch
from torch.utils.data import DataLoader
from model import MLPClassifier
from dataset import prepare_data
from engine import train_one_epoch, evaluate, compute_layer_gradient_norms

def set_seed(seed: int) -> None:
    pass

# Fissa i seed per Python, NumPy e PyTorch per garantire riproducibilità.

def run_experiment(
    activation_name: str,
    init_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    fixed_eval_batch: Tuple[torch.Tensor, torch.Tensor],
    epochs: int,
    lr: float,
    seed: int,
    device: torch.device,
) -> Dict[str, List[float]]:
    pass
    
# Esegue un singolo esperimento completo (modello + training loop + logging).
# Restituisce un dizionario con le liste per epoca:
# 'train_loss', 'val_loss', 'val_acc', 'grad_norm_first', 'grad_norm_last'.

def save_results(results: Dict[str, Dict[str, List[float]]], filepath: str) -> None:
    pass
# Salva le metriche di tutti gli esperimenti in formato JSON o CSV.

if __name__ == "__main__":
    BATCH_SIZE = 64
    EPOCHS = 20
    LR = 1e-3
    SEED = 42
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    activations = ["relu", "tanh", "sigmoid"]
    initializations = ["xavier", "kaiming"]

    train_loader, val_loader = prepare_data(batch_size=BATCH_SIZE)
    fixed_eval_batch = next(iter(val_loader))

    results: Dict[str, Dict[str, List[float]]] = {}
    for activation_name in activations:
        for init_name in initializations:
            name = f"{activation_name}_{init_name}"
            results[name] = run_experiment(
                activation_name,
                init_name,
                train_loader,
                val_loader,
                fixed_eval_batch,
                EPOCHS,
                LR,
                SEED,
                device,
            )

    save_results(results, "experiment_results.json")

    try:
        import matplotlib.pyplot as plt  # pyright: ignore[reportMissingModuleSource]

        for metric in ("train_loss", "val_loss", "val_acc"):
            plt.figure()
            for name, history in results.items():
                plt.plot(history[metric], label=name)
            plt.xlabel("Epoca")
            plt.ylabel(metric)
            plt.title(metric)
            plt.legend()
            plt.tight_layout()
            plt.savefig(f"{metric}.png")
            plt.close()
    except ImportError:
        pass