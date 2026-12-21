import os
import torch

# Riproducibilità
SEED: int = 42

# Device (usa GPU se disponibile, altrimenti CPU)
DEVICE: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Architettura (784 -> 128 -> 128 -> 128 -> 10)
INPUT_DIM: int = 784
HIDDEN_DIM: int = 128
NUM_CLASSES: int = 10

# Dataset e DataLoader (hold-out su MNIST)
DATA_DIR: str = "data"
TRAIN_SIZE: int = 10000
VAL_SIZE: int = 2000
BATCH_SIZE: int = 128

# Iperparametri di training
EPOCHS: int = 20
LEARNING_RATE: float = 0.05  # Con SGD evidenzia bene le differenze tra i gradienti

# Griglia sperimentale P2 (3 attivazioni x 2 inizializzazioni = 6 esperimenti)
ACTIVATIONS: list[str] = ["sigmoid", "tanh", "relu"]
INITIALIZATIONS: list[str] = ["appropriate", "normal_small"]

# Cartelle di output
RESULTS_DIR: str = "results"
METRICS_FILE: str = os.path.join(RESULTS_DIR, "metrics.json")
FIGURES_DIR: str = "figures"