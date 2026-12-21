import torch
import torch.nn as nn


class MLPClassifier(nn.Module):
    """
    Rete fully connected per MNIST: 784 -> 128 -> 128 -> 128 -> 10.
    Supporta attivazioni configurabili ('sigmoid', 'tanh', 'relu') e
    due schemi di inizializzazione dei pesi ('appropriate', 'normal_small').
    """

    def __init__(
        self,
        activation_name: str,
        init_name: str,
        input_dim: int = 784,
        hidden_dim: int = 128,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        self.activation_name = activation_name.lower()
        self.init_name = init_name.lower()

        # Definizione dei 4 layer lineari (pesi W^(l) e bias b^(l))
        self.fc1 = nn.Linear(input_dim, hidden_dim)   # 784 -> 128 (1° hidden layer)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)  # 128 -> 128 (2° hidden layer)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)  # 128 -> 128 (3° hidden layer)
        self.fc4 = nn.Linear(hidden_dim, num_classes) # 128 -> 10  (Output layer)

        # Funzione di attivazione g(.)
        self.activation = self._get_activation(self.activation_name)

        # Inizializzazione dei pesi
        self._init_weights(self.init_name, self.activation_name)

    def _get_activation(self, activation_name: str) -> nn.Module:
        """Restituisce il modulo di attivazione richiesto."""
        if activation_name == "sigmoid":
            return nn.Sigmoid()
        elif activation_name == "tanh":
            return nn.Tanh()
        elif activation_name == "relu":
            return nn.ReLU()
        else:
            raise ValueError(f"Attivazione non supportata: {activation_name}")

    def _init_weights(self, init_name: str, activation_name: str) -> None:
        """
        Inizializza pesi e bias dei layer lineari:
        - 'appropriate': Xavier/Glorot per sigmoid e tanh, He/Kaiming per relu.
        - 'normal_small': distribuzione normale N(0, 0.01^2) per tutti i layer.
        """
        for layer in [self.fc1, self.fc2, self.fc3, self.fc4]:
            if init_name == "appropriate":
                if activation_name == "relu" and layer is not self.fc4:
                    nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                else:
                    nn.init.xavier_normal_(layer.weight)
            elif init_name == "normal_small":
                nn.init.normal_(layer.weight, mean=0.0, std=0.01)
            else:
                raise ValueError(f"Inizializzazione non supportata: {init_name}")

            # Bias inizializzati a zero
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass:
        x in ingresso ha forma (B, 1, 28, 28) oppure già appiattita (B, 784).
        Restituisce i logits di forma (B, 10) senza softmax finale.
        """
        # 1. Appiattimento: da (B, 1, 28, 28) a (B, 784) -> Z^(0) = X
        x = x.view(x.size(0), -1)

        # 2. Primo hidden layer: A^(1) = X (W^(1))^T + b^(1),  Z^(1) = g(A^(1))
        a1 = self.fc1(x)
        z1 = self.activation(a1)

        # 3. Secondo hidden layer: A^(2) = Z^(1) (W^(2))^T + b^(2),  Z^(2) = g(A^(2))
        a2 = self.fc2(z1)
        z2 = self.activation(a2)

        # 4. Terzo hidden layer: A^(3) = Z^(2) (W^(3))^T + b^(3),  Z^(3) = g(A^(3))
        a3 = self.fc3(z2)
        z3 = self.activation(a3)

        # 5. Output layer: A^(4) = Z^(3) (W^(4))^T + b^(4) (logits grezzi)
        logits = self.fc4(z3)

        return logits