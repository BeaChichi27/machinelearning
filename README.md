# Activation Functions and Learning (NNDL – Project P2)

Studio teorico ed empirico sul comportamento delle funzioni di attivazione **Sigmoid**, **Tanh** e **ReLU** in una rete neurale fully connected addestrata su **MNIST**, con focus sull'inizializzazione dei pesi e sul fenomeno del *vanishing gradient*.

## Panoramica Sperimentale

| Componente | Configurazione |
|---|---|
| **Architettura** | MLP $784 \to 128 \to 128 \to 128 \to 10$ |
| **Dataset** | MNIST (split riproducibile: `10.000` train / `2.000` validation) |
| **Attivazioni** | `sigmoid`, `tanh`, `relu` |
| **Inizializzazioni** | `appropriate` (Xavier per Sigmoid/Tanh, He per ReLU) vs `normal_small` ($\mathcal{N}(0, 0.01^2)$) |
| **Ottimizzazione** | SGD (`lr = 0.05`), `CrossEntropyLoss`, `batch_size = 128`, `epochs = 20` |
| **Analisi Gradienti** | Norma $L_2$ dei gradienti di `fc1` (1° hidden layer) e `fc3` (3° hidden layer) su mini-batch fisso |

## Struttura del Repository

```text
.
├── config.py             # Iperparametri, seed, griglia sperimentale e percorsi
├── dataset.py            # Caricamento MNIST, split train/val e mini-batch fisso
├── model.py              # Definizione di MLPClassifier, attivazioni e inizializzazioni
├── engine.py             # Training loop, validazione e misura della norma dei gradienti
├── run_experiments.py    # Orchestrazione delle 6 run e salvataggio in results/metrics.json
├── make_plots.py         # Generazione dei grafici comparativi in figures/
├── DOCUMENTAZIONE.md     # Documentazione tecnica dettagliata del progetto
├── .gitignore            # Esclusione di data/, cache Python e file pesanti
├── data/                 # Dataset MNIST (scaricato automaticamente, non tracciato)
├── results/              # Metriche salvate in formato JSON
└── figures/              # Grafici generati per la presentazione
```

## Setup dell'Ambiente (Linux / WSL)

1. **Crea e attiva un ambiente virtuale Python:**
   ```bash
   python3 -m venv ~/venv_nndl
   source ~/venv_nndl/bin/activate
   ```

2. **Installa le dipendenze (PyTorch versione CPU):**
   ```bash
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   pip install matplotlib
   ```

3. **Verifica rapida della pipeline dati e del modello:**
   ```bash
   python -c "import torch; from model import MLPClassifier; print(MLPClassifier('relu', 'appropriate')(torch.randn(32, 1, 28, 28)).shape)"
   ```

## Stato di Avanzamento

- [x] Impostazione matematica (architettura, backpropagation, derivate e inizializzazioni)
- [x] Configurazione ambiente virtuale PyTorch e repository GitHub
- [x] `config.py` – configurazione centralizzata
- [x] `dataset.py` – caricamento MNIST, split e mini-batch fisso (verificato)
- [x] `model.py` – `MLPClassifier` e forward pass su 6 configurazioni (verificato)
- [x] `engine.py` – training loop, validazione e calcolo norme dei gradienti
- [ ] `run_experiments.py` – esecuzione dei 6 esperimenti e salvataggio metriche
- [ ] `make_plots.py` – generazione grafici comparativi
- [ ] Analisi dei risultati e slide finali

## Riferimenti

* C. Nwankpa, W. Ijomah, A. Gachagan, S. Marshall, *"Activation Functions: Comparison of Trends in Practice and Research for Deep Learning"*, arXiv:1811.03378 (2018).