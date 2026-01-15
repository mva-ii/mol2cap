# Mol2Cap: Multimodal Molecular Captioning

## Authors

- Armand Blin
- Romain Cargnello
- Simon Sassi

A PyTorch implementation of a multimodal molecular captioning system that generates natural language descriptions of molecules by fusing visual, SMILES, and graph representations.

## Overview

This project implements **XMolCap**, a multimodal fusion model for molecular captioning that combines:

- **Visual features** from Swin Transformer (2D molecular images)
- **SMILES features** from SciBERT (textual molecular representation)
- **Graph features** from MoMu GNN (3D molecular structure)
- **Language model** T5 for text generation

## Installation

### Prerequisites

- Python >= 3.10
- CUDA-capable GPU (recommended)

### Setup

1. Install dependencies using `uv`:

```bash
uv sync
```

Or using pip:

```bash
pip install -e .
```

2. Set up Kaggle credentials (for data access):

```bash
kagglehub login
```

3. Set up Weights & Biases (for experiment tracking):

```bash
wandb login
```

## Usage

### Training

Train the model with default settings:

```bash
uv run python train_mol2cap.py --cuda
```

Customize training parameters:

```bash
uv run python train_mol2cap.py \
    --cuda \
    --epochs 50 \
    --batch_size 8 \
    --grad_accum 32 \
    --num_devices 4 \
    --lr 1e-4 \
    --model_config src/mol2cap/configs/config_train.yaml \
    --output_folder weights/
```

### Evaluation

Evaluate a trained model:

```bash
uv run python eval_mol2cap.py
```

## Project Structure

```
mol2cap/
├── src/mol2cap/
│   ├── backbones/          # Model backbones
│   │   ├── graph/          # Graph neural networks (MoMu)
│   │   ├── lang/           # Language models (T5, BERT)
│   │   └── vision/         # Vision models (Swin)
│   ├── configs/            # Configuration files
│   ├── data/               # Data modules and utilities
│   ├── metric_evaluator/   # Evaluation metrics
│   └── t5_multimodal_model.py  # Main model
├── train_mol2cap.py        # Training script
├── eval_mol2cap.py         # Evaluation script
├── inference.py            # Inference utilities
└── weights/                # Model checkpoints
```

## Configuration

Model configuration is managed through YAML files in `src/mol2cap/configs/`. Key settings include:

- Multimodal fusion parameters
- Feature dimensions
- Model architecture choices
- Training hyperparameters

## References

- Tran, Duong Thanh, Nguyen, Nguyen Doan Hieu, Pham, Nhat Truong, Rakkiyappan, Rajan, Karki, Rajendra, & Manavalan, Balachandran. (2025). **XMolCap: Advancing Molecular Captioning through Multimodal Fusion and Explainable Graph Neural Networks**. _IEEE Journal of Biomedical and Health Informatics_, 1-12. [https://doi.org/10.1109/JBHI.2025.3572910](https://doi.org/10.1109/JBHI.2025.3572910)
