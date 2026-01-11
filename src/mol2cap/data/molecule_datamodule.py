from pathlib import Path

import lightning as L
from transformers import AutoTokenizer  # type: ignore

from mol2cap.data.utils import process_graph_to_smiles
from mol2cap.data.dataset_module import get_dataloaders


class MoleculeDatamodule(L.LightningDataModule):
    """DataModule for loading molecule captioning datasets."""

    def __init__(
        self,
        roberta_pretrained_model_name_or_path: str,
        root_dir: str,
        tokenizer: AutoTokenizer,
        batch_size: int = 1,
        num_workers: int = 0,
        seed: int = 42,
    ):
        super().__init__()
        self.root_dir = root_dir
        self.roberta_pretrained_model_name_or_path = (
            roberta_pretrained_model_name_or_path
        )
        self.batch_size = batch_size
        self.seed = int(seed)
        self.num_workers = num_workers
        self.tokenizer = tokenizer

    def prepare_data(self) -> None:
        for dataset_type in ["test", "train", "validation"]:
            path = Path(self.root_dir) / f"{dataset_type}_graphs_with_smiles.parquet"
            if path.exists():
                print(f"Found existing processed data at {path}, skipping processing.")
                continue
            process_graph_to_smiles(
                process_path_pickle=Path(self.root_dir) / f"{dataset_type}_graphs.pkl",
                output_path_parquet=path,
            )

    def setup(self, stage: str | None = None) -> None:
        self.train_loader = get_dataloaders(
            roberta_pretrained_model_name_or_path=self.roberta_pretrained_model_name_or_path,
            dataset_path_graph=f"{self.root_dir}/train_graphs.pkl",
            dataset_path_parquet=f"{self.root_dir}/train_graphs_with_smiles.parquet",
            tokenizer=self.tokenizer,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            split="train",
        )

        self.val_loader = get_dataloaders(
            roberta_pretrained_model_name_or_path=self.roberta_pretrained_model_name_or_path,
            dataset_path_graph=f"{self.root_dir}/validation_graphs.pkl",
            dataset_path_parquet=f"{self.root_dir}/validation_graphs_with_smiles.parquet",
            tokenizer=self.tokenizer,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            split="validation",
        )

    def train_dataloader(self):
        return self.train_loader

    def val_dataloader(self):
        return self.val_loader
