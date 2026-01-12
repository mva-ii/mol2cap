from pathlib import Path

import kagglehub  # type: ignore
import lightning as L
from transformers import AutoTokenizer  # type: ignore

from mol2cap.data.dataset_module import get_dataloaders
from mol2cap.data.utils import process_graph_to_smiles

kagglehub.login()


class MoleculeDatamodule(L.LightningDataModule):
    """DataModule for loading molecule captioning datasets."""

    def __init__(
        self,
        roberta_pretrained_model_name_or_path: str,
        tokenizer: AutoTokenizer,
        batch_size: int = 1,
        num_workers: int = 0,
        seed: int = 42,
    ):
        super().__init__()
        self.roberta_pretrained_model_name_or_path = (
            roberta_pretrained_model_name_or_path
        )
        self.batch_size = batch_size
        self.seed = int(seed)
        self.num_workers = num_workers
        self.tokenizer = tokenizer
        self.base_line_data_dir: None | Path = None

    def prepare_data(self) -> None:
        self.base_line_data_dir = Path(
            kagglehub.competition_download("molecular-graph-captioning")
            / Path("data_baseline")
            / Path("data")
        )

        for dataset_type in ["test", "train", "validation"]:
            path = (
                self.base_line_data_dir / f"{dataset_type}_graphs_with_smiles.parquet"
            )
            if path.exists():
                print(f"Found existing processed data at {path}, skipping processing.")
                continue
            process_graph_to_smiles(
                process_path_pickle=self.base_line_data_dir
                / f"{dataset_type}_graphs.pkl",
                output_path_parquet=path,
            )

    def setup(self, stage: str | None = None) -> None:
        # To avoid re-loading the data
        if hasattr(self, "train_dataset"):
            return
        self.train_loader = get_dataloaders(
            roberta_pretrained_model_name_or_path=self.roberta_pretrained_model_name_or_path,
            dataset_path_parquet=f"{self.base_line_data_dir}/train_graphs_with_smiles.parquet",
            tokenizer=self.tokenizer,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            split="train",
        )

        self.train_dataset = self.train_loader.dataset

        self.val_loader = get_dataloaders(
            roberta_pretrained_model_name_or_path=self.roberta_pretrained_model_name_or_path,
            dataset_path_parquet=f"{self.base_line_data_dir}/validation_graphs_with_smiles.parquet",
            tokenizer=self.tokenizer,
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            split="validation",
        )

        self.val_dataset = self.val_loader.dataset

    def train_dataloader(self):
        return self.train_loader

    def val_dataloader(self):
        return self.val_loader
