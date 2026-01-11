import pickle

from datasets import Image, Dataset as HFDataset  # type: ignore
from torch_geometric.data import DataLoader as DataLoaderGeo
from torch_geometric.data import Dataset
from torchvision import transforms  # type: ignore
from transformers import AutoTokenizer, T5Tokenizer  # type: ignore

from mol2cap.backbones.graph.graph_featurizer import GraphFeaturizer


class MultimodalMoleculeCaptioning(Dataset):
    def __init__(
        self,
        tokenizer: T5Tokenizer,
        dataset_path_graph: str,
        dataset_path_parquet: str,
        roberta_pretrained_model_name_or_path: str,
        input_max_length=512,
        output_max_length=512,
    ):
        super().__init__()
        self.dataset = HFDataset.from_parquet(dataset_path_parquet).cast_column(
            "image", Image()
        )
        with open(dataset_path_graph, "rb") as f:
            pkl_data = pickle.load(f)  # TODO
        self.tokenizer = tokenizer
        self.input_max_length = input_max_length
        self.output_max_length = output_max_length

        self.roberta_tokenizer = AutoTokenizer.from_pretrained(
            roberta_pretrained_model_name_or_path
        )

        self.image_transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )

        self.graph_featurizer = GraphFeaturizer({"name": "ogb"})

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index, add_padding=True):
        sample = self.dataset[index]

        sample_selfies = sample["SELFIES"]
        sample_caption = sample["description"]
        sample_smiles = sample["SMILES"]
        sample_image = sample["image"]

        task_definition = "Definition: You are given a molecule SELFIES. Your job is to generate the molecule description in English that fits the molecule SELFIES.\n\n"
        task_input = f"Now complete the following example -\nInput: <bom>{sample_selfies}<eom>\nOutput: "

        model_input = task_definition + task_input

        if add_padding:
            input = self.tokenizer(
                model_input,
                add_special_tokens=True,
                max_length=self.input_max_length,
                padding="max_length",
                truncation=True,
                return_attention_mask=True,
                return_tensors="pt",
            )

            output = self.tokenizer(
                sample_caption,
                add_special_tokens=True,
                max_length=self.output_max_length,
                padding="max_length",
                truncation=True,
                return_attention_mask=True,
                return_tensors="pt",
            )
        else:
            input = self.tokenizer(
                model_input,
                add_special_tokens=True,
                return_attention_mask=True,
                return_tensors="pt",
            )

            output = self.tokenizer(
                sample_caption,
                add_special_tokens=True,
                return_attention_mask=True,
                return_tensors="pt",
            )

        smiles_input = self.roberta_tokenizer(
            sample_smiles,
            add_special_tokens=True,
            max_length=512,
            padding="max_length",
            truncation=True,
            return_attention_mask=True,
            return_tensors="pt",
        )

        input_ids = input["input_ids"].flatten()
        attention_mask = input["attention_mask"].flatten()
        labels = output["input_ids"].flatten()

        smiles_input_ids = smiles_input["input_ids"].flatten()
        smiles_attention_mask = smiles_input["attention_mask"].flatten()

        graph = self.graph_featurizer(sample_smiles)

        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
            "images": self.image_transform(sample_image.convert("L").convert("RGB")),
            "smiles": sample_smiles,
            "smiles_input_ids": smiles_input_ids,
            "smiles_attention_mask": smiles_attention_mask,
            "canonical": sample_smiles,
            "selfies": sample_selfies,
            "graph": graph,
            "caption": sample_caption,
        }


def get_dataloaders(
    dataset_path_graph: str,
    dataset_path_parquet: str,
    roberta_pretrained_model_name_or_path: str,
    tokenizer,
    batch_size=8,
    num_workers=4,
    split: str = "train",
):
    dataset = MultimodalMoleculeCaptioning(
        dataset_path_graph=dataset_path_graph,
        roberta_pretrained_model_name_or_path=roberta_pretrained_model_name_or_path,
        tokenizer=tokenizer,
        dataset_path_parquet=dataset_path_parquet,
        input_max_length=512,
        output_max_length=512,
    )
    return DataLoaderGeo(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=(split == "train"),
        pin_memory=True,
    )
