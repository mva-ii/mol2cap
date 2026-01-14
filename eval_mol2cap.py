import csv
import os
import pickle
from argparse import Namespace
from pathlib import Path
import yaml
from rdkit import Chem
from torch_geometric.utils.smiles import to_rdmol
from tqdm import tqdm
import pandas as pd

from inference import Inferencer
from mol2cap.utils import set_nested_attr
import app_config
import kagglehub  # type: ignore
from kagglehub.config import get_kaggle_credentials  # type: ignore

if not get_kaggle_credentials():
    kagglehub.login()

base_line_data_dir = Path(
    kagglehub.competition_download("molecular-graph-captioning")
    / Path("data_baseline")
    / Path("data")
)


def define_model(model_config_path, ckpt_path):
    args = Namespace()
    with open(model_config_path, "r", encoding="utf-8") as f:
        model_config = yaml.safe_load(f)
    for key, value in model_config.items():
        set_nested_attr(args, key, value)

    args.cuda = False
    args.checkpoint_path = ckpt_path

    model = Inferencer(args)
    return model


model = define_model(app_config.CFG_PATH, app_config.CKPT_PATH)


def molecule_captioning(
    model, molecule_strings, batch_size, num_beams, do_sample, temperature
):
    return model.forward(
        list_of_smiles_seqs=molecule_strings,
        batch_size=batch_size,
        num_beams=num_beams,
        do_sample=do_sample,
        temperature=temperature,
    )


def _append_rows_to_csv(csv_path: str, rows: list[dict], write_header: bool) -> None:
    if not rows:
        return

    fieldnames = list(rows[0].keys())
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


path = base_line_data_dir / "test_graphs.pkl"
with open(path, "rb") as f:
    pkl_data = pickle.load(f)

rows = []
for i, data in enumerate(tqdm(pkl_data, desc="Converting graphs", unit="mol")):
    mol = to_rdmol(data)
    rows.append(
        {
            "idx": data.id,
            "description": getattr(data, "description", None),
            "smiles": Chem.MolToSmiles(mol),  # noqa: E1101 # type: ignore
        }
    )

df_pkl_data = pd.DataFrame(rows)

output_csv_path = "captions_from_smiles.csv"
batch_size = 5
num_beams = 1
do_sample = False
temperature = 1.0

# Incremental saving configuration:
# - batch_size is the molecule batch size sent to the model
# - write_every_n_batches=1 means: write after every batch of `batch_size` molecules
write_every_n_batches = 1

if os.path.exists(output_csv_path):
    os.remove(output_csv_path)

buffer_rows: list[dict] = []
batches_since_write = 0
did_write_header = False

smiles_list = df_pkl_data["smiles"].tolist()
num_molecules = len(smiles_list)

for start in tqdm(
    range(0, num_molecules, batch_size),
    desc="Captioning",
    unit="batch",
    total=(num_molecules + batch_size - 1) // batch_size,
):
    batch_smiles = smiles_list[start : start + batch_size]
    batch_captions = molecule_captioning(
        model,
        batch_smiles,
        batch_size=len(batch_smiles),
        num_beams=num_beams,
        do_sample=do_sample,
        temperature=temperature,
    )

    for offset, caption in enumerate(batch_captions):
        row_idx = start + offset
        buffer_rows.append(
            {
                "ID": df_pkl_data.at[row_idx, "idx"],
                "smiles": df_pkl_data.at[row_idx, "smiles"],
                "description": caption,
            }
        )

    batches_since_write += 1
    if batches_since_write >= write_every_n_batches:
        _append_rows_to_csv(
            output_csv_path, buffer_rows, write_header=not did_write_header
        )
        did_write_header = True
        buffer_rows.clear()
        batches_since_write = 0

_append_rows_to_csv(output_csv_path, buffer_rows, write_header=not did_write_header)
