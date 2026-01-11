import hashlib
import pickle
from multiprocessing import cpu_count
from pathlib import Path

import pandas as pd
import selfies as sf  # type: ignore
from datasets import Dataset, Image  # type: ignore
from joblib import Parallel, delayed
from rdkit import Chem
from rdkit.Chem import Draw
from torch_geometric.utils.smiles import to_rdmol
from tqdm.auto import tqdm


def process_graph_to_smiles(
    process_path_pickle: Path,
    output_path_parquet: Path,
    n_jobs: int | None = cpu_count(),
) -> None:
    """Convert a pickle file of graph data to a parquet file with SMILES and SELFIES representations."""

    path = str(process_path_pickle)
    with open(path, "rb") as f:
        pkl_data = pickle.load(f)

    def graph_fingerprint(data):
        parts = []

        parts.append(data.edge_index.cpu().numpy().tobytes())

        if hasattr(data, "x") and data.x is not None:
            parts.append(data.x.cpu().numpy().tobytes())

        if hasattr(data, "edge_attr") and data.edge_attr is not None:
            parts.append(data.edge_attr.cpu().numpy().tobytes())

        return hashlib.sha256(b"".join(parts)).hexdigest()

    rows = []

    for i, data in enumerate(tqdm(pkl_data)):
        mol = to_rdmol(data)
        rows.append(
            {
                "id": data.id,
                "description": getattr(data, "description", None),
                "molecule": mol,
                "data": data,
            }
        )
    df_pkl_data = pd.DataFrame(rows)

    def apply_parallel_joblib(df, func):
        results = Parallel(n_jobs=n_jobs, verbose=10)(
            delayed(func)(data) for data in df
        )
        return results

    df_pkl_data["fp"] = apply_parallel_joblib(df_pkl_data["data"], graph_fingerprint)

    df_pkl_data["SMILES"] = df_pkl_data["molecule"].map(Chem.MolToSmiles)
    df_pkl_data["SMILES_EXPORT"] = df_pkl_data["molecule"].map(
        lambda m: Chem.MolToSmiles(m, kekuleSmiles=True),
    )
    df_pkl_data["SELFIES"] = df_pkl_data["SMILES_EXPORT"].map(
        lambda smile: sf.encoder(smile, strict=False)
    )

    def smile_to_draw(smile):
        mol = Chem.MolFromSmiles(smile)
        return Image().encode_example(Draw.MolToImage(mol, size=(512, 512)))

    df_pkl_data["image"] = apply_parallel_joblib(df_pkl_data["SMILES"], smile_to_draw)

    # print count of duplicated fingerprints
    fp_counts = df_pkl_data["fp"].value_counts()
    num_duplicates = fp_counts[fp_counts > 1].sum() - len(fp_counts[fp_counts > 1])
    print(
        f"Number of duplicated dropped molecules (duplicated graphs): {num_duplicates}"
    )
    # drop duplicated fingerprints, count them before
    df_pkl_data_filtered = df_pkl_data.drop_duplicates(subset=["fp"]).reset_index(
        drop=True
    )

    df_export = df_pkl_data_filtered[
        ["id", "description", "SELFIES", "SMILES", "image"]
    ]
    Dataset.from_pandas(df_export).to_parquet(str(output_path_parquet))
