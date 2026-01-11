from dataclasses import dataclass

import torch.nn as nn
from huggingface_hub import PyTorchModelHubMixin

from mol2cap.backbones.graph.momu_gnn import MoMuGNN


@dataclass
class MoMuConfig:
    gin_hidden_dim: int
    gin_num_layers: int
    drop_ratio: float
    graph_pooling: str
    graph_self: bool
    bert_dropout: float
    bert_hidden_dim: int
    projection_dim: int


class MoMu(nn.Module, PyTorchModelHubMixin):
    def __init__(self, config: MoMuConfig):
        super(MoMu, self).__init__()

        self.gin_hidden_dim = config.gin_hidden_dim
        self.gin_num_layers = config.gin_num_layers
        self.drop_ratio = config.drop_ratio
        self.graph_pooling = config.graph_pooling
        self.graph_self = config.graph_self
        self.bert_dropout = config.bert_dropout
        self.bert_hidden_dim = config.bert_hidden_dim
        self.projection_dim = config.projection_dim

        self.graph_encoder = MoMuGNN(
            num_layer=self.gin_num_layers,
            emb_dim=self.gin_hidden_dim,
            gnn_type="gin",
            drop_ratio=self.drop_ratio,
            JK="last",
        )

    def encode_structure(self, structure):
        h, seq_h, seq_h_mask = self.graph_encoder(structure)
        return h, seq_h, seq_h_mask


# To upload the model to the hub, uncomment and run the following code:
# model = MoMu(
#     MoMuConfig(
#         gin_hidden_dim=300,
#         gin_num_layers=5,
#         drop_ratio=0.0,
#         graph_pooling="sum",
#         graph_self=False,
#         bert_hidden_dim=1024,
#         bert_dropout=0.0,
#         projection_dim=256,
#     )
# )
# state_dict = torch.load("weights/graph_kvplm_pretrain.pt", map_location="cpu")
# model.graph_encoder.load_state_dict(state_dict)
# model.push_to_hub("maxerbox/momu")
