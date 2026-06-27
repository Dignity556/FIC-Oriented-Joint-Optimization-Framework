from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.data import HeteroData
from torch_geometric.nn import HGTConv, Linear


class HGTEncoder(nn.Module):
    def __init__(
        self,
        hidden_channels: int = 256,
        out_channels: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.dropout = dropout
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.node_linear = nn.ModuleDict()
        self.lin_out = Linear(hidden_channels, out_channels)
        self.attn_pool = nn.Parameter(torch.randn(1, out_channels))
        self.hgt_layers: Optional[nn.ModuleList] = None
        self._initialized = False

    def _init_metadata(self, graph: HeteroData):
        metadata = (list(graph.node_types), list(graph.edge_types))
        device = next(iter(graph.x_dict.values())).device

        self.hgt_layers = nn.ModuleList(
            [
                HGTConv(
                    in_channels=self.hidden_channels,
                    out_channels=self.hidden_channels,
                    metadata=metadata,
                    heads=self.num_heads,
                ).to(device)
                for _ in range(self.num_layers)
            ]
        )

        for node_type in graph.node_types:
            if node_type not in self.node_linear:
                in_dim = graph[node_type].x.size(1)
                self.node_linear[node_type] = Linear(in_dim, self.hidden_channels).to(device)

        self.lin_out = self.lin_out.to(device)
        self.attn_pool = nn.Parameter(self.attn_pool.to(device))
        self._initialized = True

    def forward(
        self,
        graph: HeteroData,
        return_uncertainty: bool = False,
        num_samples: int = 10,
        return_node_embeddings: bool = False,
    ):
        if not self._initialized:
            self._init_metadata(graph)

        if return_node_embeddings:
            return self._forward_once(graph, return_node_embeddings=True)

        if return_uncertainty:
            embeddings = torch.stack([self._forward_once(graph) for _ in range(num_samples)], dim=0)
            return embeddings.mean(dim=0), embeddings.var(dim=0, unbiased=False)
        return self._forward_once(graph)

    def _forward_once(self, graph: HeteroData, return_node_embeddings: bool = False):
        x_dict = {
            node_type: self.node_linear[node_type](x)
            for node_type, x in graph.x_dict.items()
        }

        for layer in self.hgt_layers:
            x_dict = layer(x_dict, graph.edge_index_dict)
            x_dict = {
                key: F.dropout(value, p=self.dropout, training=self.training)
                for key, value in x_dict.items()
            }

        out_dict = {node_type: self.lin_out(x) for node_type, x in x_dict.items()}
        node_embeds = [x for x in out_dict.values() if x.size(0) > 0]
        if not node_embeds:
            graph_embed = torch.zeros(self.out_channels, device=self.attn_pool.device)
            if return_node_embeddings:
                return graph_embed, out_dict
            return graph_embed

        all_nodes = torch.cat(node_embeds, dim=0)
        attn_weights = F.softmax(torch.matmul(all_nodes, self.attn_pool.t()), dim=0)
        graph_embed = (attn_weights * all_nodes).sum(dim=0)
        if return_node_embeddings:
            return graph_embed, out_dict
        return graph_embed
