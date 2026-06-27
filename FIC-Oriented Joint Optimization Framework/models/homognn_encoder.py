from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData


class HomoGNNEncoder(nn.Module):
    """Homogeneous GraphSAGE encoder used as a representation baseline.

    The encoder deliberately discards relation types after a shallow per-feature
    projection. This keeps graph connectivity while removing the heterogeneous
    semantics used by HGT-FPGN.
    """

    def __init__(
        self,
        hidden_dim: int = 256,
        out_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.dropout = float(dropout)
        self.input_projections = nn.ModuleDict()
        self.self_layers = nn.ModuleList()
        self.neighbor_layers = nn.ModuleList()
        for _ in range(max(1, int(num_layers))):
            self.self_layers.append(nn.Linear(self.hidden_dim, self.hidden_dim))
            self.neighbor_layers.append(nn.Linear(self.hidden_dim, self.hidden_dim))
        self.out_proj = nn.Linear(self.hidden_dim, self.out_dim)
        self.pool_gate = nn.Linear(self.hidden_dim, 1)

    def _projection_for_dim(self, input_dim: int, device: torch.device) -> nn.Linear:
        key = str(int(input_dim))
        if key not in self.input_projections:
            self.input_projections[key] = nn.Linear(int(input_dim), self.hidden_dim)
        return self.input_projections[key].to(device)

    def _homogeneous_tensors(self, graph: HeteroData) -> Tuple[torch.Tensor, torch.Tensor]:
        node_chunks: List[torch.Tensor] = []
        offsets: Dict[str, int] = {}
        cursor = 0
        device = None

        for node_type in graph.node_types:
            x = graph[node_type].x
            if x.numel() == 0:
                continue
            device = x.device
            projection = self._projection_for_dim(x.size(-1), x.device)
            node_chunks.append(projection(x.float()))
            offsets[node_type] = cursor
            cursor += x.size(0)

        if not node_chunks:
            fallback_device = next(self.parameters()).device
            return (
                torch.zeros((1, self.hidden_dim), dtype=torch.float, device=fallback_device),
                torch.zeros((2, 0), dtype=torch.long, device=fallback_device),
            )

        x_all = torch.cat(node_chunks, dim=0)
        edge_chunks: List[torch.Tensor] = []
        for edge_type in graph.edge_types:
            src_type, _, dst_type = edge_type
            if src_type not in offsets or dst_type not in offsets:
                continue
            edge_index = graph[edge_type].edge_index
            if edge_index.numel() == 0:
                continue
            shifted = edge_index.clone()
            shifted[0] += offsets[src_type]
            shifted[1] += offsets[dst_type]
            edge_chunks.append(shifted)
            edge_chunks.append(torch.stack([shifted[1], shifted[0]], dim=0))

        if edge_chunks:
            edge_all = torch.cat(edge_chunks, dim=1)
        else:
            edge_all = torch.zeros((2, 0), dtype=torch.long, device=device or x_all.device)
        return x_all, edge_all

    def forward(self, graph: HeteroData) -> torch.Tensor:
        x, edge_index = self._homogeneous_tensors(graph)
        for self_layer, neighbor_layer in zip(self.self_layers, self.neighbor_layers):
            if edge_index.numel() > 0:
                src, dst = edge_index
                agg = torch.zeros_like(x)
                agg.index_add_(0, dst, x[src])
                degree = torch.zeros((x.size(0), 1), dtype=x.dtype, device=x.device)
                degree.index_add_(0, dst, torch.ones((dst.numel(), 1), dtype=x.dtype, device=x.device))
                agg = agg / degree.clamp_min(1.0)
            else:
                agg = torch.zeros_like(x)
            x = self_layer(x) + neighbor_layer(agg)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        weights = torch.softmax(self.pool_gate(x).squeeze(-1), dim=0).unsqueeze(-1)
        pooled = (weights * x).sum(dim=0)
        return self.out_proj(pooled)
