from typing import Dict, Tuple

import torch
import torch.nn as nn


class HGTConv(nn.Module):
    """
    Lightweight fallback for relation-aware heterogeneous aggregation.
    It is not a full HGT implementation, but preserves the expected API.
    """

    def __init__(self, in_channels: int, out_channels: int, metadata, heads: int = 1):
        super().__init__()
        node_types, edge_types = metadata
        self.out_channels = out_channels
        self.self_linears = nn.ModuleDict(
            {node_type: nn.Linear(in_channels, out_channels) for node_type in node_types}
        )
        self.rel_linears = nn.ModuleDict(
            {
                self._edge_key(edge_type): nn.Linear(in_channels, out_channels)
                for edge_type in edge_types
            }
        )
        self.norms = nn.ModuleDict(
            {node_type: nn.LayerNorm(out_channels) for node_type in node_types}
        )

    @staticmethod
    def _edge_key(edge_type: Tuple[str, str, str]) -> str:
        return "__".join(edge_type)

    def forward(self, x_dict: Dict[str, torch.Tensor], edge_index_dict: Dict[Tuple[str, str, str], torch.Tensor]):
        out = {
            node_type: self.self_linears[node_type](x)
            for node_type, x in x_dict.items()
        }

        for edge_type, edge_index in edge_index_dict.items():
            src_type, _, dst_type = edge_type
            if edge_index.numel() == 0:
                continue
            src_x = x_dict.get(src_type)
            dst_x = x_dict.get(dst_type)
            if src_x is None or dst_x is None or dst_x.size(0) == 0:
                continue

            src_index = edge_index[0].long()
            dst_index = edge_index[1].long()
            if src_index.numel() == 0 or dst_index.numel() == 0:
                continue

            messages = self.rel_linears[self._edge_key(edge_type)](src_x[src_index])
            aggregated = torch.zeros(
                dst_x.size(0),
                self.out_channels,
                device=dst_x.device,
                dtype=messages.dtype,
            )
            aggregated.index_add_(0, dst_index, messages)

            counts = torch.zeros(dst_x.size(0), device=dst_x.device, dtype=messages.dtype)
            counts.index_add_(0, dst_index, torch.ones_like(dst_index, dtype=messages.dtype))
            counts = counts.clamp_min(1.0).unsqueeze(-1)
            out[dst_type] = out[dst_type] + aggregated / counts

        return {
            node_type: torch.relu(self.norms[node_type](node_x))
            for node_type, node_x in out.items()
        }
