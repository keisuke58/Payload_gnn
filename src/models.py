# -*- coding: utf-8 -*-
"""
GNN Model Architectures for Fairing Defect Localization

Implements node-level binary classification (defect / healthy) using:
- GCN  (Graph Convolutional Network)
- GAT  (Graph Attention Network)
- GIN  (Graph Isomorphism Network)
- SAGE (GraphSAGE)

All models share the same interface:
    model = build_model(arch, in_channels, edge_attr_dim, **kwargs)
    out = model(x, edge_index, edge_attr)  # (N, 2) logits
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (
    GCNConv, GATConv, GATv2Conv, GINConv, SAGEConv,
    BatchNorm, global_mean_pool,
)


# =========================================================================
# Base class
# =========================================================================
class BaseGNN(nn.Module):
    """Shared skeleton for all GNN variants."""

    def __init__(self, in_channels, hidden_channels, num_classes,
                 num_layers, dropout, use_residual=False):
        super().__init__()
        self.num_layers = num_layers
        self.dropout = dropout
        self.use_residual = use_residual

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.skip_projs = nn.ModuleList()  # residual projections

        # Head (node classifier)
        self.head = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels // 2, num_classes),
        )

    def encode(self, x, edge_index, edge_attr=None, batch=None):
        for i, conv in enumerate(self.convs):
            residual = x
            x = self._conv_forward(conv, x, edge_index, edge_attr)
            x = self.norms[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
            if self.use_residual:
                x = x + self.skip_projs[i](residual)
        return x

    def _conv_forward(self, conv, x, edge_index, edge_attr):
        """Override in subclass if conv signature differs."""
        return conv(x, edge_index)

    def forward(self, x, edge_index, edge_attr=None, batch=None):
        h = self.encode(x, edge_index, edge_attr)
        return self.head(h)  # (N, num_classes)


# =========================================================================
# GCN
# =========================================================================
class GCNModel(BaseGNN):
    def __init__(self, in_channels, hidden_channels=128, num_classes=2,
                 num_layers=4, dropout=0.1, use_residual=False):
        super().__init__(in_channels, hidden_channels, num_classes,
                         num_layers, dropout, use_residual)
        for i in range(num_layers):
            inc = in_channels if i == 0 else hidden_channels
            self.convs.append(GCNConv(inc, hidden_channels))
            self.norms.append(BatchNorm(hidden_channels))
            if use_residual:
                if inc != hidden_channels:
                    self.skip_projs.append(nn.Linear(inc, hidden_channels))
                else:
                    self.skip_projs.append(nn.Identity())


# =========================================================================
# GAT
# =========================================================================
class GATModel(BaseGNN):
    def __init__(self, in_channels, hidden_channels=128, num_classes=2,
                 num_layers=4, dropout=0.1, heads=4, edge_attr_dim=0,
                 use_residual=False):
        super().__init__(in_channels, hidden_channels, num_classes,
                         num_layers, dropout, use_residual)
        self.edge_attr_dim = edge_attr_dim

        for i in range(num_layers):
            if i == 0:
                inc = in_channels
            else:
                inc = hidden_channels * heads  # concat heads

            is_last = (i == num_layers - 1)
            out_c = hidden_channels
            h = 1 if is_last else heads
            concat = not is_last

            self.convs.append(GATConv(
                inc, out_c, heads=h, concat=concat, dropout=dropout,
                edge_dim=edge_attr_dim if edge_attr_dim > 0 else None,
            ))
            out_dim = out_c * h if concat else out_c
            self.norms.append(BatchNorm(out_dim))
            if use_residual:
                if inc != out_dim:
                    self.skip_projs.append(nn.Linear(inc, out_dim))
                else:
                    self.skip_projs.append(nn.Identity())

    def _conv_forward(self, conv, x, edge_index, edge_attr):
        if self.edge_attr_dim > 0 and edge_attr is not None:
            return conv(x, edge_index, edge_attr=edge_attr)
        return conv(x, edge_index)


# =========================================================================
# GIN
# =========================================================================
class GINModel(BaseGNN):
    def __init__(self, in_channels, hidden_channels=128, num_classes=2,
                 num_layers=4, dropout=0.1, use_residual=False):
        super().__init__(in_channels, hidden_channels, num_classes,
                         num_layers, dropout, use_residual)
        for i in range(num_layers):
            inc = in_channels if i == 0 else hidden_channels
            mlp = nn.Sequential(
                nn.Linear(inc, hidden_channels),
                nn.ReLU(),
                nn.Linear(hidden_channels, hidden_channels),
            )
            self.convs.append(GINConv(mlp))
            self.norms.append(BatchNorm(hidden_channels))
            if use_residual:
                if inc != hidden_channels:
                    self.skip_projs.append(nn.Linear(inc, hidden_channels))
                else:
                    self.skip_projs.append(nn.Identity())


# =========================================================================
# GraphSAGE
# =========================================================================
class SAGEModel(BaseGNN):
    def __init__(self, in_channels, hidden_channels=128, num_classes=2,
                 num_layers=4, dropout=0.1, use_residual=False):
        super().__init__(in_channels, hidden_channels, num_classes,
                         num_layers, dropout, use_residual)
        for i in range(num_layers):
            inc = in_channels if i == 0 else hidden_channels
            self.convs.append(SAGEConv(inc, hidden_channels))
            self.norms.append(BatchNorm(hidden_channels))
            if use_residual:
                if inc != hidden_channels:
                    self.skip_projs.append(nn.Linear(inc, hidden_channels))
                else:
                    self.skip_projs.append(nn.Identity())


# =========================================================================
# GATv2 — Graph Attention Network v2 (Brody et al., 2022)
# Inspired by asano/GNN_onepoint-3-4.ipynb: deeper layers + residual
# =========================================================================
class GATv2Model(nn.Module):
    """GATv2Conv-based model with residual connections and BatchNorm.

    Key differences from GATModel:
    - Uses GATv2Conv (dynamic attention, more expressive than GATConv)
    - All layers use concat=True heads; final classifier on head output
    - Supports rel_pos mode: masks absolute xyz (dims 0-2) from node features,
      relying instead on edge_attr for geometric info (like asano's relative
      coordinate idea adapted for full-graph training)
    """

    def __init__(self, in_channels, hidden_channels=64, num_classes=2,
                 num_layers=5, dropout=0.05, heads=4, edge_attr_dim=0,
                 use_residual=True, rel_pos=False):
        super().__init__()
        self.dropout = dropout
        self.use_residual = use_residual
        self.rel_pos = rel_pos

        # When rel_pos=True, strip dims 0-2 (absolute xyz) from input
        feat_in = (in_channels - 3) if rel_pos else in_channels
        out_dim = hidden_channels * heads  # concat heads

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.skip_projs = nn.ModuleList()

        for i in range(num_layers):
            inc = feat_in if i == 0 else out_dim
            edge_dim = edge_attr_dim if edge_attr_dim > 0 else None
            self.convs.append(GATv2Conv(inc, hidden_channels, heads=heads,
                                        concat=True, dropout=dropout,
                                        edge_dim=edge_dim))
            self.norms.append(nn.BatchNorm1d(out_dim))
            if use_residual:
                self.skip_projs.append(
                    nn.Linear(inc, out_dim) if inc != out_dim else nn.Identity()
                )

        self.head = nn.Linear(out_dim, num_classes)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def encode(self, x, edge_index, edge_attr=None, batch=None):
        if self.rel_pos:
            x = x[:, 3:]
        for i, conv in enumerate(self.convs):
            residual = x
            if edge_attr is not None and conv.edge_dim is not None:
                x = conv(x, edge_index, edge_attr=edge_attr)
            else:
                x = conv(x, edge_index)
            x = self.norms[i](x)
            x = F.elu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
            if self.use_residual:
                x = x + self.skip_projs[i](residual)
        return x

    def forward(self, x, edge_index, edge_attr=None, batch=None):
        return self.head(self.encode(x, edge_index, edge_attr, batch))


# =========================================================================
# LGSTA — Local-Global Spatiotemporal Attention (LGSTA-GNN inspired)
# =========================================================================
class LocalGlobalAttentionGNN(nn.Module):
    """Local-Global Dual Attention GNN for node-level classification.

    Inspired by LGSTA-GNN (Buildings, 2025):
    - Local branch: GAT layers capture neighborhood structure
    - Global branch: Multi-head self-attention over all nodes for long-range dependencies
    - Fusion: Gated combination of local and global representations

    Designed for fairing defect detection where both local anomalies
    (debonding region) and global mode shapes matter.
    """

    def __init__(self, in_channels, hidden_channels=128, num_classes=2,
                 num_layers=4, dropout=0.1, heads=4, edge_attr_dim=0,
                 global_heads=4, use_residual=True):
        super().__init__()
        self.dropout = dropout

        # Input projection
        self.input_proj = nn.Linear(in_channels, hidden_channels)

        # Local branch: GAT layers
        self.local_convs = nn.ModuleList()
        self.local_norms = nn.ModuleList()
        self.local_skip_projs = nn.ModuleList()
        self.edge_attr_dim = edge_attr_dim

        in_dim = hidden_channels
        for i in range(num_layers):
            is_last = (i == num_layers - 1)
            h = 1 if is_last else heads
            concat = not is_last
            out_c = hidden_channels
            self.local_convs.append(GATConv(
                in_dim, out_c, heads=h, concat=concat, dropout=dropout,
                edge_dim=edge_attr_dim if edge_attr_dim > 0 else None,
            ))
            out_dim = out_c * h if concat else out_c
            self.local_norms.append(BatchNorm(out_dim))
            if in_dim != out_dim:
                self.local_skip_projs.append(nn.Linear(in_dim, out_dim))
            else:
                self.local_skip_projs.append(nn.Identity())
            in_dim = out_dim
        self._local_final_dim = in_dim

        # Global branch: Transformer-style self-attention (lightweight)
        self.global_attn = nn.MultiheadAttention(
            hidden_channels, global_heads, dropout=dropout, batch_first=True)
        self.global_norm = nn.LayerNorm(hidden_channels)
        self.global_ffn = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels * 2, hidden_channels),
        )
        self.global_ffn_norm = nn.LayerNorm(hidden_channels)

        # Fusion gate: learnable combination of local + global
        self.gate = nn.Sequential(
            nn.Linear(hidden_channels * 2, hidden_channels),
            nn.Sigmoid(),
        )

        # Head
        self.head = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels // 2, num_classes),
        )

    def encode(self, x, edge_index, edge_attr=None, batch=None):
        h = self.input_proj(x)  # (N, hidden)

        # === Local branch (GAT) ===
        h_local = h
        for conv, norm, skip in zip(self.local_convs, self.local_norms, self.local_skip_projs):
            residual = h_local
            if self.edge_attr_dim > 0 and edge_attr is not None:
                h_local = conv(h_local, edge_index, edge_attr=edge_attr)
            else:
                h_local = conv(h_local, edge_index)
            h_local = norm(h_local)
            h_local = F.relu(h_local)
            h_local = F.dropout(h_local, p=self.dropout, training=self.training)
            h_local = h_local + skip(residual)
        # Project back to hidden_channels for fusion
        if self._local_final_dim != h.shape[-1]:
            if not hasattr(self, '_local_out_proj'):
                self._local_out_proj = nn.Linear(
                    self._local_final_dim, h.shape[-1])
            h_local = self._local_out_proj(h_local)

        # === Global branch (Self-Attention) ===
        # Process per-graph for batched data
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        # Attention over all nodes (per graph in batch)
        unique_graphs = batch.unique()
        h_global = torch.zeros_like(h)
        for g_id in unique_graphs:
            mask = (batch == g_id)
            h_g = h[mask].unsqueeze(0)  # (1, N_g, hidden)
            attn_out, _ = self.global_attn(h_g, h_g, h_g)
            h_g = self.global_norm(h_g + attn_out)
            ffn_out = self.global_ffn(h_g)
            h_g = self.global_ffn_norm(h_g + ffn_out)
            h_global[mask] = h_g.squeeze(0)

        # === Gated Fusion ===
        gate = self.gate(torch.cat([h_local, h_global], dim=-1))
        h_fused = gate * h_local + (1.0 - gate) * h_global

        return h_fused

    def forward(self, x, edge_index, edge_attr=None, batch=None):
        return self.head(self.encode(x, edge_index, edge_attr, batch))


# =========================================================================
# MeshGNN — Encode-Process-Decode (MeshGraphNets-inspired, PyG)
# =========================================================================
class _EdgeUpdateMLP(nn.Module):
    """Edge update: concat(sender, receiver, edge_feat) -> MLP -> new edge_feat."""

    def __init__(self, node_dim, edge_dim, out_dim, num_layers=2):
        super().__init__()
        layers = []
        in_dim = node_dim * 2 + edge_dim
        for i in range(num_layers):
            layers.append(nn.Linear(in_dim if i == 0 else out_dim, out_dim))
            if i < num_layers - 1:
                layers.append(nn.ReLU())
        layers.append(nn.LayerNorm(out_dim))
        self.mlp = nn.Sequential(*layers)

    def forward(self, node_features, edge_index, edge_features):
        src, dst = edge_index
        x_src = node_features[src]
        x_dst = node_features[dst]
        inp = torch.cat([x_src, x_dst, edge_features], dim=-1)
        return self.mlp(inp)


class _NodeUpdateMLP(nn.Module):
    """Node update: concat(node_feat, aggregated_edge_feat) -> MLP -> new node_feat."""

    def __init__(self, node_dim, edge_dim, out_dim, num_layers=2):
        super().__init__()
        layers = []
        in_dim = node_dim + edge_dim
        for i in range(num_layers):
            layers.append(nn.Linear(in_dim if i == 0 else out_dim, out_dim))
            if i < num_layers - 1:
                layers.append(nn.ReLU())
        layers.append(nn.LayerNorm(out_dim))
        self.mlp = nn.Sequential(*layers)

    def forward(self, node_features, edge_features, edge_index, num_nodes):
        # Aggregate incoming edge features (sum)
        dst = edge_index[1]
        agg = torch.zeros(num_nodes, edge_features.size(-1),
                          device=edge_features.device)
        agg.scatter_add_(0, dst.unsqueeze(-1).expand_as(edge_features),
                         edge_features)
        inp = torch.cat([node_features, agg], dim=-1)
        return self.mlp(inp)


class _GraphNetBlock(nn.Module):
    """Single message-passing block with edge + node update and residual."""

    def __init__(self, latent_size, edge_latent_size, mlp_layers=2):
        super().__init__()
        self.edge_fn = _EdgeUpdateMLP(latent_size, edge_latent_size,
                                       edge_latent_size, mlp_layers)
        self.node_fn = _NodeUpdateMLP(latent_size, edge_latent_size,
                                       latent_size, mlp_layers)

    def forward(self, node_features, edge_features, edge_index):
        # Edge update
        new_edge = self.edge_fn(node_features, edge_index, edge_features)
        # Node update
        new_node = self.node_fn(node_features, new_edge, edge_index,
                                node_features.size(0))
        # Residual connections on both nodes and edges
        new_node = new_node + node_features
        new_edge = new_edge + edge_features
        return new_node, new_edge


class MeshGNNModel(nn.Module):
    """Encode-Process-Decode GNN inspired by MeshGraphNets (Pfaff et al. 2021).

    - Encoder: independent MLPs project node/edge features to latent space
    - Processor: M rounds of GraphNetBlock (edge update + node update + residual)
    - Decoder: MLP from latent node features to output

    Key differences from BaseGNN:
    - Explicit edge feature updates at every step
    - Residual connections on both nodes AND edges
    - LayerNorm instead of BatchNorm (stable for small batches)
    - Same block repeated M times (can optionally share weights)
    """

    def __init__(self, in_channels, hidden_channels=128, num_classes=2,
                 num_layers=6, dropout=0.1, edge_attr_dim=0,
                 mlp_layers=2, share_weights=False, use_residual=False):
        super().__init__()
        self.dropout = dropout
        self._latent_size = hidden_channels
        self._edge_latent_size = hidden_channels
        self._num_steps = num_layers
        self._edge_attr_dim = edge_attr_dim

        # Encoder: node features -> latent
        self.node_encoder = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, hidden_channels),
            nn.LayerNorm(hidden_channels),
        )

        # Encoder: edge features -> latent (or create from scratch if no edge_attr)
        edge_in = edge_attr_dim if edge_attr_dim > 0 else 1
        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_in, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, hidden_channels),
            nn.LayerNorm(hidden_channels),
        )

        # Processor: M GraphNetBlocks
        if share_weights:
            block = _GraphNetBlock(hidden_channels, hidden_channels, mlp_layers)
            self.processors = nn.ModuleList([block] * num_layers)
        else:
            self.processors = nn.ModuleList([
                _GraphNetBlock(hidden_channels, hidden_channels, mlp_layers)
                for _ in range(num_layers)
            ])

        # Decoder: latent node features -> output
        self.head = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels // 2, num_classes),
        )

    def _encode_edges(self, edge_index, edge_attr):
        """Encode edge features; create dummy if none provided."""
        if edge_attr is not None and self._edge_attr_dim > 0:
            return self.edge_encoder(edge_attr)
        # Default: constant 1.0 per edge
        num_edges = edge_index.size(1)
        dummy = torch.ones(num_edges, 1, device=edge_index.device)
        return self.edge_encoder(dummy)

    def encode(self, x, edge_index, edge_attr=None, batch=None):
        """Encode + Process, return node embeddings."""
        node_latent = self.node_encoder(x)
        edge_latent = self._encode_edges(edge_index, edge_attr)

        for block in self.processors:
            node_latent, edge_latent = block(node_latent, edge_latent, edge_index)
            node_latent = F.dropout(node_latent, p=self.dropout,
                                    training=self.training)

        return node_latent

    def forward(self, x, edge_index, edge_attr=None, batch=None):
        h = self.encode(x, edge_index, edge_attr)
        return self.head(h)


# =========================================================================
# Factory
# =========================================================================
# =========================================================================
# GPS Graph Transformer
# =========================================================================
try:
    from torch_geometric.nn import GPSConv

    class GPSTransformerModel(nn.Module):
        """GPS (General Powerful Scalable) Graph Transformer.

        Each layer combines:
        - Local MPNN (GINConv) for structural message passing
        - Global Multi-Head Self-Attention for long-range dependencies
        - Feed-Forward Network (inside GPSConv)

        Compatible with BaseGNN interface (encode/forward).
        """

        def __init__(self, in_channels, hidden_channels=128, num_classes=2,
                     num_layers=4, dropout=0.1, heads=4,
                     attn_type='multihead', use_residual=False):
            super().__init__()
            self.dropout = dropout

            # Project input features to hidden dimension
            self.input_proj = nn.Sequential(
                nn.Linear(in_channels, hidden_channels),
                nn.ReLU(),
                nn.Linear(hidden_channels, hidden_channels),
            )

            # GPS layers: local GIN + global attention
            self.convs = nn.ModuleList()
            for _ in range(num_layers):
                local_nn = nn.Sequential(
                    nn.Linear(hidden_channels, hidden_channels),
                    nn.ReLU(),
                    nn.Linear(hidden_channels, hidden_channels),
                )
                gps_layer = GPSConv(
                    hidden_channels,
                    GINConv(local_nn),
                    heads=heads,
                    dropout=dropout,
                    attn_type=attn_type,
                )
                self.convs.append(gps_layer)

            # Classification head
            self.head = nn.Sequential(
                nn.Linear(hidden_channels, hidden_channels // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_channels // 2, num_classes),
            )

        def encode(self, x, edge_index, edge_attr=None, batch=None):
            """Encode graph to node embeddings.

            If batch is None, assumes single graph (all nodes batch=0).
            """
            if batch is None:
                batch = torch.zeros(x.size(0), dtype=torch.long,
                                    device=x.device)
            x = self.input_proj(x)
            for conv in self.convs:
                x = conv(x, edge_index, batch)
            return x

        def forward(self, x, edge_index, edge_attr=None, batch=None):
            h = self.encode(x, edge_index, edge_attr, batch)
            return self.head(h)

    _GPS_AVAILABLE = True
except ImportError:
    _GPS_AVAILABLE = False


# =========================================================================
# MultiScale GNN — Hierarchical graph pooling + unpooling
# =========================================================================
try:
    from torch_geometric.nn import TopKPooling
    from torch_geometric.utils import to_dense_adj, to_dense_batch

    class MultiScaleGNN(nn.Module):
        """Multi-scale GNN with hierarchical pooling and unpooling.

        Architecture:
          Level 0 (full resolution): GATConv layers → node embeddings
          Level 1 (coarsened 50%):   TopKPooling → GATConv → coarse embeddings
          Level 2 (coarsened 25%):   TopKPooling → GATConv → global context
          Unpool: interpolate coarse embeddings back to full resolution
          Fuse: concatenate local (L0) + upsampled (L1, L2) → classifier

        This captures both local defect patterns and global structural modes,
        which is critical for detecting debonding that affects mode shapes.
        """

        def __init__(self, in_channels, hidden_channels=128, num_classes=2,
                     num_layers=3, dropout=0.1, edge_attr_dim=0,
                     pool_ratio=0.5, use_residual=False):
            super().__init__()
            self.dropout = dropout
            self.pool_ratio = pool_ratio

            # Level 0: Full resolution encoder
            self.encoder0 = nn.Sequential(
                nn.Linear(in_channels, hidden_channels),
                nn.ReLU(),
                nn.Linear(hidden_channels, hidden_channels),
            )
            self.convs0 = nn.ModuleList()
            self.norms0 = nn.ModuleList()
            for _ in range(num_layers):
                self.convs0.append(GATConv(hidden_channels, hidden_channels // 4,
                                           heads=4, concat=True, dropout=dropout))
                self.norms0.append(nn.LayerNorm(hidden_channels))

            # Level 1: Coarsened graph
            self.pool1 = TopKPooling(hidden_channels, ratio=pool_ratio)
            self.convs1 = nn.ModuleList()
            self.norms1 = nn.ModuleList()
            for _ in range(num_layers):
                self.convs1.append(GATConv(hidden_channels, hidden_channels // 4,
                                           heads=4, concat=True, dropout=dropout))
                self.norms1.append(nn.LayerNorm(hidden_channels))

            # Level 2: Further coarsened
            self.pool2 = TopKPooling(hidden_channels, ratio=pool_ratio)
            self.convs2 = nn.ModuleList()
            self.norms2 = nn.ModuleList()
            for _ in range(max(1, num_layers - 1)):
                self.convs2.append(GATConv(hidden_channels, hidden_channels // 4,
                                           heads=4, concat=True, dropout=dropout))
                self.norms2.append(nn.LayerNorm(hidden_channels))

            # Fusion: local + coarse1 + coarse2 → classifier
            self.fusion = nn.Sequential(
                nn.Linear(hidden_channels * 3, hidden_channels),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            self.head = nn.Sequential(
                nn.Linear(hidden_channels, hidden_channels // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_channels // 2, num_classes),
            )

        def _apply_convs(self, x, edge_index, convs, norms):
            for conv, norm in zip(convs, norms):
                x_res = x
                x = conv(x, edge_index)
                x = norm(x)
                x = F.relu(x) + x_res
                x = F.dropout(x, p=self.dropout, training=self.training)
            return x

        def forward(self, x, edge_index, edge_attr=None, batch=None):
            n_nodes = x.size(0)
            if batch is None:
                batch = torch.zeros(n_nodes, dtype=torch.long, device=x.device)

            # Level 0: full resolution
            h0 = self.encoder0(x)
            h0 = self._apply_convs(h0, edge_index, self.convs0, self.norms0)

            # Level 1: pool → process
            h1, edge1, _, batch1, perm1, score1 = self.pool1(
                h0, edge_index, batch=batch)
            h1 = self._apply_convs(h1, edge1, self.convs1, self.norms1)

            # Level 2: pool → process
            h2, edge2, _, batch2, perm2, score2 = self.pool2(
                h1, edge1, batch=batch1)
            h2 = self._apply_convs(h2, edge2, self.convs2, self.norms2)

            # Unpool level 2 → level 1 resolution
            h2_up = torch.zeros_like(h1)
            h2_up[perm2] = h2

            # Unpool level 1 → level 0 resolution
            h1_up = torch.zeros(n_nodes, h1.size(1), device=x.device)
            h1_up[perm1] = h1

            h2_full = torch.zeros(n_nodes, h2.size(1), device=x.device)
            # Map L2 back through both unpooling steps
            h2_temp = torch.zeros_like(h1)
            h2_temp[perm2] = h2
            h2_full[perm1] = h2_temp

            # Fuse: concat local + coarse1 + coarse2
            h_fused = torch.cat([h0, h1_up, h2_full], dim=1)
            h_fused = self.fusion(h_fused)
            return self.head(h_fused)

    _MULTISCALE_AVAILABLE = True
except ImportError:
    _MULTISCALE_AVAILABLE = False


# =========================================================================
# Transolver-lite: physics-aware slice attention processor
# =========================================================================

class _SliceAttention(nn.Module):
    """Physics-aware slice attention block (Transolver-inspired).

    Groups nodes into `num_slices` physics tokens via learnable soft assignment,
    runs multi-head self-attention over tokens, then scatters back to nodes.
    Complexity: O(N * num_slices) rather than O(N^2).
    """

    def __init__(self, hidden_channels, num_slices=64, num_heads=4, dropout=0.0):
        super().__init__()
        self.num_slices = num_slices
        self.hidden_channels = hidden_channels
        # Learnable slice assignment: node -> slice score
        self.slice_proj = nn.Linear(hidden_channels, num_slices)
        # Per-slice value projection
        self.value_proj = nn.Linear(hidden_channels, hidden_channels)
        # Multi-head self-attention over slice tokens
        self.attn = nn.MultiheadAttention(hidden_channels, num_heads,
                                          dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(hidden_channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, batch=None):
        """
        x: [N, C] node features
        batch: [N] graph-wise index (None -> single graph)
        Returns: [N, C] updated node features
        """
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        out = torch.zeros_like(x)
        for g in batch.unique():
            mask = (batch == g)
            xg = x[mask]                                    # [Ng, C]
            # Soft slice assignment: [Ng, S]
            w = torch.softmax(self.slice_proj(xg), dim=-1)
            # Weighted sum -> physics tokens: [S, C]
            v = self.value_proj(xg)                         # [Ng, C]
            tokens = (w.T @ v).unsqueeze(0)                 # [1, S, C]
            # Self-attention over tokens
            tokens_out, _ = self.attn(tokens, tokens, tokens)
            tokens_out = tokens_out.squeeze(0)              # [S, C]
            # Scatter back to nodes: [Ng, C]
            node_out = w @ tokens_out                       # [Ng, C]
            out[mask] = self.norm(xg + self.dropout(node_out))

        return out


class TransolverModel(nn.Module):
    """Transolver-lite for fixed-mesh node classification.

    Architecture:
      Encoder (MLP) -> num_layers x [GraphNetBlock + SliceAttention] -> Decoder (MLP)

    The GraphNetBlock handles local message passing (same as MeshGNN),
    while SliceAttention captures long-range physics correlations across slices.
    """

    def __init__(self, in_channels, hidden_channels=128, num_classes=2,
                 num_layers=4, dropout=0.1, edge_attr_dim=0,
                 num_slices=64, num_heads=4, use_residual=False):
        super().__init__()
        self.dropout = dropout

        # Encoder
        self.node_encoder = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, hidden_channels),
            nn.LayerNorm(hidden_channels),
        )
        edge_in = edge_attr_dim if edge_attr_dim > 0 else 1
        self.edge_encoder = nn.Sequential(
            nn.Linear(edge_in, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, hidden_channels),
            nn.LayerNorm(hidden_channels),
        )

        # Processor: alternating local (GraphNetBlock) + global (SliceAttention)
        self.local_blocks = nn.ModuleList([
            _GraphNetBlock(hidden_channels, hidden_channels, mlp_layers=2)
            for _ in range(num_layers)
        ])
        self.global_blocks = nn.ModuleList([
            _SliceAttention(hidden_channels, num_slices=num_slices,
                            num_heads=num_heads, dropout=dropout)
            for _ in range(num_layers)
        ])

        # Decoder
        self.head = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels // 2, num_classes),
        )

    def encode(self, x, edge_index, edge_attr=None, batch=None):
        h = self.node_encoder(x)
        if edge_attr is not None and edge_attr.size(1) > 0:
            e = self.edge_encoder(edge_attr)
        else:
            e = self.edge_encoder(torch.ones(edge_index.size(1), 1, device=x.device))
        for local_blk, global_blk in zip(self.local_blocks, self.global_blocks):
            h, e = local_blk(h, e, edge_index)
            h = F.dropout(h, p=self.dropout, training=self.training)
            h = global_blk(h, batch=batch)
        return h

    def forward(self, x, edge_index, edge_attr=None, batch=None):
        return self.head(self.encode(x, edge_index, edge_attr, batch))


# =========================================================================
# Multi-Task: Graph-level Regression Head + Wrapper
# =========================================================================
class GraphRegHead(nn.Module):
    """Graph-level regression head for defect centroid / size prediction.

    Takes node embeddings, global-mean-pools per graph, then predicts
    out_dim continuous values (e.g., normalised x/y/z centroid).
    """

    def __init__(self, hidden_channels, out_dim=3, dropout=0.0):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels // 2, out_dim),
        )

    def forward(self, h, batch=None):
        if batch is None:
            batch = torch.zeros(h.size(0), dtype=torch.long, device=h.device)
        g = global_mean_pool(h, batch)   # (B, hidden)
        return self.mlp(g)               # (B, out_dim)


class MultiTaskWrapper(nn.Module):
    """Wraps any backbone GNN to jointly produce:
      - node_logits : (N, num_classes)  — node-level classification
      - reg_out     : (B, reg_out_dim)  — graph-level defect centroid regression

    Requires backbone to implement encode(x, edge_index, edge_attr, batch)
    and expose a head attribute for node classification.
    """

    def __init__(self, backbone, hidden_channels, reg_out_dim=3, dropout=0.0):
        super().__init__()
        self.backbone = backbone
        self.reg_head = GraphRegHead(hidden_channels, reg_out_dim, dropout)

    def encode(self, x, edge_index, edge_attr=None, batch=None):
        return self.backbone.encode(x, edge_index, edge_attr, batch)

    def forward(self, x, edge_index, edge_attr=None, batch=None):
        h = self.backbone.encode(x, edge_index, edge_attr, batch)
        node_logits = self.backbone.head(h)
        reg_out = self.reg_head(h, batch)
        return node_logits, reg_out


# =========================================================================
# Graph Mamba — Selective SSM + Local GNN Hybrid
# =========================================================================
class _SelectiveSSM(nn.Module):
    """Selective State Space Model (S6) block — core Mamba mechanism.

    Input-dependent parameters B, C, dt enable content-aware selection.
    Uses sequential scan (pure PyTorch). For production, swap to
    mamba-ssm CUDA kernels.
    """

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_inner = d_model * expand

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(
            self.d_inner, self.d_inner,
            kernel_size=d_conv, padding=d_conv - 1,
            groups=self.d_inner,
        )

        A = torch.arange(1, d_state + 1, dtype=torch.float32
                         ).unsqueeze(0).expand(self.d_inner, -1)
        self.A_log = nn.Parameter(torch.log(A))

        self.x_proj = nn.Linear(self.d_inner, d_state * 2 + 1, bias=False)
        self.dt_proj = nn.Linear(1, self.d_inner, bias=True)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x):
        """x: (batch, seq_len, d_model) -> (batch, seq_len, d_model)"""
        batch, seq_len, _ = x.shape
        xz = self.in_proj(x)
        x_ssm, z = xz.chunk(2, dim=-1)

        x_ssm = x_ssm.transpose(1, 2)
        x_ssm = self.conv1d(x_ssm)[:, :, :seq_len]
        x_ssm = x_ssm.transpose(1, 2)
        x_ssm = F.silu(x_ssm)

        x_dbl = self.x_proj(x_ssm)
        B = x_dbl[:, :, :self.d_state]
        C = x_dbl[:, :, self.d_state:2 * self.d_state]
        dt = F.softplus(self.dt_proj(x_dbl[:, :, -1:]))

        A = -torch.exp(self.A_log)
        y = self._selective_scan(x_ssm, A, B, C, dt)
        y = y * F.silu(z)
        return self.out_proj(y)

    def _selective_scan(self, u, A, B, C, dt):
        batch, seq_len, d_inner = u.shape
        state = torch.zeros(batch, d_inner, self.d_state, device=u.device)
        outputs = []
        for t in range(seq_len):
            dt_t = dt[:, t, :].unsqueeze(-1)
            A_bar = torch.exp(dt_t * A.unsqueeze(0))
            B_bar = dt_t * B[:, t, :].unsqueeze(1).expand(-1, d_inner, -1)
            state = A_bar * state + B_bar * u[:, t, :].unsqueeze(-1)
            y_t = (state * C[:, t, :].unsqueeze(1)).sum(dim=-1)
            outputs.append(y_t)
        return torch.stack(outputs, dim=1)


class _GraphMambaBlock(nn.Module):
    """Single Graph Mamba block: SSM (global) + GAT (local) + gated fusion."""

    def __init__(self, d_model, d_state=16, heads=4, dropout=0.1,
                 edge_attr_dim=0):
        super().__init__()
        self.norm_ssm = nn.LayerNorm(d_model)
        self.ssm = _SelectiveSSM(d_model, d_state)

        self.norm_local = nn.LayerNorm(d_model)
        self.local_conv = GATConv(
            d_model, d_model, heads=1, concat=False, dropout=dropout,
            edge_dim=edge_attr_dim if edge_attr_dim > 0 else None,
        )
        self.edge_attr_dim = edge_attr_dim

        self.gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid(),
        )
        self.ffn = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x, edge_index, edge_attr, batch, seq_order, inv_order):
        """
        Args:
            x: (N_total, d_model) flat node features
            edge_index: (2, E) PyG edge index
            edge_attr: (E, edge_dim) or None
            batch: (N_total,) graph membership
            seq_order: list of (N_i,) tensors — BFS order per graph
            inv_order: list of (N_i,) tensors — inverse BFS order
        """
        # --- Local branch (GAT) ---
        h_local = self.norm_local(x)
        if self.edge_attr_dim > 0 and edge_attr is not None:
            h_local = self.local_conv(h_local, edge_index, edge_attr=edge_attr)
        else:
            h_local = self.local_conv(h_local, edge_index)

        # --- Global branch (SSM on BFS-ordered sequences) ---
        h_normed = self.norm_ssm(x)
        unique_graphs = batch.unique()
        h_ssm = torch.zeros_like(x)
        for g_id in unique_graphs:
            mask = (batch == g_id)
            idx = int(g_id.item())
            h_g = h_normed[mask]
            # Reorder to BFS sequence
            h_g_seq = h_g[seq_order[idx]].unsqueeze(0)  # (1, N_g, d)
            out_seq = self.ssm(h_g_seq).squeeze(0)       # (N_g, d)
            # Restore original order
            h_ssm[mask] = out_seq[inv_order[idx]]

        # --- Gated fusion ---
        gate = self.gate(torch.cat([h_local, h_ssm], dim=-1))
        h_fused = gate * h_local + (1.0 - gate) * h_ssm

        # Residual + FFN
        x = x + h_fused
        x = x + self.ffn(x)
        return x


def _bfs_order(edge_index, num_nodes, start=0):
    """Compute BFS traversal order from a given start node.

    Returns:
        order: (num_nodes,) tensor — BFS visit order
        inv_order: (num_nodes,) tensor — inverse mapping
    """
    adj = [[] for _ in range(num_nodes)]
    src, dst = edge_index[0].tolist(), edge_index[1].tolist()
    for s, d in zip(src, dst):
        adj[s].append(d)

    visited = torch.zeros(num_nodes, dtype=torch.bool)
    order = []
    queue = [start]
    visited[start] = True

    while queue:
        node = queue.pop(0)
        order.append(node)
        for nb in adj[node]:
            if not visited[nb]:
                visited[nb] = True
                queue.append(nb)

    # Handle disconnected components
    if len(order) < num_nodes:
        for i in range(num_nodes):
            if not visited[i]:
                order.append(i)

    order = torch.tensor(order, dtype=torch.long)
    inv_order = torch.empty_like(order)
    inv_order[order] = torch.arange(num_nodes)
    return order, inv_order


class GraphMambaModel(nn.Module):
    """Graph Mamba: Selective SSM + Local GAT hybrid for node classification.

    Architecture:
    - Input projection: linear -> d_model
    - Stacked GraphMambaBlocks:
        - Local: single-head GAT for neighborhood structure
        - Global: Selective SSM (Mamba) on BFS-ordered node sequence
        - Gated fusion + FFN with residual
    - Classification head

    Advantages over Graph Transformer:
    - O(N) complexity vs O(N^2) for attention
    - Long-range dependency via state-space propagation
    - Efficient for large FEM meshes (>50K nodes)
    """

    def __init__(self, in_channels, hidden_channels=128, num_classes=2,
                 num_layers=4, dropout=0.1, edge_attr_dim=0,
                 d_state=16, use_residual=False):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, hidden_channels),
        )

        self.blocks = nn.ModuleList([
            _GraphMambaBlock(
                hidden_channels, d_state=d_state, heads=4,
                dropout=dropout, edge_attr_dim=edge_attr_dim,
            )
            for _ in range(num_layers)
        ])

        self.head = nn.Sequential(
            nn.LayerNorm(hidden_channels),
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels // 2, num_classes),
        )

        # Cache BFS orders to avoid recomputation
        self._bfs_cache = {}

    def _get_bfs_orders(self, edge_index, batch, num_nodes):
        """Get BFS orders for each graph in the batch."""
        unique_graphs = batch.unique()
        seq_orders = {}
        inv_orders = {}

        for g_id in unique_graphs:
            idx = int(g_id.item())
            mask = (batch == g_id)
            node_indices = mask.nonzero(as_tuple=True)[0]
            n_nodes = node_indices.size(0)
            offset = node_indices[0].item()

            # Extract subgraph edge_index (local indices)
            edge_mask = mask[edge_index[0]] & mask[edge_index[1]]
            local_ei = edge_index[:, edge_mask] - offset

            order, inv_order = _bfs_order(local_ei, n_nodes, start=0)
            seq_orders[idx] = order.to(edge_index.device)
            inv_orders[idx] = inv_order.to(edge_index.device)

        return seq_orders, inv_orders

    def forward(self, x, edge_index, edge_attr=None, batch=None):
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        h = self.input_proj(x)

        seq_orders, inv_orders = self._get_bfs_orders(
            edge_index, batch, x.size(0))

        for block in self.blocks:
            h = block(h, edge_index, edge_attr, batch,
                      seq_orders, inv_orders)

        return self.head(h)


MODEL_REGISTRY = {
    'gcn': GCNModel,
    'gat': GATModel,
    'gatv2': GATv2Model,
    'gin': GINModel,
    'sage': SAGEModel,
    'lgsta': LocalGlobalAttentionGNN,
    'meshgnn': MeshGNNModel,
    'transolver': TransolverModel,
    'mamba': GraphMambaModel,
}

if _MULTISCALE_AVAILABLE:
    MODEL_REGISTRY['multiscale'] = MultiScaleGNN

if _GPS_AVAILABLE:
    MODEL_REGISTRY['gps'] = GPSTransformerModel


def build_model(arch, in_channels, edge_attr_dim=0, task='node_cls',
                reg_out_dim=3, **kwargs):
    """Build a GNN model by name.

    Args:
        arch        : model name (gcn/gat/gin/sage/transolver/...)
        in_channels : node feature dimension
        edge_attr_dim: edge feature dimension
        task        : 'node_cls' (default) | 'multitask'
                      'multitask' wraps the backbone with MultiTaskWrapper to
                      additionally regress graph-level defect centroid coordinates.
        reg_out_dim : regression output dimension (default 3 for xyz centroid)
        **kwargs    : forwarded to backbone constructor
    """
    if arch in ('quantum', 'classical_graph'):
        from models_quantum import build_quantum_model
        return build_quantum_model(arch, in_channels, edge_attr_dim, **kwargs)
    if arch == 'gps' and not _GPS_AVAILABLE:
        raise ImportError("GPSConv not available. Requires PyG >= 2.3.0")
    if arch not in MODEL_REGISTRY:
        raise ValueError("Unknown architecture '%s'. Choose from: %s" %
                         (arch, list(MODEL_REGISTRY.keys())))

    cls = MODEL_REGISTRY[arch]
    if arch in ('gat', 'gatv2', 'lgsta', 'meshgnn', 'multiscale', 'transolver', 'mamba'):
        backbone = cls(in_channels, edge_attr_dim=edge_attr_dim, **kwargs)
    elif arch == 'gps':
        kwargs.pop('use_residual', None)
        backbone = cls(in_channels, **kwargs)
    else:
        backbone = cls(in_channels, **kwargs)

    if task == 'multitask':
        head = backbone.head
        if isinstance(head, nn.Linear):
            embed_dim = head.in_features
        elif isinstance(head, nn.Sequential):
            embed_dim = head[0].in_features
        else:
            embed_dim = kwargs.get('hidden_channels', 128)
        return MultiTaskWrapper(backbone, embed_dim,
                                reg_out_dim=reg_out_dim,
                                dropout=kwargs.get('dropout', 0.0))
    return backbone
