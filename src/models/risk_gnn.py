"""
SupplyGraph — Risk Propagation Graph Neural Network
-----------------------------------------------------
A GraphSAGE-based GNN that learns to propagate disruption risk
through supply chain knowledge graphs. Predicts 14-day disruption
probability for each node (supplier, port, trade route).

Key design choices:
  - GraphSAGE: inductive, handles new nodes without retraining
  - Temporal encoding: captures day-of-week, seasonal, and lag features
  - Multi-task: predicts both binary disruption AND severity score
  - Calibrated probabilities via temperature scaling

Author: Rachan Reddy
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, GATConv, global_mean_pool
from torch_geometric.data import Data, DataLoader
from torch_geometric.explain import GNNExplainer
import numpy as np
import logging
from dataclasses import dataclass
from typing import Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class NodeFeatures:
    """
    Feature vector for each supply chain node.
    Concatenated into a single float tensor per node.
    """
    # Structural features
    node_type_embedding: int        # 0=supplier, 1=port, 2=route, 3=country
    degree_centrality: float        # Normalised degree in the graph
    betweenness_centrality: float   # How critical is this node as a bridge

    # Temporal signal features
    recent_delay_score: float       # 7-day rolling average of delays
    news_sentiment_score: float     # FinBERT sentiment on recent news (-1 to 1)
    weather_risk_score: float       # Weather alert severity [0, 1]
    geopolitical_risk: float        # Country-level geopolitical risk index

    # Historical features
    historical_disruption_rate: float   # Past 12-month disruption frequency
    last_disruption_days_ago: float     # Days since last disruption (normalised)

    FEATURE_DIM: int = 9            # Total feature dimensions


class TemporalEncoder(nn.Module):
    """
    Encodes temporal context (day, week, season) into node features.
    Uses sinusoidal positional encoding adapted for calendar time.
    """

    def __init__(self, time_dim: int = 16):
        super().__init__()
        self.time_dim = time_dim
        self.mlp = nn.Sequential(
            nn.Linear(4, time_dim),
            nn.GELU(),
            nn.Linear(time_dim, time_dim),
        )

    def forward(self, day_of_year: torch.Tensor, day_of_week: torch.Tensor) -> torch.Tensor:
        """
        Args:
            day_of_year: [N] tensor, normalised to [0, 1]
            day_of_week: [N] tensor, normalised to [0, 1]
        Returns:
            [N, time_dim] temporal embeddings
        """
        # Sinusoidal encoding captures periodicity
        sin_day = torch.sin(2 * np.pi * day_of_year)
        cos_day = torch.cos(2 * np.pi * day_of_year)
        sin_week = torch.sin(2 * np.pi * day_of_week)
        cos_week = torch.cos(2 * np.pi * day_of_week)

        time_feats = torch.stack([sin_day, cos_day, sin_week, cos_week], dim=-1)
        return self.mlp(time_feats)


class RiskPropagationGNN(nn.Module):
    """
    Multi-layer Graph Neural Network for supply chain disruption risk.

    Architecture:
      1. Input projection: node features → hidden dim
      2. Temporal encoding: calendar time → temporal embeddings
      3. GraphSAGE layers: message passing for risk propagation
      4. GAT layer: attention-weighted neighbour aggregation
      5. Output heads:
         - Binary disruption (0/1) with calibrated probability
         - Severity score [0, 1]
         - Propagation depth (how many hops risk will travel)
    """

    def __init__(
        self,
        node_feature_dim: int = 9,
        hidden_dim: int = 128,
        num_sage_layers: int = 3,
        num_gat_heads: int = 4,
        dropout: float = 0.3,
        time_dim: int = 16,
    ):
        super().__init__()

        self.dropout = dropout
        input_dim = node_feature_dim + time_dim

        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        # GraphSAGE layers for risk propagation
        self.sage_layers = nn.ModuleList([
            SAGEConv(hidden_dim, hidden_dim, aggr="max")
            for _ in range(num_sage_layers)
        ])
        self.sage_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(num_sage_layers)
        ])

        # Attention layer (focuses on highest-risk neighbours)
        self.gat_layer = GATConv(
            hidden_dim, hidden_dim // num_gat_heads,
            heads=num_gat_heads, dropout=dropout, concat=True
        )
        self.gat_norm = nn.LayerNorm(hidden_dim)

        # Multi-task output heads
        self.disruption_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1)  # Binary disruption logit
        )

        self.severity_head = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
            nn.Sigmoid()  # Severity in [0, 1]
        )

        self.propagation_head = nn.Sequential(
            nn.Linear(hidden_dim, 32),
            nn.GELU(),
            nn.Linear(32, 1),
            nn.ReLU()  # Hop count ≥ 0
        )

        # Temperature scaling for calibration
        self.temperature = nn.Parameter(torch.ones(1) * 1.5)

        self.temporal_encoder = TemporalEncoder(time_dim)

    def forward(
        self,
        x: torch.Tensor,               # [N, node_feature_dim]
        edge_index: torch.Tensor,       # [2, E]
        day_of_year: torch.Tensor,      # [N]
        day_of_week: torch.Tensor,      # [N]
        edge_attr: Optional[torch.Tensor] = None,  # [E, edge_dim]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Returns:
            disruption_logits: [N, 1] raw logits for binary disruption
            severity_scores:   [N, 1] disruption severity [0, 1]
            propagation_hops:  [N, 1] predicted propagation depth
        """
        # Temporal encoding
        time_emb = self.temporal_encoder(day_of_year, day_of_week)
        h = torch.cat([x, time_emb], dim=-1)

        # Input projection
        h = self.input_proj(h)

        # GraphSAGE message passing (risk propagation through supply chain graph)
        for sage, norm in zip(self.sage_layers, self.sage_norms):
            h_new = sage(h, edge_index)
            h_new = norm(h_new)
            h_new = F.gelu(h_new)
            h_new = F.dropout(h_new, p=self.dropout, training=self.training)
            h = h + h_new  # Residual connection

        # Attention aggregation
        h_gat = self.gat_layer(h, edge_index)
        h_gat = self.gat_norm(h_gat)
        h = h + F.gelu(h_gat)  # Residual

        # Multi-task outputs
        disruption_logits = self.disruption_head(h)
        severity = self.severity_head(h)
        propagation = self.propagation_head(h)

        return disruption_logits, severity, propagation

    def predict_risk(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        day_of_year: torch.Tensor,
        day_of_week: torch.Tensor,
    ) -> dict:
        """
        Calibrated risk prediction for deployment.

        Returns a dict with disruption probabilities and severity scores.
        """
        self.eval()
        with torch.no_grad():
            logits, severity, hops = self.forward(x, edge_index, day_of_year, day_of_week)

            # Temperature-scaled calibrated probabilities
            calibrated_probs = torch.sigmoid(logits / self.temperature)

            return {
                "disruption_probability": calibrated_probs.squeeze(-1).numpy(),
                "severity_score": severity.squeeze(-1).numpy(),
                "propagation_hops": hops.squeeze(-1).numpy(),
                "risk_level": self._risk_level(calibrated_probs.squeeze(-1).numpy()),
            }

    def _risk_level(self, probs: np.ndarray) -> list:
        levels = []
        for p in probs:
            if p >= 0.75:
                levels.append("CRITICAL")
            elif p >= 0.55:
                levels.append("HIGH")
            elif p >= 0.35:
                levels.append("MEDIUM")
            else:
                levels.append("LOW")
        return levels


class SupplyGraphTrainer:
    """Training loop for RiskPropagationGNN with multi-task loss."""

    def __init__(self, model: RiskPropagationGNN, lr: float = 1e-3):
        self.model = model
        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=1e-4
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=100
        )

    def loss(
        self,
        disruption_logits: torch.Tensor,
        severity_preds: torch.Tensor,
        disruption_labels: torch.Tensor,
        severity_labels: torch.Tensor,
        disruption_weight: float = 1.0,
        severity_weight: float = 0.5,
    ) -> torch.Tensor:
        """
        Multi-task loss:
          L = w1 * BCE(disruption) + w2 * MSE(severity)
        Focal loss variant for imbalanced disruption labels.
        """
        # Focal BCE: downweights easy negatives
        pt = torch.sigmoid(disruption_logits)
        focal_weight = (1 - pt) ** 2
        bce = F.binary_cross_entropy_with_logits(
            disruption_logits, disruption_labels.float().unsqueeze(-1), reduction="none"
        )
        disruption_loss = (focal_weight * bce).mean()

        severity_loss = F.mse_loss(
            severity_preds, severity_labels.float().unsqueeze(-1)
        )

        return disruption_weight * disruption_loss + severity_weight * severity_loss

    def train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total_loss = 0.0

        for batch in loader:
            self.optimizer.zero_grad()

            logits, severity, _ = self.model(
                batch.x, batch.edge_index,
                batch.day_of_year, batch.day_of_week
            )

            loss = self.loss(
                logits, severity,
                batch.y_disruption, batch.y_severity
            )
            loss.backward()

            # Gradient clipping for stable training
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

            self.optimizer.step()
            total_loss += loss.item()

        self.scheduler.step()
        return total_loss / len(loader)


# ── Example usage ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Simulate a supply chain graph with 500 nodes and 2000 edges
    N, E = 500, 2000

    x = torch.randn(N, 9)  # Node features
    edge_index = torch.randint(0, N, (2, E))
    day_of_year = torch.rand(N)
    day_of_week = torch.rand(N)
    labels_disruption = torch.randint(0, 2, (N,))
    labels_severity = torch.rand(N)

    model = RiskPropagationGNN(
        node_feature_dim=9,
        hidden_dim=128,
        num_sage_layers=3,
        dropout=0.3
    )

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    risk = model.predict_risk(x, edge_index, day_of_year, day_of_week)

    print("\n📊 Top 5 highest risk nodes:")
    top5 = np.argsort(risk["disruption_probability"])[-5:][::-1]
    for idx in top5:
        print(
            f"  Node {idx:4d} | Risk: {risk['disruption_probability'][idx]:.3f} | "
            f"Level: {risk['risk_level'][idx]:8s} | "
            f"Severity: {risk['severity_score'][idx]:.3f} | "
            f"Propagates: {risk['propagation_hops'][idx]:.1f} hops"
        )
