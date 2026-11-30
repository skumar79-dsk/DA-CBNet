"""DA-CBNet: Dual-Stream Attention-Based CAN Bus Intrusion Detection.

Reference implementation of the architecture in Table VI / Algorithm 2 of the
paper. Reimplemented from the published specification; verify against the
original experiment code before using for strict reproduction claims.

Streams (window length W = 32 by default):
  Stream A (identifier/sequence): 29-bit identifier vector + learned 32-dim
      identifier embedding -> (W, 61)
  Stream B (payload/timing): 8 payload bytes + DLC + 5 engineered
      descriptors -> (W, 14)

Blocks (Table VI):
  1. Multi-scale Conv1D per stream: k = 3/5/7, 64 filters each (concat 192),
     batch norm, ReLU, residual addition
  2. Squeeze-and-excitation channel attention per stream:
     GAP -> Dense(12, ReLU) -> Dense(192, sigmoid) -> channel scaling
  3. Stream fusion: concat -> Conv1D(128, k=1)
  4. BiLSTM, 128 units per direction, sequences returned
     (note: Keras-style *recurrent* dropout 0.2 has no native PyTorch
     equivalent for a single-layer LSTM; approximated with output dropout)
  5. Delta-t positional embedding: Dense(256) on log(1 + dt), added
  6. Multi-head self-attention: 4 heads, key dim 64, residual + layer norm
  7. Attention pooling: learned softmax weights over the time axis
  8. Classifier: Dense(128, ReLU) -> Dropout(0.3) -> Dense(5)

Paper total: 773,470 trainable parameters (with identifier vocabulary
size 2014). Run this file directly to print the parameter count.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_CLASSES = 5
ID_BITS = 29
ID_EMBED_DIM = 32
STREAM_A_DIM = ID_BITS + ID_EMBED_DIM  # 61
STREAM_B_DIM = 14
CONV_FILTERS = 64
CONV_CHANNELS = 3 * CONV_FILTERS  # 192
SE_REDUCED = 12
FUSED_DIM = 128
LSTM_HIDDEN = 128
SEQ_DIM = 2 * LSTM_HIDDEN  # 256
MHSA_HEADS = 4


class MultiScaleConv(nn.Module):
    """Block 1: three parallel Conv1D branches (k=3/5/7) with BN, ReLU and a
    projected residual connection."""

    def __init__(self, in_dim: int):
        super().__init__()
        self.branches = nn.ModuleList(
            nn.Conv1d(in_dim, CONV_FILTERS, k, padding="same") for k in (3, 5, 7)
        )
        self.bn = nn.BatchNorm1d(CONV_CHANNELS)
        self.residual = nn.Conv1d(in_dim, CONV_CHANNELS, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, W, C_in) -> conv over time axis
        x = x.transpose(1, 2)  # (B, C_in, W)
        u = torch.cat([b(x) for b in self.branches], dim=1)  # (B, 192, W)
        u = F.relu(self.bn(u)) + self.residual(x)
        return u  # (B, 192, W)


class SEBlock(nn.Module):
    """Block 2: squeeze-and-excitation channel attention, eqs. (14)-(15)."""

    def __init__(self, channels: int = CONV_CHANNELS, reduced: int = SE_REDUCED):
        super().__init__()
        self.fc1 = nn.Linear(channels, reduced)
        self.fc2 = nn.Linear(reduced, channels)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        # u: (B, C, W)
        s = u.mean(dim=2)  # global average pooling over time
        s = torch.sigmoid(self.fc2(F.relu(self.fc1(s))))  # (B, C)
        return u * s.unsqueeze(2)


class AttentionPooling(nn.Module):
    """Block 7: learned softmax weighting over time, eqs. (17)-(18)."""

    def __init__(self, dim: int = SEQ_DIM):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(dim))
        self.b = nn.Parameter(torch.zeros(1))
        nn.init.normal_(self.w, std=0.02)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: (B, W, D)
        a = torch.softmax(h @ self.w + self.b, dim=1)  # (B, W)
        return (a.unsqueeze(2) * h).sum(dim=1)  # (B, D)


class DACBNet(nn.Module):
    def __init__(
        self,
        id_vocab_size: int = 2014,
        num_classes: int = NUM_CLASSES,
        lstm_dropout: float = 0.2,
        classifier_dropout: float = 0.3,
    ):
        super().__init__()
        # Identifier embedding (index 0 reserved for out-of-vocabulary).
        self.id_embedding = nn.Embedding(id_vocab_size, ID_EMBED_DIM)

        self.conv_a = MultiScaleConv(STREAM_A_DIM)
        self.conv_b = MultiScaleConv(STREAM_B_DIM)
        self.se_a = SEBlock()
        self.se_b = SEBlock()

        self.fusion = nn.Conv1d(2 * CONV_CHANNELS, FUSED_DIM, 1)

        self.bilstm = nn.LSTM(
            FUSED_DIM, LSTM_HIDDEN, batch_first=True, bidirectional=True
        )
        self.lstm_dropout = nn.Dropout(lstm_dropout)

        self.dt_proj = nn.Linear(1, SEQ_DIM)

        self.mhsa = nn.MultiheadAttention(SEQ_DIM, MHSA_HEADS, batch_first=True)
        self.norm = nn.LayerNorm(SEQ_DIM)

        self.pool = AttentionPooling()
        self.fc1 = nn.Linear(SEQ_DIM, 128)
        self.dropout = nn.Dropout(classifier_dropout)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(
        self,
        id_bits: torch.Tensor,  # (B, W, 29) binary identifier vectors
        id_idx: torch.Tensor,   # (B, W) identifier vocabulary indices
        x_b: torch.Tensor,      # (B, W, 14) payload/timing stream
        dt: torch.Tensor,       # (B, W) inter-arrival times (seconds)
    ) -> torch.Tensor:
        x_a = torch.cat([id_bits, self.id_embedding(id_idx)], dim=2)  # (B, W, 61)

        u_a = self.se_a(self.conv_a(x_a))  # (B, 192, W)
        u_b = self.se_b(self.conv_b(x_b))  # (B, 192, W)

        z = self.fusion(torch.cat([u_a, u_b], dim=1))  # (B, 128, W)
        z = z.transpose(1, 2)  # (B, W, 128)

        h, _ = self.bilstm(z)  # (B, W, 256)
        h = self.lstm_dropout(h)

        h = h + self.dt_proj(torch.log1p(dt).unsqueeze(2))  # temporal position

        attn, _ = self.mhsa(h, h, h)
        h = self.norm(h + attn)

        pooled = self.pool(h)  # (B, 256)
        return self.fc2(self.dropout(F.relu(self.fc1(pooled))))  # logits (B, 5)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = DACBNet()
    n = count_parameters(model)
    print(f"Trainable parameters: {n:,} (paper: 773,470)")
    b, w = 4, 32
    logits = model(
        torch.randint(0, 2, (b, w, ID_BITS)).float(),
        torch.randint(0, 2014, (b, w)),
        torch.rand(b, w, STREAM_B_DIM),
        torch.rand(b, w) * 0.001,
    )
    print("Forward pass OK, logits shape:", tuple(logits.shape))
