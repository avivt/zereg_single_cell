"""
Gene expression -> age-class classification on Mac CPU
Complete runnable PyTorch script with random data.

Model: Perceiver-like gene aggregator:
- Treat 10,000 genes as fixed features.
- Build gene tokens = gene_id_embedding + expr_mlp(expression).
- Compress 10k gene tokens into M latent tokens via cross-attention (O(M*G)).
- Run a small Transformer encoder over latents + CLS and classify.

This is MUCH more CPU-friendly than full self-attention over 10k tokens.
"""

import math
import time
import random
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# -----------------------------
# Reproducibility helpers
# -----------------------------
def seed_all(seed: int = 0):
    random.seed(seed)
    torch.manual_seed(seed)


# -----------------------------
# Synthetic data generation
# -----------------------------
def make_synthetic_gene_age_data(
    n_samples: int = 2000,
    num_genes: int = 10_000,
    num_classes: int = 20,
    n_informative_genes: int = 256,
    noise_std: float = 0.10,
    seed: int = 0,
):
    """
    Create a toy dataset where age class depends on a small subset of genes.

    X in [0,1], shape [N, G]
    y integer class, shape [N]
    """
    g = torch.Generator().manual_seed(seed)

    # Choose informative genes
    informative_idx = torch.randperm(num_genes, generator=g)[:n_informative_genes]

    # Per-class "prototype" patterns on informative genes
    # (num_classes, n_informative_genes), values in [0,1]
    prototypes = torch.rand(num_classes, n_informative_genes, generator=g)

    # Random labels
    y = torch.randint(low=0, high=num_classes, size=(n_samples,), generator=g)

    # Base expression is low background noise
    X = torch.rand(n_samples, num_genes, generator=g) * 0.15  # background in [0, 0.15]

    # For each sample, add class-specific signal on informative genes
    # Signal strength: bigger = easier classification
    signal_strength = 0.85
    X[:, informative_idx] = (
        signal_strength * prototypes[y] + (1.0 - signal_strength) * X[:, informative_idx]
    )

    # Add Gaussian noise, clamp to [0,1]
    X = torch.clamp(X + noise_std * torch.randn_like(X), 0.0, 1.0)

    return X.float(), y.long(), informative_idx


# -----------------------------
# Dataset
# -----------------------------
class GeneAgeDataset(Dataset):
    def __init__(self, X: torch.Tensor, y: torch.Tensor):
        assert X.ndim == 2 and y.ndim == 1
        assert X.shape[0] == y.shape[0]
        self.X = X.contiguous()
        self.y = y.contiguous()

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# -----------------------------
# Model (Perceiver-like)
# -----------------------------
class CrossAttentionPool(nn.Module):
    def __init__(self, num_genes: int, d_model: int, nhead: int, m_latents: int, dropout: float):
        super().__init__()
        self.num_genes = num_genes
        self.d_model = d_model
        self.m_latents = m_latents

        self.gene_emb = nn.Embedding(num_genes, d_model)

        self.expr_mlp = nn.Sequential(
            nn.Linear(1, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

        self.latents = nn.Parameter(torch.randn(1, m_latents, d_model) * 0.02)

        self.ln_q = nn.LayerNorm(d_model)
        self.ln_kv = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, G] in [0,1]
        returns: [B, M, D]
        """
        B, G = x.shape
        if G != self.num_genes:
            raise ValueError(f"Expected num_genes={self.num_genes}, got {G}")

        device = x.device
        gene_ids = torch.arange(G, device=device).unsqueeze(0).expand(B, G)  # [B,G]

        gene_tokens = self.gene_emb(gene_ids) + self.expr_mlp(x.unsqueeze(-1))  # [B,G,D]
        lat = self.latents.expand(B, -1, -1)  # [B,M,D]

        q = self.ln_q(lat)
        kv = self.ln_kv(gene_tokens)

        lat2, _ = self.attn(q, kv, kv, need_weights=False)
        return lat + lat2  # residual


class GeneAgePerceiverClassifier(nn.Module):
    def __init__(
        self,
        num_genes: int,
        num_classes: int,
        d_model: int = 128,
        nhead: int = 4,
        m_latents: int = 64,
        num_layers: int = 2,
        dim_ff: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.pool = CrossAttentionPool(num_genes, d_model, nhead, m_latents, dropout)

        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.ln = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        lat = self.pool(x)  # [B,M,D]
        B = x.size(0)
        cls = self.cls.expand(B, 1, lat.size(-1))
        seq = torch.cat([cls, lat], dim=1)  # [B, 1+M, D]
        h = self.encoder(seq)
        h_cls = self.ln(h[:, 0])
        return self.head(h_cls)  # [B,C]


# -----------------------------
# Train / Eval
# -----------------------------
@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: str):
    model.eval()
    total_loss, total_correct, total = 0.0, 0, 0
    for X, y in loader:
        X = X.to(device)
        y = y.to(device)
        logits = model(X)
        loss = F.cross_entropy(logits, y)
        total_loss += loss.item() * X.size(0)
        total_correct += (logits.argmax(dim=1) == y).sum().item()
        total += X.size(0)
    return total_loss / total, total_correct / total


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: str,
    epochs: int = 10,
    lr: float = 2e-3,
    weight_decay: float = 1e-2,
):
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    for ep in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        total_loss, total_correct, total = 0.0, 0, 0

        for X, y in train_loader:
            X = X.to(device)
            y = y.to(device)

            opt.zero_grad(set_to_none=True)
            logits = model(X)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()

            total_loss += loss.item() * X.size(0)
            total_correct += (logits.argmax(dim=1) == y).sum().item()
            total += X.size(0)

        tr_loss = total_loss / total
        tr_acc = total_correct / total
        va_loss, va_acc = evaluate(model, val_loader, device)
        dt = time.time() - t0
        print(f"Epoch {ep:02d} | {dt:5.1f}s | train loss {tr_loss:.4f} acc {tr_acc:.3f} | val loss {va_loss:.4f} acc {va_acc:.3f}")


# -----------------------------
# Main
# -----------------------------
def main():
    seed_all(0)

    device = "cpu"  # Mac CPU
    torch.set_num_threads(max(1, torch.get_num_threads()))
    print("Device:", device)
    print("PyTorch:", torch.__version__)
    print("Threads:", torch.get_num_threads())

    # Problem sizes (CPU-friendly defaults)
    num_genes = 10_000
    num_classes = 20

    # Generate synthetic data
    X, y, informative_idx = make_synthetic_gene_age_data(
        n_samples=2500,
        num_genes=num_genes,
        num_classes=num_classes,
        n_informative_genes=256,
        noise_std=0.08,
        seed=0,
    )
    print("X:", tuple(X.shape), "y:", tuple(y.shape))
    print("Example informative genes:", informative_idx[:10].tolist())

    # Train/val split
    n = X.shape[0]
    perm = torch.randperm(n)
    n_train = int(0.8 * n)
    tr_idx, va_idx = perm[:n_train], perm[n_train:]

    train_ds = GeneAgeDataset(X[tr_idx], y[tr_idx])
    val_ds = GeneAgeDataset(X[va_idx], y[va_idx])

    # DataLoaders
    # On CPU, num_workers=0 is often simplest/fastest (no multiprocessing overhead)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)

    # Model config (CPU-friendly)
    model = GeneAgePerceiverClassifier(
        num_genes=num_genes,
        num_classes=num_classes,
        d_model=128,
        nhead=4,
        m_latents=64,     # increase to 128 if you can afford it
        num_layers=2,     # increase to 3-4 for more capacity
        dim_ff=512,
        dropout=0.1,
    )
    print("Model parameters:", sum(p.numel() for p in model.parameters()) / 1e6, "M")

    train(
        model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=10,
        lr=2e-3,
        weight_decay=1e-2,
    )

    # Quick inference demo on a small batch
    model.eval()
    Xb, yb = next(iter(val_loader))
    with torch.no_grad():
        logits = model(Xb.to(device))
        pred = logits.argmax(dim=1).cpu()
    print("Pred classes:", pred[:10].tolist())
    print("True classes:", yb[:10].tolist())


if __name__ == "__main__":
    main()
