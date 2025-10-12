# src/train_gat_gru.py
"""
Stable, fixed GAT + GRU training script.
- Uses per-time-step GAT over sensor-feature graph (nodes = sensors/features).
- Pools node embeddings per time step and feeds sequence to GRU.
- Robust scaler loading/saving (pickle).
- Defaults to CPU to avoid MPS OOM on small macs; optional --device mps.
"""

import os
import argparse
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

# -----------------------------
# GAT Layer (vectorized, safe)
# -----------------------------
class GATLayer(nn.Module):
    def __init__(self, in_features, out_features, heads=4, dropout=0.3, alpha=0.2):
        """
        in_features: node input dim (for our setup this will be 1, scalar per node per time)
        out_features: per-head output dim
        heads: number of attention heads
        """
        super().__init__()
        self.heads = heads
        self.out_features = out_features
        self.dropout = dropout
        self.leakyrelu = nn.LeakyReLU(alpha)

        # linear projection for all heads at once
        self.linear = nn.Linear(in_features, out_features * heads, bias=False)
        # attention vector per head (for concatenated Wh_i || Wh_j)
        self.attn = nn.Parameter(torch.Tensor(heads, 2 * out_features))
        nn.init.xavier_uniform_(self.attn.data, gain=1.414)

    def forward(self, h, adj):
        """
        h: (B, N, in_features)
        adj: (N, N) adjacency matrix (0/1 or weights) - will be broadcast across batch & heads
        returns: (B, N, out_features)  # heads averaged
        """
        B, N, _ = h.shape
        device = h.device

        # Project: (B, N, heads*out) -> reshape (B, heads, N, out)
        Wh = self.linear(h)  # (B, N, heads*out)
        Wh = Wh.view(B, N, self.heads, self.out_features)
        Wh = Wh.permute(0, 2, 1, 3)  # (B, heads, N, out)

        # prepare pairwise concat Wh_i || Wh_j
        # Wh_i: (B, heads, N, 1, out) -> expand to (B, heads, N, N, out)
        Wh_i = Wh.unsqueeze(3).expand(-1, -1, -1, N, -1)
        Wh_j = Wh.unsqueeze(2).expand(-1, -1, N, -1, -1)
        # concat along last dim -> (B, heads, N, N, 2*out)
        concat = torch.cat([Wh_i, Wh_j], dim=-1)

        # attn: (heads, 2*out) -> (1, heads, 1, 1, 2*out)
        a = self.attn.unsqueeze(0).unsqueeze(2).unsqueeze(2)

        # compute e = LeakyReLU( sum(concat * a, dim=-1) ) -> (B, heads, N, N)
        e = self.leakyrelu((concat * a).sum(dim=-1))

        # mask with adjacency: adj shape (N,N) -> (1,1,N,N)
        adj_mask = adj.to(device).unsqueeze(0).unsqueeze(0)
        neg_inf = torch.tensor(-9e15, device=device, dtype=e.dtype)
        e = torch.where(adj_mask > 0, e, neg_inf)

        # attention coefficients
        attention = F.softmax(e, dim=-1)  # (B, heads, N, N)
        attention = F.dropout(attention, self.dropout, training=self.training)

        # Weighted sum: attention @ Wh -> (B, heads, N, out)
        h_prime = torch.matmul(attention, Wh)  # (B, heads, N, out)

        # move heads to last axis and average across heads -> (B, N, out)
        h_prime = h_prime.permute(0, 2, 1, 3).mean(dim=2)

        return F.elu(h_prime)


# -----------------------------
# GAT + GRU Model
# -----------------------------
class GAT_GRU_Model(nn.Module):
    def __init__(self, num_nodes, gat_in=1, gat_out=32, gat_heads=4, gru_hidden=64):
        """
        num_nodes: number of graph nodes (== number of original sensors/features)
        gat_in: node feature dim (1: scalar reading per sensor at a time step)
        """
        super().__init__()
        self.num_nodes = num_nodes
        self.gat = GATLayer(in_features=gat_in, out_features=gat_out, heads=gat_heads, dropout=0.3)
        self.gru = nn.GRU(input_size=gat_out, hidden_size=gru_hidden, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(gru_hidden, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 1)
        )

    def forward(self, seq, adj):
        """
        seq: (B, T, N)  # T = window_size, N = num_nodes (features)
        adj: (N, N)
        returns logits: (B,) or (B,1)
        """
        B, T, N = seq.shape
        device = seq.device
        adj = adj.to(device)

        # For each time-step, run GAT over nodes (each node has scalar feature)
        # Build time sequence of pooled node embeddings
        pooled_list = []
        # To save a bit of overhead, we'll iterate along time dimension (T typically small like 60)
        for t in range(T):
            h_t = seq[:, t, :].unsqueeze(-1)  # (B, N, 1)
            out_nodes = self.gat(h_t, adj)     # (B, N, gat_out)
            pooled = out_nodes.mean(dim=1)     # (B, gat_out)  -- mean pooling across nodes
            pooled_list.append(pooled.unsqueeze(1))

        gat_seq = torch.cat(pooled_list, dim=1)  # (B, T, gat_out)

        gru_out, _ = self.gru(gat_seq)           # (B, T, gru_hidden)
        last = gru_out[:, -1, :]                 # (B, gru_hidden)

        logits = self.fc(last).squeeze(-1)       # (B,)
        return logits


# -----------------------------
# Utility: windowing function
# -----------------------------
def build_windows(X, y, window_size=60):
    Xs, ys = [], []
    for i in range(len(X) - window_size):
        Xs.append(X[i: i + window_size])
        ys.append(y[i + window_size])   # label is next sample's ATT_FLAG (aligned with your previous approach)
    return np.array(Xs), np.array(ys)


# -----------------------------
# Training & Evaluation
# -----------------------------
def train_and_eval(args):
    print(f"📊 Raw dataset loading from: {args.csv}")
    df = pd.read_csv(args.csv)
    df = df.dropna()
    y = df["ATT_FLAG"].values.astype(int)
    X = df.drop(columns=["DATETIME", "ATT_FLAG"]).values.astype(float)
    N_features = X.shape[1]
    print(f"📊 Raw dataset shape: {X.shape}, labels: {np.bincount(y)}")

    # --- Load or fit scaler (pickle) ---
    scaler = None
    if args.scaler_path and os.path.exists(args.scaler_path):
        try:
            with open(args.scaler_path, "rb") as f:
                scaler = pickle.load(f)
            print(f"✅ Loaded scaler from {args.scaler_path} (pickle)")
            X = scaler.transform(X)
        except Exception as e:
            print(f"⚠️ Failed to load scaler from {args.scaler_path}: {e}")
            scaler = None

    if scaler is None:
        print("🧠 Fitting new scaler...")
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
        if args.scaler_path:
            try:
                os.makedirs(os.path.dirname(args.scaler_path) or ".", exist_ok=True)
                with open(args.scaler_path, "wb") as f:
                    pickle.dump(scaler, f)
                print(f"✅ Scaler saved to {args.scaler_path} (pickle)")
            except Exception as e:
                print(f"⚠️ Failed to save scaler: {e}")

    # --- Build windows ---
    X_win, y_win = build_windows(X, y, window_size=args.window_size)
    print(f"📊 Windows: {X_win.shape}, Labels distribution: {np.bincount(y_win.astype(int))}")

    # train/test split (stratify = preserve class imbalance)
    X_train, X_test, y_train, y_test = train_test_split(
        X_win, y_win, test_size=args.test_size, random_state=42, stratify=y_win
    )

    # Torch tensors
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32)
    y_test_t = torch.tensor(y_test, dtype=torch.float32)

    train_ds = TensorDataset(X_train_t, y_train_t)
    test_ds = TensorDataset(X_test_t, y_test_t)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    # Build adjacency (feature correlation on training data)
    # we compute correlation across flattened time x samples -> shape (N,N)
    corr = np.corrcoef(X_train.reshape(-1, N_features), rowvar=False)
    corr = np.nan_to_num(corr)
    # threshold to get adjacency; keep diagonal 1
    adj_np = (np.abs(corr) >= args.corr_threshold).astype(float)
    np.fill_diagonal(adj_np, 1.0)
    adj = torch.tensor(adj_np, dtype=torch.float32)
    print(f"🔗 Adjacency built. nodes: {adj.shape[0]}, edges (approx): {np.sum(adj_np)/2:.1f} (undirected approx)")

    # Device selection
    if args.device == "mps" and torch.backends.mps.is_available():
        device = torch.device("mps")
    elif args.device == "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"⚙️ Running on device: {device}")

    # Model
    model = GAT_GRU_Model(num_nodes=N_features,
                          gat_in=1,
                          gat_out=args.gat_out,
                          gat_heads=args.gat_heads,
                          gru_hidden=args.gru_hidden).to(device)

    # Pos weight for BCE (handle class imbalance)
    pos = float(np.sum(y_train == 1))
    neg = float(np.sum(y_train == 0))
    pos_weight = (neg / (pos + 1e-6)) if pos > 0 else 1.0
    pos_weight_tensor = torch.tensor(pos_weight, dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    best_auc = 0.0
    patience_counter = 0

    # Training loop
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for xb, yb in train_loader:
            xb = xb.to(device)         # (B, T, N)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb, adj.to(device))   # (B,)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        # Validation
        model.eval()
        preds_all, labels_all = [], []
        with torch.no_grad():
            for xb, yb in test_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                probs = torch.sigmoid(model(xb, adj.to(device)))
                preds_all.extend(probs.cpu().numpy())
                labels_all.extend(yb.cpu().numpy())

        auc = roc_auc_score(labels_all, preds_all) if len(np.unique(labels_all)) > 1 else 0.0
        scheduler.step(auc)

        print(f"Epoch {epoch:02d}: train_loss={np.mean(losses):.4f} val_auc={auc:.4f}")

        # checkpoint best
        if auc > best_auc + 1e-6:
            best_auc = auc
            torch.save(model.state_dict(), args.checkpoint_path)
            print(f"✅ Saved checkpoint: {args.checkpoint_path}")
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print("🛑 Early stopping triggered.")
                break

    # Final evaluation: load best checkpoint
    if os.path.exists(args.checkpoint_path):
        model.load_state_dict(torch.load(args.checkpoint_path, map_location=device))
        print("✅ Loaded best checkpoint for final eval.")

    model.to(device).eval()
    preds_all, labels_all = [], []
    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            probs = torch.sigmoid(model(xb, adj.to(device)))
            preds_all.extend(probs.cpu().numpy())
            labels_all.extend(yb.cpu().numpy())

    # choose default threshold 0.5 (you can tune)
    preds_bin = (np.array(preds_all) >= 0.5).astype(int)
    print("\n=== Final Evaluation ===")
    print(classification_report(labels_all, preds_bin, digits=4))
    print("Confusion Matrix:")
    print(confusion_matrix(labels_all, preds_bin))
    print("ROC AUC:", roc_auc_score(labels_all, preds_all))

    # Save final model state dict
    torch.save(model.state_dict(), args.final_model_path)
    print(f"✅ Final model saved to {args.final_model_path}")


# -----------------------------
# Main / arg parsing
# -----------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, required=True, help="Path to dataset CSV")
    parser.add_argument("--scaler_path", type=str, default="models/scaler.pkl")
    parser.add_argument("--checkpoint_path", type=str, default="models/gat_gru_checkpoint.pth")
    parser.add_argument("--final_model_path", type=str, default="models/gat_gru_final.pth")
    parser.add_argument("--window_size", type=int, default=60)
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--corr_threshold", type=float, default=0.3,
                        help="Threshold (abs corr) to build adjacency")
    parser.add_argument("--gat_out", type=int, default=32)
    parser.add_argument("--gat_heads", type=int, default=4)
    parser.add_argument("--gru_hidden", type=int, default=64)
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "mps", "cuda"])
    args = parser.parse_args()

    os.makedirs("models", exist_ok=True)
    train_and_eval(args)
