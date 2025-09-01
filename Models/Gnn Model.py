"""
Money Laundering Pattern Detection with Graph Neural Networks (PyTorch Geometric)
--------------------------------------------------------------------------------
- Task: Edge classification (flag suspicious transactions) using account graph.
- Nodes: Accounts (features like country, institution type, risk score, historical stats).
- Edges: Transactions (features like amount, time delta, channel). Labels: 1 = suspicious, 0 = normal.
- Model: GraphSAGE encoder for node embeddings + Edge MLP classifier (u,v,edge_attr -> ŷ ).
- Includes: data schema, CSV -> PyG conversion, train/val/test split by edges, class weighting,
            early stopping, metrics (PR-AUC, ROC-AUC, F1), checkpointing, inference, and
            optional XAI via GNNExplainer on a subgraph.

Requirements
------------
Python 3.9+
PyTorch >= 2.1, torch-geometric, torch-scatter, torch-sparse, pandas, numpy, scikit-learn, networkx

Install (CPU example):
    pip install torch --index-url https://download.pytorch.org/whl/cpu
    pip install torch-geometric torch-scatter torch-sparse
    pip install pandas numpy scikit-learn networkx

Run:
    python aml_gnn.py --edges transactions.csv --nodes accounts.csv --epochs 30

If you don't have real data yet, run the synthetic demo:
    python aml_gnn.py --demo --epochs 10

CSV Schemas
-----------
accounts.csv (nodes)
    account_id: str/int unique
    country: str (e.g., "IN", "US")
    institution_type: str (e.g., "bank", "fintech", "msb")
    kyc_risk_score: float (0-1)
    prior_suspicious_count: int

transactions.csv (edges)
    tx_id: str/int unique
    src: account_id (source)
    dst: account_id (destination)
    amount: float
    hours_since_last_between_pair: float (optional)
    channel: str (e.g., "wire", "cash", "crypto")
    is_suspicious: int {0,1} (label; 1 means laundering pattern)
    timestamp: ISO or epoch (optional; used for time-based splits if provided)

Notes
-----
- This is a reference training script. Replace feature engineering with your own.
- For very imbalanced data, tune class weights and consider focal loss.
- For scalable training on large graphs, consider NeighborLoader mini-batching.
"""

from __future__ import annotations
import argparse
import os
import random
from dataclasses import dataclass
from typing import Dict, Tuple, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_recall_fscore_support

try:
    from torch_geometric.data import Data
    from torch_geometric.utils import from_networkx
    from torch_geometric.nn import SAGEConv
except Exception as e:
    raise SystemExit("PyTorch Geometric not installed or incompatible: " + str(e))

import networkx as nx

# ------------------------------
# Utility: set seeds
# ------------------------------

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ------------------------------
# Feature engineering helpers
# ------------------------------

def one_hot_encode(series: pd.Series) -> Tuple[pd.DataFrame, Dict[str, int]]:
    cats = sorted(series.fillna("UNK").unique().tolist())
    mapping = {c: i for i, c in enumerate(cats)}
    idx = series.fillna("UNK").map(mapping).astype(int)
    # simple one-hot without sparse
    oh = np.zeros((len(series), len(cats)), dtype=np.float32)
    oh[np.arange(len(series)), idx.values] = 1.0
    cols = [f"{series.name}_{c}" for c in cats]
    return pd.DataFrame(oh, columns=cols, index=series.index), mapping


# ------------------------------
# Data loading and conversion
# ------------------------------

@dataclass
class AMLGraph:
    data: Data
    node_id_map: Dict


def build_graph_from_csv(edges_csv: str, nodes_csv: Optional[str] = None) -> AMLGraph:
    edges = pd.read_csv(edges_csv)
    if nodes_csv and os.path.exists(nodes_csv):
        nodes = pd.read_csv(nodes_csv)
    else:
        # derive nodes from edges if accounts file is missing
        accounts = pd.Index(edges['src']).union(pd.Index(edges['dst']))
        nodes = pd.DataFrame({'account_id': accounts})
        nodes['country'] = 'UNK'
        nodes['institution_type'] = 'UNK'
        nodes['kyc_risk_score'] = 0.0
        nodes['prior_suspicious_count'] = 0

    # Map account_id -> node index
    node_id_map = {acc: i for i, acc in enumerate(nodes['account_id'])}

    # Node features
    country_oh, _ = one_hot_encode(nodes['country'])
    inst_oh, _ = one_hot_encode(nodes['institution_type'])
    node_num = nodes[['kyc_risk_score', 'prior_suspicious_count']].astype(np.float32)
    x = pd.concat([country_oh, inst_oh, node_num], axis=1).astype(np.float32).values

    # Edge index & attributes
    missing_src = ~edges['src'].isin(node_id_map)
    missing_dst = ~edges['dst'].isin(node_id_map)
    if missing_src.any() or missing_dst.any():
        # add any missing accounts
        missing_accounts = pd.Index(edges.loc[missing_src, 'src']).union(pd.Index(edges.loc[missing_dst, 'dst']))
        start = len(node_id_map)
        for j, acc in enumerate(missing_accounts):
            node_id_map[acc] = start + j
        # extend node feature matrix with zeros for new nodes
        add_n = len(missing_accounts)
        if add_n > 0:
            x = np.vstack([x, np.zeros((add_n, x.shape[1]), dtype=np.float32)])

    src_idx = edges['src'].map(node_id_map).astype(int).values
    dst_idx = edges['dst'].map(node_id_map).astype(int).values
    edge_index = np.vstack([src_idx, dst_idx])  # shape [2, E]

    # Edge attributes
    amount = edges['amount'].astype(np.float32).fillna(0.0).values.reshape(-1, 1)
    if 'hours_since_last_between_pair' in edges.columns:
        hdelta = edges['hours_since_last_between_pair'].astype(np.float32).fillna(9999.0).values.reshape(-1, 1)
    else:
        hdelta = np.zeros_like(amount)
    if 'channel' in edges.columns:
        channel_oh, _ = one_hot_encode(edges['channel'])
        channel_feat = channel_oh.astype(np.float32).values
    else:
        channel_feat = np.zeros((len(edges), 1), dtype=np.float32)

    edge_attr = np.hstack([amount, hdelta, channel_feat]).astype(np.float32)

    # Labels for edges
    if 'is_suspicious' not in edges.columns:
        raise ValueError("edges_csv must contain 'is_suspicious' column with 0/1 labels.")
    y = edges['is_suspicious'].astype(int).values

    # Build PyG Data
    data = Data(
        x=torch.from_numpy(x),
        edge_index=torch.from_numpy(edge_index).long(),
        edge_attr=torch.from_numpy(edge_attr),
    )
    data.edge_label = torch.from_numpy(y).long()

    # Optional timestamp for time-based splits
    if 'timestamp' in edges.columns:
        try:
            ts = pd.to_datetime(edges['timestamp'], errors='coerce').astype('int64') // 10**9
        except Exception:
            ts = pd.Series(np.zeros(len(edges), dtype=np.int64))
        data.edge_timestamp = torch.from_numpy(ts.values).long()

    return AMLGraph(data=data, node_id_map=node_id_map)


# ------------------------------
# Splitting edges into train/val/test
# ------------------------------

def edge_split(data: Data, train_ratio=0.7, val_ratio=0.15, use_time: bool = False):
    E = data.edge_index.size(1)
    idx = np.arange(E)
    if use_time and hasattr(data, 'edge_timestamp'):
        # sort by time and take earliest for train, then val, then latest for test
        order = torch.argsort(data.edge_timestamp).cpu().numpy()
        idx = order
    np.random.shuffle(idx) if not use_time else None

    n_train = int(train_ratio * E)
    n_val = int(val_ratio * E)
    train_idx = idx[:n_train]
    val_idx = idx[n_train:n_train + n_val]
    test_idx = idx[n_train + n_val:]

    data.train_edge_mask = torch.zeros(E, dtype=torch.bool)
    data.val_edge_mask = torch.zeros(E, dtype=torch.bool)
    data.test_edge_mask = torch.zeros(E, dtype=torch.bool)
    data.train_edge_mask[torch.from_numpy(train_idx)] = True
    data.val_edge_mask[torch.from_numpy(val_idx)] = True
    data.test_edge_mask[torch.from_numpy(test_idx)] = True
    return data


# ------------------------------
# Model
# ------------------------------

class EdgeClassifierGNN(nn.Module):
    def __init__(self, in_channels: int, edge_in: int, hidden: int = 128, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.convs = nn.ModuleList()
        dims = [in_channels] + [hidden] * num_layers
        for i in range(num_layers):
            self.convs.append(SAGEConv(dims[i], dims[i+1]))
        self.dropout = nn.Dropout(dropout)
        # Edge MLP: [h_u || h_v || edge_attr] -> logits
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * hidden + edge_in, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 2)
        )

    def forward(self, x, edge_index, edge_attr):
        h = x
        for conv in self.convs:
            h = conv(h, edge_index)
            h = F.relu(h)
            h = self.dropout(h)
        # Gather node embeddings for each edge
        src, dst = edge_index
        hu = h[src]
        hv = h[dst]
        z = torch.cat([hu, hv, edge_attr], dim=-1)
        logits = self.edge_mlp(z)
        return logits


# ------------------------------
# Training and evaluation
# ------------------------------

def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    y_pred = (y_prob >= 0.5).astype(int)
    roc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float('nan')
    pr = average_precision_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else float('nan')
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary', zero_division=0)
    return {"roc_auc": roc, "pr_auc": pr, "precision": p, "recall": r, "f1": f1}


def train_model(data: Data, epochs=30, lr=1e-3, weight_decay=1e-4, hidden=128, layers=2, dropout=0.2, device="cpu"):
    data = data.to(device)
    in_channels = data.x.size(-1)
    edge_in = data.edge_attr.size(-1)
    model = EdgeClassifierGNN(in_channels, edge_in, hidden=hidden, num_layers=layers, dropout=dropout).to(device)

    # Class weights to handle imbalance
    y = data.edge_label
    pos_weight = (y == 0).sum() / (y == 1).sum().clamp(min=1)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, pos_weight.item()], device=device))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val = -np.inf
    best_state = None
    patience, patience_ctr = 5, 0

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(data.x, data.edge_index, data.edge_attr)
        loss = criterion(logits[data.train_edge_mask], data.edge_label[data.train_edge_mask])
        loss.backward()
        optimizer.step()

        # Evaluate
        model.eval()
        with torch.no_grad():
            probs = F.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy()
            y_np = data.edge_label.cpu().numpy()
            train_metrics = compute_metrics(y_np[data.train_edge_mask.cpu().numpy()], probs[data.train_edge_mask.cpu().numpy()])
            val_metrics = compute_metrics(y_np[data.val_edge_mask.cpu().numpy()], probs[data.val_edge_mask.cpu().numpy()])

        val_score = val_metrics["pr_auc"] if not np.isnan(val_metrics["pr_auc"]) else val_metrics["roc_auc"]
        improved = val_score > best_val
        if improved:
            best_val = val_score
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            patience_ctr = 0
        else:
            patience_ctr += 1

        print(f"Epoch {epoch:03d} | Loss {loss.item():.4f} | "
              f"Train F1 {train_metrics['f1']:.3f} | Val PR-AUC {val_metrics['pr_auc']:.3f} | Val ROC-AUC {val_metrics['roc_auc']:.3f}")

        if patience_ctr >= patience:
            print("Early stopping.")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Final test evaluation
    model.eval()
    with torch.no_grad():
        logits = model(data.x, data.edge_index, data.edge_attr)
        probs = F.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        y_np = data.edge_label.cpu().numpy()
        test_metrics = compute_metrics(y_np[data.test_edge_mask.cpu().numpy()], probs[data.test_edge_mask.cpu().numpy()])

    print("Test metrics:", test_metrics)
    return model, test_metrics


# ------------------------------
# Inference helper
# ------------------------------

def score_edges(model: nn.Module, data: Data, device="cpu") -> np.ndarray:
    model.eval()
    with torch.no_grad():
        logits = model(data.x.to(device), data.edge_index.to(device), data.edge_attr.to(device))
        probs = F.softmax(logits, dim=-1)[:, 1].cpu().numpy()
    return probs


# ------------------------------
# Synthetic demo generator
# ------------------------------

def make_synthetic_demo(n_accounts=2000, n_edges=8000, seed=42) -> AMLGraph:
    rng = np.random.default_rng(seed)
    accounts = pd.DataFrame({
        'account_id': np.arange(n_accounts),
        'country': rng.choice(['IN','US','GB','AE','CN','BR','UNK'], size=n_accounts, p=[.25,.2,.1,.1,.15,.1,.1]),
        'institution_type': rng.choice(['bank','fintech','msb'], size=n_accounts, p=[.7,.2,.1]),
        'kyc_risk_score': rng.random(n_accounts),
        'prior_suspicious_count': rng.poisson(0.05, size=n_accounts)
    })
    # Preferential attach graph + random edges
    G = nx.barabasi_albert_graph(n=n_accounts, m=3, seed=seed)
    base_edges = list(G.edges())
    extra = list(zip(rng.integers(0,n_accounts,size=n_edges), rng.integers(0,n_accounts,size=n_edges)))
    all_pairs = base_edges + extra

    rows = []
    for (u,v) in all_pairs:
        amount = float(np.maximum(10, rng.lognormal(mean=8.5, sigma=1.0)))
        channel = rng.choice(['wire','cash','crypto','rtgs'])
        hours_delta = float(rng.exponential(48))
        # Hidden laundering motif: small cycles + bursts + cross-border hubs
        suspicious = 0
        if rng.random() < 0.02:
            suspicious = 1
        if (accounts.loc[u,'country'] != accounts.loc[v,'country']) and amount > 1e6 and rng.random() < 0.2:
            suspicious = 1
        if hours_delta < 2 and amount > 2e5 and rng.random() < 0.5:
            suspicious = 1
        rows.append({
            'tx_id': len(rows), 'src': u, 'dst': v, 'amount': amount,
            'hours_since_last_between_pair': hours_delta, 'channel': channel,
            'is_suspicious': suspicious, 'timestamp': pd.Timestamp('2024-01-01') + pd.Timedelta(hours=int(hours_delta)+len(rows)%5000)
        })
    tx = pd.DataFrame(rows)

    # Save temporary CSVs for inspection
    accounts.to_csv('demo_accounts.csv', index=False)
    tx.to_csv('demo_transactions.csv', index=False)

    return build_graph_from_csv('demo_transactions.csv', 'demo_accounts.csv')


# ------------------------------
# Optional: simple explanation via gradients (edge importance)
# ------------------------------

def edge_importance_scores(model: nn.Module, data: Data, target_class: int = 1, device="cpu") -> torch.Tensor:
    model.eval()
    x = data.x.clone().to(device).requires_grad_(True)
    edge_attr = data.edge_attr.clone().to(device).requires_grad_(True)
    edge_index = data.edge_index.to(device)
    logits = model(x, edge_index, edge_attr)
    probs = F.softmax(logits, dim=-1)[:, target_class]
    score = probs.sum()
    score.backward()
    # Gradient * input as saliency
    saliency = (edge_attr.grad * edge_attr).abs().sum(dim=-1).detach().cpu()
    return saliency


# ------------------------------
# Main
# ------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--edges', type=str, help='Path to transactions.csv')
    parser.add_argument('--nodes', type=str, default=None, help='Path to accounts.csv (optional)')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--hidden', type=int, default=128)
    parser.add_argument('--layers', type=int, default=2)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--time_split', action='store_true', help='Use timestamp for chronological split')
    parser.add_argument('--demo', action='store_true', help='Run synthetic demo if no CSVs provided')
    args = parser.parse_args()

    set_seed(args.seed)

    if args.demo:
        aml = make_synthetic_demo()
    else:
        if not args.edges:
            raise SystemExit('Provide --edges transactions.csv OR use --demo')
        aml = build_graph_from_csv(args.edges, args.nodes)

    data = edge_split(aml.data, use_time=args.time_split)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, test_metrics = train_model(
        data=data, epochs=args.epochs, lr=args.lr, hidden=args.hidden,
        layers=args.layers, dropout=args.dropout, device=device
    )

    # Save artifacts
    os.makedirs('artifacts', exist_ok=True)
    torch.save(model.state_dict(), 'artifacts/edge_gnn.pt')
    torch.save(data, 'artifacts/graph_data.pt')
    with open('artifacts/test_metrics.txt', 'w') as f:
        f.write(str(test_metrics))
    print('Saved artifacts to ./artifacts')

    # Example: compute and save edge importance
    saliency = edge_importance_scores(model, data, device=device)
    topk = torch.topk(saliency, k=min(20, saliency.numel()))
    imp_df = pd.DataFrame({'edge_index': topk.indices.cpu().numpy(), 'importance': topk.values.cpu().numpy()})
    imp_df.to_csv('artifacts/top_edge_importance.csv', index=False)
    print('Saved top edge explanations to artifacts/top_edge_importance.csv')


if __name__ == '__main__':
    main()
