# src/test_gat_gru.py
import pickle, argparse, os
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import torch

from train_gat_gru import GAT_GRU_Model, build_windows, build_adjacency_from_train

def load_and_eval(csv, scaler_path="models/scaler.pkl", model_path="models/gat_gru_final.pth", window=60, threshold=0.5):
    df = pd.read_csv(csv).dropna()
    y = df["ATT_FLAG"].values.astype(int)
    X = df.drop(columns=["DATETIME", "ATT_FLAG"]).values.astype(float)

    # load scaler
    if not os.path.exists(scaler_path):
        raise FileNotFoundError("Scaler not found: " + scaler_path)
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
    X = scaler.transform(X)

    X_win, y_win = build_windows(X, y, window_size=window)
    # keep same split as training: use stratified split (80/20)
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X_win, y_win, test_size=0.2, random_state=42, stratify=y_win)

    adj = build_adjacency_from_train(X_train, threshold=0.3)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")

    n_nodes = X_train.shape[2]
    model = GAT_GRU_Model(n_nodes=n_nodes).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    preds_all, labels_all = [], []
    with torch.no_grad():
        X_test_t = torch.tensor(X_test, dtype=torch.float32).to(device)
        adj = adj.to(device)
        logits = model(X_test_t, adj)
        probs = torch.sigmoid(logits).cpu().numpy()
        preds_all = probs
        labels_all = y_test

    preds_bin = (preds_all > threshold).astype(int)
    print(classification_report(labels_all, preds_bin, digits=4))
    print("Confusion Matrix:")
    print(confusion_matrix(labels_all, preds_bin))
    print("ROC AUC:", roc_auc_score(labels_all, preds_all))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--scaler_path", default="models/scaler.pkl")
    parser.add_argument("--model_path", default="models/gat_gru_final.pth")
    parser.add_argument("--window", type=int, default=60)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    load_and_eval(args.csv, scaler_path=args.scaler_path, model_path=args.model_path, window=args.window, threshold=args.threshold)
