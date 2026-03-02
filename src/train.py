"""Train ANN regressor and save best checkpoint."""

from __future__ import annotations

import argparse
import os

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from .model import ANNRegressor
from .utils import compute_metrics, load_dataframe, make_splits, save_json, set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train ANN regression model (PyTorch).")
    p.add_argument("--data_path", type=str, default="data/powerplant_data.csv")
    p.add_argument("--out_path", type=str, default="models/best_model.pt")
    p.add_argument("--metrics_path", type=str, default="reports/metrics.json")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--test_size", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    df = load_dataframe(args.data_path)
    split = make_splits(df, target_col="PE", test_size=args.test_size, seed=args.seed)

    # Tensors
    X_train = torch.tensor(split.X_train, dtype=torch.float32)
    y_train = torch.tensor(split.y_train, dtype=torch.float32).view(-1, 1)
    X_test = torch.tensor(split.X_test, dtype=torch.float32)
    y_test = torch.tensor(split.y_test, dtype=torch.float32).view(-1, 1)

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=args.batch_size, shuffle=False)

    model = ANNRegressor(input_dim=X_train.shape[1], hidden_dim=6)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    best_val = float("inf")

    for epoch in range(args.epochs):
        # Train
        model.train()
        running = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            running += loss.item()
        train_loss = running / len(train_loader)

        # Validate
        model.eval()
        val_running = 0.0
        with torch.no_grad():
            for xb, yb in test_loader:
                pred = model(xb)
                loss = criterion(pred, yb)
                val_running += loss.item()  # keep as float
        val_loss = val_running / len(test_loader)

        print(f"Epoch {epoch+1:03d}/{args.epochs} | train MSE={train_loss:.6f} | val MSE={val_loss:.6f}")

        if val_loss < best_val:
            best_val = val_loss
            os.makedirs(os.path.dirname(args.out_path), exist_ok=True)
            torch.save(model.state_dict(), args.out_path)

    # Final metrics using best checkpoint
    model.load_state_dict(torch.load(args.out_path, map_location="cpu"))
    model.eval()
    with torch.no_grad():
        train_pred = model(X_train).numpy()
        test_pred = model(X_test).numpy()

    train_metrics = compute_metrics(split.y_train, train_pred)
    test_metrics = compute_metrics(split.y_test, test_pred)

    save_json({"train": train_metrics, "test": test_metrics}, args.metrics_path)
    print(f"Saved best model -> {args.out_path}")
    print(f"Saved metrics -> {args.metrics_path}")


if __name__ == "__main__":
    main()
