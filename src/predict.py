"""Load saved model and print a few predictions."""

from __future__ import annotations

import argparse

import torch

from .model import ANNRegressor
from .utils import load_dataframe, make_splits, set_seed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Predict with saved ANN regression model.")
    p.add_argument("--data_path", type=str, default="data/powerplant_data.csv")
    p.add_argument("--model_path", type=str, default="models/best_model.pt")
    p.add_argument("--n", type=int, default=10, help="Number of sample predictions to print.")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    df = load_dataframe(args.data_path)
    split = make_splits(df, target_col="PE", test_size=0.2, seed=args.seed)

    X_test = torch.tensor(split.X_test, dtype=torch.float32)
    y_test = split.y_test

    model = ANNRegressor(input_dim=X_test.shape[1], hidden_dim=6)
    model.load_state_dict(torch.load(args.model_path, map_location="cpu"))
    model.eval()

    with torch.no_grad():
        preds = model(X_test).numpy().reshape(-1)

    n = min(args.n, len(preds))
    print("Sample predictions (Predicted vs Actual):")
    for i in range(n):
        print(f"{i+1:02d}. {preds[i]:.3f}  |  {float(y_test[i]):.3f}")


if __name__ == "__main__":
    main()
