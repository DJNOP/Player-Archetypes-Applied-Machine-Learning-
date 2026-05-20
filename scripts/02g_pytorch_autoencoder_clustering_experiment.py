import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    FBREF_PLAYER_SEASON_FEATURES_PATH,
    LATEST_FIGURES_DIR,
    LATEST_TABLES_DIR,
)
from src.fbref_clustering import (  # noqa: E402
    calculate_metrics,
    fit_predict_method,
    scale_fbref_features,
    summarize_fbref_clusters,
    calculate_feature_zscores,
)
from src.fbref_features import (  # noqa: E402
    get_fbref_feature_groups,
    missing_advanced_feature_groups,
    prepare_fbref_clustering_data,
)


OPTIONAL_MESSAGE = (
    "PyTorch is not installed. Install requirements-optional.txt to run this experiment."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optional PyTorch autoencoder clustering experiment.")
    parser.add_argument("--min-minutes", type=float, default=900)
    parser.add_argument("--latent-dims", nargs="*", type=int, default=[4, 8, 16])
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--k-values", nargs="*", type=int, default=[18, 30, 45])
    parser.add_argument(
        "--simulate-missing-torch",
        action="store_true",
        help="Test hook: exercise the clean missing-torch exit path.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.simulate_missing_torch:
        print(OPTIONAL_MESSAGE)
        return

    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError:
        print(OPTIONAL_MESSAGE)
        return

    LATEST_TABLES_DIR.mkdir(parents=True, exist_ok=True)
    LATEST_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    if not FBREF_PLAYER_SEASON_FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"Missing FBref feature table: {FBREF_PLAYER_SEASON_FEATURES_PATH}. "
            "Run python scripts/01d_build_fbref_player_season_features.py first."
        )

    raw = pd.read_csv(FBREF_PLAYER_SEASON_FEATURES_PATH)
    players, feature_matrix, feature_columns = prepare_fbref_clustering_data(
        raw, min_minutes=args.min_minutes, exclude_goalkeepers=True
    )
    feature_groups = get_fbref_feature_groups(feature_columns)
    missing_groups = missing_advanced_feature_groups(feature_columns)
    scaled, _ = scale_fbref_features(feature_matrix)
    x = torch.tensor(scaled, dtype=torch.float32)
    loader = DataLoader(TensorDataset(x), batch_size=args.batch_size, shuffle=True)

    all_results = []
    training_rows = []
    best_payload = None

    for latent_dim in args.latent_dims:
        torch.manual_seed(42)
        model = AutoEncoder(input_dim=scaled.shape[1], latent_dim=latent_dim, nn=nn)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
        history = train_autoencoder(
            model,
            loader,
            optimizer,
            nn=nn,
            epochs=args.epochs,
            patience=args.patience,
        )
        for epoch, loss in enumerate(history, start=1):
            training_rows.append({"latent_dim": latent_dim, "epoch": epoch, "loss": loss})

        with torch.no_grad():
            embeddings = model.encode(x).numpy()

        for method in ["kmeans", "gmm"]:
            for k in args.k_values:
                if k >= len(embeddings):
                    continue
                try:
                    labels = fit_predict_method(embeddings, method, k)
                    metrics = calculate_metrics(embeddings, labels)
                    sizes = pd.Series(labels).value_counts()
                    row = {
                        "latent_dim": latent_dim,
                        "method": method,
                        "k": k,
                        "number_of_rows": len(embeddings),
                        "number_of_features": scaled.shape[1],
                        "final_loss": history[-1],
                        "silhouette_score": metrics["silhouette_score"],
                        "davies_bouldin_score": metrics["davies_bouldin_score"],
                        "calinski_harabasz_score": metrics["calinski_harabasz_score"],
                        "smallest_cluster_size": int(sizes.min()),
                        "largest_cluster_size": int(sizes.max()),
                        "cluster_size_ratio": round(float(sizes.max() / sizes.min()), 3),
                        "status": "ok",
                        "error": "",
                    }
                except Exception as exc:
                    row = {
                        "latent_dim": latent_dim,
                        "method": method,
                        "k": k,
                        "number_of_rows": len(embeddings),
                        "number_of_features": scaled.shape[1],
                        "final_loss": history[-1],
                        "silhouette_score": np.nan,
                        "davies_bouldin_score": np.nan,
                        "calinski_harabasz_score": np.nan,
                        "smallest_cluster_size": np.nan,
                        "largest_cluster_size": np.nan,
                        "cluster_size_ratio": np.nan,
                        "status": "failed",
                        "error": str(exc),
                    }
                    all_results.append(row)
                    continue
                all_results.append(row)
                if best_payload is None or row["silhouette_score"] > best_payload["row"]["silhouette_score"]:
                    best_payload = {"row": row, "labels": labels, "embeddings": embeddings}

    results = pd.DataFrame(all_results)
    results.to_csv(LATEST_TABLES_DIR / "pytorch_autoencoder_clustering_results.csv", index=False)
    pd.DataFrame(training_rows).to_csv(
        LATEST_TABLES_DIR / "pytorch_autoencoder_training_history.csv", index=False
    )

    if best_payload is None:
        raise RuntimeError("No PyTorch autoencoder clustering results were produced.")

    best_players = players.copy()
    best_players["cluster"] = [f"ae_{label}" for label in best_payload["labels"]]
    zscores = calculate_feature_zscores(best_players, feature_matrix, feature_columns)
    summary, _ = summarize_fbref_clusters(best_players, zscores)
    summary.to_csv(LATEST_TABLES_DIR / "pytorch_autoencoder_best_cluster_summary.csv", index=False)

    plot_training_curve(pd.DataFrame(training_rows), LATEST_FIGURES_DIR / "pytorch_autoencoder_training_curve.png")
    plot_latent_pca(best_payload["embeddings"], best_players, LATEST_FIGURES_DIR / "pytorch_autoencoder_latent_pca_scatter.png")

    best = best_payload["row"]
    print("PyTorch autoencoder clustering experiment complete.\n")
    print(f"Rows used: {len(players)}")
    print(f"Feature count: {len(feature_columns)}")
    print("Feature groups represented:")
    for group, columns in feature_groups.items():
        print(f"- {group}: {len(columns)}")
    if missing_groups:
        print(f"Warning: missing advanced feature groups: {', '.join(missing_groups)}")
    print(
        "Best autoencoder setup: "
        f"latent_dim={best['latent_dim']} method={best['method']} k={best['k']} "
        f"silhouette={best['silhouette_score']:.4f}"
    )
    classical_path = LATEST_TABLES_DIR / "fbref_clustering_experiment_results.csv"
    if classical_path.exists():
        classical = pd.read_csv(classical_path)
        classical_best = classical.sort_values("silhouette_score", ascending=False).iloc[0]
        print(
            "Best classical comparison: "
            f"{classical_best['mode']} {classical_best['method']} "
            f"k={int(classical_best['k'])} role_group={classical_best['role_group']} "
            f"silhouette={classical_best['silhouette_score']:.4f}"
        )
        if float(best["silhouette_score"]) > float(classical_best["silhouette_score"]):
            print("Autoencoder improves the top silhouette, but interpretability still needs review.")
        else:
            print("Autoencoder does not improve the top classical silhouette.")
    print(f"Saved: {LATEST_TABLES_DIR / 'pytorch_autoencoder_clustering_results.csv'}")


class AutoEncoder:
    def __init__(self, input_dim: int, latent_dim: int, nn):
        self.model = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, input_dim),
        )
        self.encoder = self.model[:5]

    def parameters(self):
        return self.model.parameters()

    def train(self):
        self.model.train()

    def eval(self):
        self.model.eval()

    def __call__(self, x):
        return self.model(x)

    def encode(self, x):
        self.eval()
        return self.encoder(x)


def train_autoencoder(model, loader, optimizer, nn, epochs: int, patience: int) -> list[float]:
    criterion = nn.MSELoss()
    best_loss = float("inf")
    best_wait = 0
    history = []
    for _ in range(epochs):
        model.train()
        losses = []
        for (batch,) in loader:
            optimizer.zero_grad()
            reconstruction = model(batch)
            loss = criterion(reconstruction, batch)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu().item()))
        epoch_loss = float(np.mean(losses))
        history.append(epoch_loss)
        if epoch_loss < best_loss - 1e-5:
            best_loss = epoch_loss
            best_wait = 0
        else:
            best_wait += 1
        if best_wait >= patience:
            break
    return history


def plot_training_curve(history: pd.DataFrame, path: Path) -> None:
    fig, axis = plt.subplots(figsize=(9, 6))
    for latent_dim, group in history.groupby("latent_dim"):
        axis.plot(group["epoch"], group["loss"], label=f"latent={latent_dim}")
    axis.set_title("PyTorch Autoencoder Training Loss")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("MSE loss")
    axis.grid(True, alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_latent_pca(embeddings: np.ndarray, players: pd.DataFrame, path: Path) -> None:
    coords = PCA(n_components=2, random_state=42).fit_transform(embeddings)
    codes, uniques = pd.factorize(players["cluster"].astype(str))
    fig, axis = plt.subplots(figsize=(10, 7))
    scatter = axis.scatter(coords[:, 0], coords[:, 1], c=codes, cmap="tab20", s=14, alpha=0.75)
    axis.set_title("Autoencoder Latent PCA Scatter")
    axis.set_xlabel("Latent PCA 1")
    axis.set_ylabel("Latent PCA 2")
    handles, _ = scatter.legend_elements(num=min(20, len(uniques)))
    axis.legend(handles, uniques[: len(handles)], title="Cluster", fontsize=6, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
