import os

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.neighbors import KNeighborsClassifier

from data_exploration import load_data
from models import train_models
from preprocessing import split_features_target, split_train_test, transform_features


def create_metrics_table(models, X_test, y_test):
    rows = []

    for name, model in models.items():
        predictions = model.predict(X_test)
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions),
            "Recall": recall_score(y_test, predictions),
            "F1-score": f1_score(y_test, predictions),
        })

    return pd.DataFrame(rows).round(3)


def plot_accuracy(table):
    ax = table.plot.bar(x="Model", y="Accuracy", legend=False, rot=0, figsize=(6, 4))
    ax.bar_label(ax.containers[0])
    ax.set_ylim(0, 1)
    ax.set_title("Accuracy Comparison")
    ax.set_ylabel("Accuracy")
    plt.tight_layout()
    plt.savefig("outputs/plots/accuracy_comparison.png")
    plt.close()


def plot_all_metrics(table):
    ax = table.set_index("Model").T.plot.bar(rot=0, figsize=(9, 5))
    for bars in ax.containers:
        ax.bar_label(bars, fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.set_title("Model Metrics Comparison")
    ax.set_ylabel("Score")
    plt.tight_layout()
    plt.savefig("outputs/plots/metrics_comparison.png")
    plt.close()


def plot_confusion_matrices(models, X_test, y_test):
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))

    for ax, (name, model) in zip(axes, models.items()):
        ConfusionMatrixDisplay.from_estimator(
            model,
            X_test,
            y_test,
            display_labels=["No disease", "Disease"],
            colorbar=False,
            ax=ax,
        )
        ax.set_title(name)

    plt.tight_layout()
    plt.savefig("outputs/plots/confusion_matrices.png")
    plt.close()


def plot_train_test_accuracy(models, X_train, y_train, X_test, y_test):
    rows = []

    for name, model in models.items():
        rows.append({
            "Model": name,
            "Training": accuracy_score(y_train, model.predict(X_train)),
            "Testing": accuracy_score(y_test, model.predict(X_test)),
        })

    table = pd.DataFrame(rows).round(3)
    print(table.to_string(index=False))
    table.to_csv("outputs/results/train_test_accuracy.csv", index=False)

    ax = table.plot.bar(x="Model", rot=0, figsize=(7, 5))
    for bars in ax.containers:
        ax.bar_label(bars)
    ax.set_ylim(0, 1.15)
    ax.set_title("Training vs Testing Accuracy")
    ax.set_ylabel("Accuracy")
    plt.tight_layout()
    plt.savefig("outputs/plots/train_test_accuracy.png")
    plt.close()


def evaluate_knn_values(X_train, y_train, X_test, y_test):
    rows = []

    for k in range(1, 21):
        model = KNeighborsClassifier(n_neighbors=k)
        model.fit(X_train, y_train)
        accuracy = accuracy_score(y_test, model.predict(X_test))
        rows.append({"k": k, "Accuracy": accuracy})

    table = pd.DataFrame(rows).round(3)
    table.to_csv("outputs/results/knn_k_values.csv", index=False)

    best_accuracy = table["Accuracy"].max()
    best_k_values = table[table["Accuracy"] == best_accuracy]["k"].tolist()

    print(table.to_string(index=False))
    print("Best accuracy:", best_accuracy)
    print("Best k:", best_k_values)

    plt.figure(figsize=(8, 5))
    plt.plot(table["k"], table["Accuracy"], marker="o")
    plt.xticks(range(1, 21))
    plt.title("KNN Testing Accuracy for k = 1 to 20")
    plt.xlabel("k (number of neighbors)")
    plt.ylabel("Accuracy")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("outputs/plots/knn_accuracy.png")
    plt.close()


if __name__ == "__main__":
    heart_data = load_data().drop_duplicates()
    X, y = split_features_target(heart_data)
    X_train, X_test, y_train, y_test = split_train_test(X, y)
    X_train_ready, X_test_ready = transform_features(X_train, X_test)
    trained_models = train_models(X_train_ready, y_train)

    metrics_table = create_metrics_table(trained_models, X_test_ready, y_test)
    print(metrics_table.to_string(index=False))

    os.makedirs("outputs/results", exist_ok=True)
    metrics_table.to_csv("outputs/results/metrics.csv", index=False)

    os.makedirs("outputs/plots", exist_ok=True)
    plot_accuracy(metrics_table)
    plot_all_metrics(metrics_table)
    plot_confusion_matrices(trained_models, X_test_ready, y_test)
    plot_train_test_accuracy(
        trained_models, X_train_ready, y_train, X_test_ready, y_test
    )
    evaluate_knn_values(X_train_ready, y_train, X_test_ready, y_test)
    print("Plots saved in outputs/plots")