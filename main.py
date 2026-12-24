import os
from data_exploration import clean_data, load_data, show_basic_info
from evaluation import (
    create_metrics_table,
    evaluate_knn_values,
    plot_accuracy,
    plot_all_metrics,
    plot_confusion_matrices,
    plot_train_test_accuracy,
)
from models import show_accuracy, train_models
from preprocessing import split_features_target, split_train_test, transform_features
from visualization import plot_target_distribution


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs("outputs/plots", exist_ok=True)
    os.makedirs("outputs/results", exist_ok=True)

    df = load_data()
    show_basic_info(df)
    df = clean_data(df)
    plot_target_distribution(df)

    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = split_train_test(X, y)
    X_train_ready, X_test_ready = transform_features(X_train, X_test)

    models = train_models(X_train_ready, y_train)
    show_accuracy(models, X_test_ready, y_test)

    table = create_metrics_table(models, X_test_ready, y_test)
    print(table.to_string(index=False))
    table.to_csv("outputs/results/metrics.csv", index=False)

    plot_accuracy(table)
    plot_all_metrics(table)
    plot_confusion_matrices(models, X_test_ready, y_test)
    plot_train_test_accuracy(models, X_train_ready, y_train, X_test_ready, y_test)
    evaluate_knn_values(X_train_ready, y_train, X_test_ready, y_test)

    print("Done. Check the outputs folder.")


if __name__ == "__main__":
    main()