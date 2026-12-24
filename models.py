from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier

from data_exploration import load_data
from preprocessing import split_features_target, split_train_test, transform_features


def train_models(X_train, y_train):
    models = {
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "Logistic Regression": LogisticRegression(max_iter=1000),
    }

    for model in models.values():
        model.fit(X_train, y_train)

    return models


def show_accuracy(models, X_test, y_test):
    for name, model in models.items():
        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        print(name, "accuracy:", round(accuracy, 3))


if __name__ == "__main__":
    heart_data = load_data().drop_duplicates()
    X, y = split_features_target(heart_data)
    X_train, X_test, y_train, y_test = split_train_test(X, y)
    X_train_ready, X_test_ready = transform_features(X_train, X_test)

    trained_models = train_models(X_train_ready, y_train)
    show_accuracy(trained_models, X_test_ready, y_test)