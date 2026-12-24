from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from data_exploration import load_data


def split_features_target(df):
    X = df.drop(columns=["target"])

    encoder = LabelEncoder()
    y = encoder.fit_transform(df["target"])

    return X, y


def split_train_test(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    return X_train, X_test, y_train, y_test


def transform_features(X_train, X_test):
    number_columns = ["age", "trestbps", "chol", "thalach", "oldpeak"]
    category_columns = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]

    preprocessor = ColumnTransformer([
        ("numbers", StandardScaler(), number_columns),
        ("categories", OneHotEncoder(handle_unknown="ignore"), category_columns),
    ])

    X_train_ready = preprocessor.fit_transform(X_train)
    X_test_ready = preprocessor.transform(X_test)

    return X_train_ready, X_test_ready


if __name__ == "__main__":
    heart_data = load_data().drop_duplicates()
    X, y = split_features_target(heart_data)
    X_train, X_test, y_train, y_test = split_train_test(X, y)
    X_train_ready, X_test_ready = transform_features(X_train, X_test)

    print("Training set:", X_train.shape)
    print("Testing set:", X_test.shape)
    print("Training set after transform:", X_train_ready.shape)
    print("Testing set after transform:", X_test_ready.shape)
    print("Disease cases in training:", y_train.sum(), "of", len(y_train))
    print("Disease cases in testing:", y_test.sum(), "of", len(y_test))