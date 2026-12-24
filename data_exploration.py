import pandas as pd


def load_data():
    """Task 1: read the dataset from the data folder."""
    df = pd.read_csv("data/heart.csv")
    return df


def show_basic_info(df):
    """Task 1: display shape, first 5 rows and dataset information."""
    print("Dataset shape:")
    print(df.shape)

    print("\nFirst 5 rows:")
    print(df.head())

    print("\nDataset information:")
    df.info()


def clean_data(df):
    """Task 2: check missing values and remove duplicate rows."""
    print("\nMissing values in each column:")
    print(df.isnull().sum())

    print("\nNumber of duplicate rows:")
    print(df.duplicated().sum())

    clean_df = df.drop_duplicates()

    print("\nShape before removing duplicates:", df.shape)
    print("Shape after removing duplicates:", clean_df.shape)

    print("\nTarget counts after cleaning:")
    print(clean_df["target"].value_counts())

    return clean_df


if __name__ == "__main__":
    heart_data = load_data()
    show_basic_info(heart_data)
    clean_heart_data = clean_data(heart_data)
