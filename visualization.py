import os

import matplotlib.pyplot as plt
import seaborn as sns

from data_exploration import load_data


def plot_target_distribution(df):
    os.makedirs("outputs/plots", exist_ok=True)

    plt.figure(figsize=(6, 4))
    ax = sns.countplot(data=df, x="target", order=[0, 1])
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["No disease", "Disease"])
    ax.bar_label(ax.containers[0])

    plt.title("Distribution of Heart Disease")
    plt.xlabel("Patient status")
    plt.ylabel("Number of patients")
    plt.tight_layout()
    plt.savefig("outputs/plots/target_distribution.png")
    plt.close()

    print("Saved: outputs/plots/target_distribution.png")


if __name__ == "__main__":
    heart_data = load_data().drop_duplicates()
    plot_target_distribution(heart_data)