# Heart Disease Classification

Classifies patients as "Disease" or "No disease" using KNN and Logistic Regression.

## Setup (Python 3.10 or newer)

Windows (Command Prompt):

    python -m venv venv
    venv\Scripts\activate.bat
    python -m pip install -r requirements.txt
    python main.py

macOS / Linux:

    python3 -m venv venv
    source venv/bin/activate
    python -m pip install -r requirements.txt
    python main.py

The dataset must be in `data/heart.csv`. Plots and tables are saved in `outputs/`.

## Data cleaning

No missing values. 723 of 1025 rows were exact duplicates and were removed before
splitting, leaving 302 rows (241 training, 61 testing).

## Results (test set)

| Model               | Accuracy | Precision | Recall | F1-score | False Negatives |
|---------------------|----------|-----------|--------|----------|-----------------|
| KNN (k=5)           | 0.836    | 0.871     | 0.818  | 0.844    | 6               |
| Logistic Regression | 0.836    | 0.848     | 0.848  | 0.848    | 5               |

Training accuracy is 0.884 for both models, so there is no large overfitting.
For k = 1 to 20, the highest KNN test accuracy is 0.852 (k = 4, 6, 8, 19, 20).

## Conclusion

Both models have the same accuracy. We prefer Logistic Regression because it has
slightly higher recall and one fewer False Negative, which matters when screening
for disease. KNN has higher precision. The difference is very small and the test
set has only 61 patients, so it does not show that one model is clearly superior.