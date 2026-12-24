# Heart Disease Classification
### Basic Machine Learning Classification Using a Real Dataset

**Jadara University | Faculty of Information Technology**  
**Course:** Data Science and Artificial Intelligence Programming (508360)  
**Course Lecturer:** Dr. Yazan Al-Ajlouni  
**Semester:** First Term, 2026/2027

## Overview

This academic project uses patient clinical measurements to predict whether a patient has heart disease. It implements and compares two classification algorithms:

- K-Nearest Neighbors (KNN)
- Logistic Regression

The project follows a machine learning workflow that includes data loading, exploration, cleaning, visualization, preprocessing, model training, and evaluation.

## Team Members

**Team Name:** TEAM NAME

| Name | Student ID | Tasks |
|---|---|---|
| Raneen | 202220705 | Load dataset; explore and clean data |
| Sara | 202221142 | Visualize data; feature preparation |
| Safa Osama | 202311234 | Train-test split; classification models |
| All members | — | Model comparison and project integration |

## Technologies Used

| Tool / Library | Purpose |
|---|---|
| Python 3.10+ | Programming language |
| pandas | Data loading and cleaning |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| scikit-learn | Preprocessing, classification models, and evaluation metrics |
| VS Code / Google Colab | Development and execution environments |

## Dataset

The dataset is located at `data/heart.csv`.

- **Original records:** 1,025
- **Features:** 13
- **Target column:** 1
- **Target values:** `0` = No disease, `1` = Disease
- **Missing values:** None found

The dataset contains 723 duplicate rows. Removing them leaves 302 records for the machine learning workflow.

## Project Workflow

1. **Load the dataset:** Read the CSV file and inspect its shape, first rows, and column information.
2. **Explore and clean:** Check missing values and remove duplicate records.
3. **Visualize:** Plot the distribution of the target classes.
4. **Prepare features:** Separate the 13 input features (`X`) from the target (`y`).
5. **Split the data:** Use an 80% training set and a 20% testing set, with stratification and `random_state=42`.
6. **Preprocess:** Scale numerical features and one-hot encode categorical features. Fit preprocessing steps on the training data only.
7. **Train models:** Train KNN with `k=5` and Logistic Regression.
8. **Evaluate:** Compare model metrics, confusion matrices, training and testing accuracy, and KNN values from `k=1` to `k=20`.

## Why Data Cleaning Matters

Repeated records may cause the model to learn from duplicated examples rather than representative data. If identical records appear in both the training and testing sets, evaluation results can become overly optimistic. Removing duplicates before splitting helps reduce this risk.

## Encoding and Preprocessing

Machine learning models require numerical input. The target column already contains numeric values (`0` and `1`), so encoding it preserves the existing labels. Categorical input features are converted using one-hot encoding, while numerical features are scaled.

The preprocessing steps are fitted using the training data only, helping prevent information from the test set from leaking into model training.

## Results

### Test Set Performance

| Model | Accuracy | Precision | Recall | F1-score | False Negatives |
|---|---:|---:|---:|---:|---:|
| KNN (`k=5`) | 0.836 | 0.871 | 0.818 | 0.844 | 6 |
| Logistic Regression | 0.836 | 0.848 | 0.848 | 0.848 | 5 |

Training accuracy is **0.884** for both models.

The highest KNN test accuracy observed in the comparison of `k=1` through `k=20` is **0.852**, reached at `k=4, 6, 8, 19, and 20`.

> The KNN values were compared using the test set. Therefore, the highest reported test accuracy is an exploratory result and may be optimistic; the test set should ideally be reserved for final evaluation.

## Conclusion

KNN and Logistic Regression achieved the same test accuracy of 0.836. Logistic Regression had slightly higher recall and one fewer false negative, while KNN had higher precision. The differences are small, and the test set contains only 61 records, so the results do not establish that either model is clearly superior.

## Getting the Project

Clone the repository and move into the project directory:
```
git clone <REPOSITORY_URL>
cd heart_disease_project
```
Replace <REPOSITORY_URL> with the project's Git repository URL.

## Installation and Execution

Open a terminal in the project directory.

### Windows — Command Prompt

```bash
python -m venv venv
venv\\Scripts\\activate.bat
python -m pip install -r requirements.txt
python main.py
```

### Windows — PowerShell

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
```

### macOS / Linux

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

### Google Colab

Upload the project ZIP file to Colab, then run:

```python
!unzip -o Heart_project.zip
%cd Heart_project
!python main.py
```

## Project Structure

```text
Heart_project/
├── data/
│   └── heart.csv
├── outputs/
│   ├── plots/       # Generated charts (PNG)
│   └── results/     # Generated result tables (CSV)
├── main.py          # Runs the complete workflow
├── data_exploration.py
├── visualization.py
├── preprocessing.py
├── models.py
├── evaluation.py
├── requirements.txt
└── README.md
```

## References

- [pandas Documentation](https://pandas.pydata.org/docs/)
- [scikit-learn Documentation](https://scikit-learn.org/stable/)
- [Matplotlib Documentation](https://matplotlib.org/stable/)
- [Seaborn Documentation](https://seaborn.pydata.org/)

## Use of AI Tools

AI tools were used as a learning aid to help explain newly introduced functions and support learning Python concepts. The project code and workflow were reviewed and understood by the team.