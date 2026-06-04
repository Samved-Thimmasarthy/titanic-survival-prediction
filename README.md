# Titanic Survival Prediction

This project predicts passenger survival on the Titanic using supervised machine learning classification models. The workflow includes data cleaning, categorical encoding, feature scaling, train/validation/test splitting, baseline model comparison, hyperparameter tuning, and ROC-AUC evaluation.

## Project Structure

```text
titanic-survival-prediction/
  data/
    survival.csv
  notebooks/
    titanic_survival_prediction.ipynb
  reports/
    Titanic Final Report.docx
    Titanic_Survival_Prediction_PPT.pptx
  README.md
  requirements.txt
  .gitignore
```

## Dataset

The dataset contains 891 Titanic passenger records with features such as passenger class, sex, age, fare, siblings/spouses aboard, parents/children aboard, embarkation port, and survival status.

## Methods

- Cleaned missing values in `Age` and `Embarked`
- Dropped high-cardinality or high-missing columns such as `PassengerId`, `Name`, `Ticket`, and `Cabin`
- Encoded categorical variables
- Standardized numeric features
- Compared KNN, Decision Tree, Naive Bayes, Logistic Regression, SVM, and Linear Regression converted to a classifier
- Tuned selected models using grid search
- Evaluated models using accuracy, precision, recall, F1 score, and ROC-AUC

## Results

The best validation accuracy after tuning was achieved by the Decision Tree model at approximately 84.8%. On the test set, KNN reached the strongest ROC-AUC among tuned models at approximately 0.831, while Logistic Regression reached a similar test ROC-AUC of approximately 0.833.

## How to Run

Install the required packages:

```bash
pip install -r requirements.txt
```

Open and run the notebook:

```bash
jupyter notebook notebooks/titanic_survival_prediction.ipynb
```

