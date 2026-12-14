import pandas as pd
import joblib
import mlflow
import mlflow.sklearn

from pathlib import Path

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    make_scorer
)


# 1. Define project directories
BASE_DIR = Path(__file__).resolve().parents[1]

DATASET_PATH = BASE_DIR / "data" / "processed" / "cleaned_sms.csv"

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "spam_classifier.pkl"


# 2. Load dataset
df = pd.read_csv(DATASET_PATH)

X = df["message"]
y = df["label"]


# 3. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# 4. Create ML pipeline
pipeline = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", MultinomialNB())
])


# 5. Define hyperparameter grid
param_grid = {
    "classifier__alpha": [0.01, 0.1, 0.3, 0.5, 1.0, 2.0]
}

spam_f1 = make_scorer(f1_score, pos_label="spam")


# 6. Configure MLflow
mlflow.set_tracking_uri(
    f"sqlite:///{(BASE_DIR / 'mlflow.db').as_posix()}"
)

mlflow.set_experiment("SMS Spam Detection")


# 7. Train and track experiment
with mlflow.start_run(run_name="Naive_Bayes_Tuned"):

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring=spam_f1,
        cv=5,
        n_jobs=-1
    )

    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_


    # 8. Evaluate model
    y_pred = best_model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, pos_label="spam"
    )

    recall = recall_score(
        y_test, y_pred, pos_label="spam"
    )

    f1 = f1_score(
        y_test, y_pred, pos_label="spam"
    )


    # 9. Log parameters
    mlflow.log_param("algorithm", "MultinomialNB")

    mlflow.log_param(
        "best_alpha",
        grid_search.best_params_["classifier__alpha"]
    )

    mlflow.log_param("cv_folds", 5)

    mlflow.log_param("test_size", 0.20)


    # 10. Log metrics
    mlflow.log_metric("accuracy", accuracy)

    mlflow.log_metric("spam_precision", precision)

    mlflow.log_metric("spam_recall", recall)

    mlflow.log_metric("spam_f1_score", f1)

    mlflow.log_metric(
        "best_cv_f1_score",
        grid_search.best_score_
    )


    # 11. Save trained model
    joblib.dump(best_model, MODEL_PATH)

    # Log model as an MLflow artifact
    mlflow.sklearn.log_model(
        sk_model=best_model,
        name="spam_classifier"
    )


    # 12. Display results
    print("\nBest Parameters:")
    print(grid_search.best_params_)

    print("\nBest Cross-Validation F1 Score:")
    print(grid_search.best_score_)

    print("\nFinal Model Performance:")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    print("\nModel saved successfully!")
    print(f"Model location: {MODEL_PATH}")

    print("\nMLflow experiment tracking completed!")