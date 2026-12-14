# SMS Spam Detection using Machine Learning

## 1. Project Overview

An end-to-end Machine Learning project that classifies SMS messages as **Spam** or **Ham (Legitimate)** using Natural Language Processing (NLP).

The project uses TF-IDF for text feature extraction and Multinomial Naive Bayes for classification. It also includes hyperparameter tuning, MLflow experiment tracking, a prediction script, and an interactive Streamlit application.

## 2. Business Problem

Spam messages can expose users to fraudulent links, scams, and unwanted advertisements.

This project aims to automatically identify spam messages and help users distinguish legitimate messages from potentially harmful ones.

## 3. Dataset

- Source: UCI SMS Spam Collection
- Original records: 5,572
- Columns: `label`, `message`
- Classes: Ham and Spam

## 4. Data Cleaning and EDA

- Removed 403 duplicate records.
- Final dataset: 5,169 messages.
- Checked missing values and data types.
- Analyzed message length and word frequencies.
- Identified class imbalance.

Final class distribution:

| Label | Records | Percentage |
| ----- | ------: | ---------: |
| Ham   |   4,516 |     87.37% |
| Spam  |     653 |     12.63% |

## 5. Model Development

### Baseline Model

Used DummyClassifier with the most frequent class strategy.

Baseline accuracy: 87.33%.

The baseline predicted every message as Ham, demonstrating why accuracy alone is insufficient for an imbalanced dataset.

### Final Model

- Feature extraction: TF-IDF Vectorizer
- Classification algorithm: Multinomial Naive Bayes
- Hyperparameter tuning: GridSearchCV
- Cross-validation: 5-fold
- Best alpha: 0.01
- Optimization metric: Spam-class F1 score

## 6. Model Evaluation

Final test results:

| Metric                   |  Score |
| ------------------------ | -----: |
| Accuracy                 | 98.07% |
| Spam Precision           | 95.87% |
| Spam Recall              | 88.55% |
| Spam F1 Score            | 92.06% |
| Best Cross-Validation F1 | 93.44% |

The model achieves strong spam detection performance while maintaining high precision.

## 7. MLflow Experiment Tracking

MLflow is used to track:

- Model parameters
- Hyperparameter tuning results
- Evaluation metrics
- Model artifacts
- Experiment runs

The tracking database uses SQLite.

## 8. Streamlit Application

The project includes an interactive Streamlit application.

Features:

- Enter an SMS message.
- Predict whether it is Spam or Ham.
- Display prediction confidence.
- Test sample messages.

## 9. Project Structure

```text
sms-spam-detection/
│
├── app/
│   └── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   └── spam_classifier.pkl
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_eda.ipynb
│   └── 03_model_training.ipynb
│
├── src/
│   ├── download_data.py
│   ├── preprocessing.py
│   ├── train.py
│   └── predict.py
│
├── reports/
├── .gitignore
├── README.md
└── requirements.txt
```

## 10. Installation and Execution

Clone the repository:

```bash
git clone https://github.com/Harikrishna1408-nxtwave/sms-spam-detection.git
cd sms-spam-detection
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run app/app.py
```

Train the model:

```bash
python src/train.py
```

Run prediction:

```bash
python src/predict.py
```

## 11. Limitations and Future Improvements

- Improve recall to identify more spam messages.
- Explore additional classification algorithms.
- Evaluate performance on newer SMS datasets.
- Deploy the application online.
- Add automated model monitoring.

## 12. My Contribution

- Collected and explored the dataset.
- Performed data cleaning and exploratory analysis.
- Built a baseline classification model.
- Developed a TF-IDF and Multinomial Naive Bayes pipeline.
- Tuned hyperparameters using GridSearchCV.
- Evaluated the model using classification metrics.
- Integrated MLflow for experiment tracking.
- Developed a Streamlit application for interactive predictions.

## 13. Technologies Used

Python | Pandas | NumPy | Scikit-learn | NLP | TF-IDF | Multinomial Naive Bayes | MLflow | SQLite | Streamlit | Joblib | Git | GitHub
