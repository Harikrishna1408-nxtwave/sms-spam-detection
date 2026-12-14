# 📩 SMS Spam Detection Using Machine Learning

A Machine Learning project that classifies SMS messages as **Spam** or **Ham (Legitimate)** using Natural Language Processing (NLP) and Multinomial Naive Bayes.

The project includes data preprocessing, exploratory data analysis, model training, hyperparameter tuning, model evaluation, and an interactive Streamlit web application.

## 🚀 Project Overview

Spam messages are unwanted messages that may contain fraudulent links, promotional offers, or misleading information.

The objective of this project is to build a machine learning classification system that automatically identifies spam messages and distinguishes them from legitimate messages.

### Business Value

- Helps identify unwanted and potentially misleading messages.
- Reduces the effort required to manually filter SMS messages.
- Demonstrates how machine learning can solve a real-world text classification problem.

## 🛠️ Technologies Used

| Technology              | Purpose                   |
| ----------------------- | ------------------------- |
| Python                  | Programming language      |
| Pandas                  | Data manipulation         |
| NumPy                   | Numerical operations      |
| Matplotlib              | Data visualization        |
| Seaborn                 | Statistical visualization |
| Scikit-learn            | Machine learning          |
| TF-IDF                  | Text feature extraction   |
| Multinomial Naive Bayes | Classification algorithm  |
| Joblib                  | Model serialization       |
| Streamlit               | Web application           |
| Git & GitHub            | Version control           |

## 📊 Dataset

**Dataset:** SMS Spam Collection Dataset

**Source:** UCI Machine Learning Repository

The dataset contains 5,572 SMS messages with two categories:

- `ham` – Legitimate messages.
- `spam` – Unwanted messages.

Dataset columns:

| Column  | Description         |
| ------- | ------------------- |
| label   | Message category    |
| message | SMS message content |

[UCI SMS Spam Collection Dataset](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)

## 🧹 Data Preprocessing

The following preprocessing steps were performed:

1. Loaded the SMS dataset using Pandas.
2. Checked missing values.
3. Identified duplicate records.
4. Removed 403 duplicate records.
5. Saved the cleaned dataset for further analysis.

### Dataset Cleaning Results

| Description               | Records |
| ------------------------- | ------: |
| Original dataset          |   5,572 |
| Duplicate records removed |     403 |
| Final cleaned dataset     |   5,169 |

### Class Distribution

| Category | Records | Percentage |
| -------- | ------: | ---------: |
| Ham      |   4,516 |     87.37% |
| Spam     |     653 |     12.63% |

## 📈 Exploratory Data Analysis

Exploratory Data Analysis was performed to understand the dataset.

Key findings:

- The dataset contains more legitimate messages than spam messages.
- Spam messages are generally longer than legitimate messages.
- Ham messages have an average length of approximately 71 characters.
- Spam messages have an average length of approximately 138 characters.
- Common words were analyzed separately for spam and ham messages.

Visualizations included:

- Message length distribution.
- Spam and ham class distribution.
- Most frequent words in spam messages.
- Most frequent words in ham messages.

## 🤖 Model Development

### 1. Train-Test Split

The cleaned dataset was divided into:

- Training data: 80%
- Testing data: 20%

Stratified sampling was used to maintain the class distribution in both datasets.

### 2. Baseline Model

A Dummy Classifier with the `most_frequent` strategy was used as the baseline.

| Metric   | Baseline Result |
| -------- | --------------: |
| Accuracy |          87.33% |

The baseline predicted every message as ham. Although its accuracy appeared reasonable, it failed to identify spam messages.

### 3. Final Machine Learning Model

The final model uses:

**TF-IDF + Multinomial Naive Bayes**

- TF-IDF converts text messages into numerical features.
- Multinomial Naive Bayes classifies messages into spam or ham.
- A Scikit-learn Pipeline combines both steps.

### 4. Hyperparameter Tuning

GridSearchCV with 5-fold cross-validation was used to identify the best smoothing parameter.

Best parameter:

`alpha = 0.01`

The model was selected using the spam-class F1-score.

## 📊 Model Evaluation

The final model was evaluated using the held-out test dataset.

| Metric         | Result |
| -------------- | -----: |
| Accuracy       | 98.07% |
| Spam Precision |    96% |
| Spam Recall    |    89% |
| Spam F1-score  |    92% |

### Model Performance

The final model significantly outperformed the baseline.

- Accuracy improved from 87.33% to 98.07%.
- The model identifies approximately 89% of spam messages in the test dataset.
- Spam precision of approximately 96% indicates that most messages predicted as spam were actually spam.

## ⚙️ Application Features

The project includes an interactive Streamlit application.

Features:

- Enter an SMS message.
- Predict whether the message is spam or legitimate.
- Display the prediction result.
- Show the model's estimated confidence score.
- Try example SMS messages.

## 📂 Project Structure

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
├── reports/
│
├── src/
│   ├── download_data.py
│   ├── preprocessing.py
│   ├── train.py
│   └── predict.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

## 💻 Installation and Setup

### Step 1: Clone the repository

```bash
git clone https://github.com/Harikrishna1408-nxtwave/sms-spam-detection.git
```

### Step 2: Navigate to the project directory

```bash
cd sms-spam-detection
```

### Step 3: Create a virtual environment

```bash
python -m venv .venv
```

### Step 4: Activate the virtual environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 5: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Download and prepare the dataset

Run the project's dataset download and preprocessing scripts as configured in the source files.

The trained model file is available in the `models/` directory.

### Step 7: Run the Streamlit application

```bash
python -m streamlit run app/app.py
```

The application will open in your browser.

## 🔍 Example Predictions

| SMS Message                                      | Expected Prediction |
| ------------------------------------------------ | ------------------- |
| Hey, are you coming to college tomorrow?         | Ham                 |
| Congratulations! You won a free prize. Call now! | Spam                |
| Are we meeting at 5 PM today?                    | Ham                 |

## ⚠️ Limitations

- The dataset contains older SMS messages and may not represent all modern spam patterns.
- The model may incorrectly classify unusual or previously unseen messages.
- Model confidence is an estimated probability, not a guarantee of correctness.
- Further improvements could include testing additional classification algorithms and larger datasets.

## 🔮 Future Improvements

- Experiment with Logistic Regression and Support Vector Machines.
- Add more comprehensive text preprocessing.
- Track experiments using MLflow.
- Deploy the application to a cloud platform.
- Improve performance on previously unseen spam messages.

## 👨‍💻 My Contributions

I worked on the complete machine learning workflow:

- Dataset collection and understanding.
- Data cleaning and preprocessing.
- Exploratory Data Analysis.
- Baseline model development.
- TF-IDF feature extraction.
- Multinomial Naive Bayes model development.
- Hyperparameter tuning using GridSearchCV.
- Model evaluation.
- Model saving and prediction functionality.
- Streamlit application development.
- Git and GitHub version control.

## 📌 Project Links

**GitHub Repository:**

https://github.com/Harikrishna1408-nxtwave/sms-spam-detection

---

_Developed as a Machine Learning portfolio project._
