# 🎯 LDA Customer Churn Prediction

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![Pandas](https://img.shields.io/badge/Pandas-Data%20Analysis-purple?logo=pandas)
![NumPy](https://img.shields.io/badge/NumPy-Numerical%20Computing-blue?logo=numpy)
![Scikit--Learn](https://img.shields.io/badge/Scikit--Learn-Machine%20Learning-orange?logo=scikit-learn)
![Status](https://img.shields.io/badge/Status-Completed-success)

## 📌 Project Overview

This project demonstrates the use of **Linear Discriminant Analysis (LDA)** as a supervised dimensionality reduction technique for a **customer churn prediction** problem.

The project uses the **Telco Customer Churn dataset**, performs data preprocessing and feature scaling, applies LDA to reduce the feature space, and then uses **Logistic Regression** to predict whether a customer will churn.

The project also examines the **explained variance ratio** provided by LDA.

---

## 🎯 Objectives

* Clean and preprocess the Telco Customer Churn dataset.
* Convert categorical variables into numerical features.
* Split the data into training and testing sets.
* Standardize the features using `StandardScaler`.
* Apply **Linear Discriminant Analysis** for dimensionality reduction.
* Analyze the explained variance of the discriminant component.
* Train a Logistic Regression model.
* Evaluate the model using accuracy.

---

## 🗂️ Dataset

This project uses the **Telco Customer Churn** dataset.

The dataset contains information about telecommunications customers, including:

* Customer demographics
* Phone services
* Internet services
* Contract details
* Payment methods
* Monthly charges
* Total charges
* Customer tenure
* Churn status

### Target Variable

```text
Churn_Yes
```

Where:

* `1` → Customer churned
* `0` → Customer did not churn

---

## 🛠️ Technologies Used

* **Python**
* **Pandas** – Data manipulation and preprocessing
* **NumPy** – Numerical operations
* **Matplotlib** – Visualization
* **Scikit-learn** – Machine learning

### Scikit-learn Components

* `train_test_split`
* `StandardScaler`
* `LinearDiscriminantAnalysis`
* `LogisticRegression`
* `accuracy_score`

---

## 🔄 Machine Learning Workflow

```text
                 Telco Dataset
                      │
                      ▼
               Data Cleaning
                      │
                      ▼
          Convert TotalCharges
              to Numeric
                      │
                      ▼
           Remove Missing Values
                      │
                      ▼
            Remove customerID
                      │
                      ▼
             One-Hot Encoding
                      │
                      ▼
              Train/Test Split
                      │
                      ▼
             Feature Scaling
            (StandardScaler)
                      │
                      ▼
                     LDA
                      │
                      ▼
       Discriminant Component(s)
                      │
                      ▼
            Logistic Regression
                      │
                      ▼
                 Prediction
                      │
                      ▼
                  Accuracy
```

---

## 🧹 Data Preprocessing

### 1. Load the Dataset

The dataset is loaded using Pandas:

```python
df = pd.read_csv(
    r'C:\Users\HP\Desktop\ML\WA_Fn-UseC_-Telco-Customer-Churn.csv'
)
```

### 2. Convert `TotalCharges`

The `TotalCharges` column is converted to numerical format:

```python
df['TotalCharges'] = pd.to_numeric(
    df['TotalCharges'],
    errors='coerce'
)
```

Invalid values are converted to `NaN`.

The missing values are then removed:

```python
df.dropna(how='any', inplace=True)
```

### 3. Remove `customerID`

The customer ID is removed because it is an identifier rather than a useful predictive feature:

```python
df.drop(['customerID'], axis='columns', inplace=True)
```

### 4. One-Hot Encoding

Categorical variables are converted into numerical variables:

```python
df = pd.get_dummies(df, drop_first=True)
```

---

## 🎯 Feature and Target Selection

The features and target variable are separated:

```python
X = df.drop(['Churn_Yes'], axis=1)
y = df['Churn_Yes']
```

* `X` → Input features
* `y` → Target variable

---

## ✂️ Train/Test Split

The dataset is divided into training and testing sets:

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42
)
```

The split consists of:

* **70% training data**
* **30% testing data**

---

## ⚖️ Feature Scaling

Before applying LDA, the features are standardized:

```python
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

Scaling ensures that features with larger numerical ranges do not disproportionately influence the model.

The scaler is fitted only on the training data and then applied to the test data to avoid **data leakage**.

---

## 📉 Linear Discriminant Analysis

LDA is applied to the standardized features:

```python
lda = LinearDiscriminantAnalysis()

X_train_lda = lda.fit_transform(
    X_train_scaled,
    y_train
)

X_test_lda = lda.transform(
    X_test_scaled
)
```

Unlike PCA, LDA is a **supervised dimensionality reduction technique** because it uses the target variable during the transformation.

### LDA vs PCA

| PCA                                   | LDA                                                    |
| ------------------------------------- | ------------------------------------------------------ |
| Unsupervised                          | Supervised                                             |
| Does not use target labels            | Uses target labels                                     |
| Maximizes variance                    | Maximizes class separation                             |
| Useful for dimensionality reduction   | Useful for dimensionality reduction and classification |
| Components depend on feature variance | Components depend on class separation                  |

---

## 📊 Explained Variance

The explained variance ratio is obtained using:

```python
explained_variance = lda.explained_variance_ratio_

print("Explained variance:", explained_variance)
print(
    "Total explained variance:",
    explained_variance.sum()
)
```

For LDA, the explained variance ratio indicates how much of the discriminative information between classes is captured by each linear discriminant.

### Important

The number of LDA components is limited by:

```text
Number of classes - 1
```

Since this project has two classes:

```text
2 - 1 = 1
```

the Telco churn dataset produces **one discriminant component**.

---

## 🤖 Logistic Regression

After dimensionality reduction, Logistic Regression is trained using the LDA-transformed features:

```python
model_lda = LogisticRegression(
    max_iter=1000
)

model_lda.fit(
    X_train_lda,
    y_train
)
```

Predictions are generated using:

```python
y_pred_lda = model_lda.predict(
    X_test_lda
)
```

---

## 📈 Model Evaluation

The model is evaluated using classification accuracy:

```python
accuracy_lda = accuracy_score(
    y_test,
    y_pred_lda
)

print(
    "Accuracy of LDA:",
    accuracy_lda
)
```

### Example Output

```text
Explained variance: [0.XX]
Total explained variance: 0.XX
Accuracy of LDA: 0.XX
```

The exact accuracy depends on the dataset version and execution environment.

---

## 🧠 Key Concepts Learned

### Linear Discriminant Analysis

LDA finds linear combinations of features that maximize the separation between different classes.

In this project, LDA attempts to find the feature representation that best separates:

```text
Customer Churned
        vs
Customer Did Not Churn
```

### Supervised Dimensionality Reduction

Unlike PCA, LDA uses the target labels while learning the transformation.

This makes LDA particularly useful when dimensionality reduction is being performed for a classification task.

### Standardization

Standardization places features on a comparable scale before LDA:

```python
StandardScaler()
```

This helps prevent features with large numerical ranges from dominating the transformation.

---

## 📁 Project Structure

```text
LDA-Customer-Churn/
│
├── LDA_Customer_Churn.py
├── WA_Fn-UseC_-Telco-Customer-Churn.csv
└── README.md
```

---

## 🚀 How to Run

### 1. Clone the repository

```bash
git clone https://github.com/Vedline2547/LDA.git
```

### 2. Navigate to the project

```bash
cd LDA
```

### 3. Install dependencies

```bash
pip install pandas numpy matplotlib scikit-learn
```

### 4. Run the script

```bash
python main.py
```

---

## 🔮 Future Improvements

* Compare **LDA + Logistic Regression** with Logistic Regression without dimensionality reduction.
* Compare LDA performance against PCA.
* Add a confusion matrix.
* Calculate precision, recall, and F1-score.
* Visualize the LDA component.
* Experiment with other classification algorithms.
* Perform cross-validation.
* Compare different feature preprocessing strategies.

---

## 📚 What I Learned

Through this project, I practiced:

* Data cleaning with Pandas
* Handling missing values
* Numerical data conversion
* One-hot encoding
* Train/test splitting
* Feature standardization
* Supervised dimensionality reduction
* Linear Discriminant Analysis
* Explained variance analysis
* Logistic Regression
* Classification evaluation

---

## 👨‍💻 Author

**Vedline Ochieng**

**Civil Engineering Student • Machine Learning Enthusiast • Python Developer • Future AI Engineer**

> Exploring the intersection of **Civil Engineering, Machine Learning, and Artificial Intelligence** to build smarter engineering solutions.

---

## ⭐ Support

If you found this project useful, consider giving the repository a **⭐ star** and exploring the other machine learning projects in my portfolio.
