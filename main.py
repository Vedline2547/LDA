import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
df = pd.read_csv(r'C:\Users\HP\Desktop\ML\WA_Fn-UseC_-Telco-Customer-Churn.csv')
print(df.head())
# Converting TotalCharges to numerical
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'],errors='coerce')
df.dropna(how='any',inplace=True)
df.drop(['customerID'],axis='columns',inplace=True)
df = pd.get_dummies(df,drop_first=True)
print(df.head())
# Considering 'y = Churn' and other columns - X
X = df.drop(['Churn_Yes'],axis=1)
y = df['Churn_Yes']
# Split into training and testing datasets
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.3,random_state=42)
# Scaling the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
# Applying LDA
lda = LinearDiscriminantAnalysis()
X_train_lda = lda.fit_transform(X_train_scaled,y_train)
X_test_lda = lda.transform(X_test_scaled)
# Explained variance
explained_variance = lda.explained_variance_ratio_
print("Explained variance:", explained_variance)
print("Total explained variance:", explained_variance.sum())
# Training the Logistic regression model on training set
model_lda = LogisticRegression()
model_lda.fit(X_train_lda,y_train)
y_pred_lda = model_lda.predict(X_test_lda)
accuracy_lda = accuracy_score(y_test,y_pred_lda)
print("Accuracy of LDA is: ",accuracy_lda)