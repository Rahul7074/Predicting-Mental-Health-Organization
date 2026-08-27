"""
Additional Basic Machine Learning Models Module
Includes: Naive Bayes, Support Vector Machine (SVC), and Baseline Dummy Classifier
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report


def run_basic_ml_suite():
    print("==================================================")
    print("      ADDITIONAL BASIC ML MODELS EVALUATION       ")
    print("==================================================")

    df = pd.read_csv('Mental_Health.csv')
    if 'TIMESTAMP' in df.columns:
        df = df.drop(columns=['TIMESTAMP'])

    df['TREATMENT_TARGET'] = df['TREATMENT'].map({'Yes': 1, 'No': 0})
    df = df.drop(columns=['TREATMENT'])

    for col in df.select_dtypes(include=['object']).columns:
        df[col] = LabelEncoder().fit_transform(df[col])

    X = df.drop(columns=['TREATMENT_TARGET'])
    y = df['TREATMENT_TARGET']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # 1. Dummy Baseline Classifier (Most Frequent Class)
    dummy_model = DummyClassifier(strategy='most_frequent')
    dummy_model.fit(X_train_s, y_train)
    y_pred_dummy = dummy_model.predict(X_test_s)
    print(f"\n1. Dummy Baseline Classifier Accuracy: {accuracy_score(y_test, y_pred_dummy):.4f}")

    # 2. Naive Bayes Classifier
    nb_model = GaussianNB()
    nb_model.fit(X_train_s, y_train)
    y_pred_nb = nb_model.predict(X_test_s)
    y_proba_nb = nb_model.predict_proba(X_test_s)[:, 1]
    print(f"\n2. Naive Bayes Accuracy: {accuracy_score(y_test, y_pred_nb):.4f}")
    print(f"   Naive Bayes F1 Score: {f1_score(y_test, y_pred_nb, zero_division=0):.4f}")

    # 3. Support Vector Machine (SVC)
    svc_model = SVC(kernel='rbf', probability=True, random_state=42)
    svc_model.fit(X_train_s, y_train)
    y_pred_svc = svc_model.predict(X_test_s)
    y_proba_svc = svc_model.predict_proba(X_test_s)[:, 1]
    print(f"\n3. Support Vector Machine (SVC) Accuracy: {accuracy_score(y_test, y_pred_svc):.4f}")
    print(f"   Support Vector Machine (SVC) F1 Score: {f1_score(y_test, y_pred_svc, zero_division=0):.4f}")

    return {
        'Dummy': dummy_model,
        'NaiveBayes': nb_model,
        'SVC': svc_model
    }


if __name__ == '__main__':
    run_basic_ml_suite()
