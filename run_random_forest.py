import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    roc_auc_score, confusion_matrix, classification_report, roc_curve
)

# 1. Load Dataset
print("Loading Mental_Health.csv...")
df = pd.read_csv('Mental_Health.csv')

# 2. Data Preprocessing & Feature Engineering
df_ml = df.copy()

if 'TIMESTAMP' in df_ml.columns:
    df_ml = df_ml.drop(columns=['TIMESTAMP'])

# Encode Target Variable (TREATMENT: Yes -> 1, No -> 0)
df_ml['TREATMENT_TARGET'] = df_ml['TREATMENT'].map({'Yes': 1, 'No': 0})
df_ml = df_ml.drop(columns=['TREATMENT'])

# Encode Categorical Features
label_encoders = {}
for col in df_ml.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    df_ml[col] = le.fit_transform(df_ml[col])
    label_encoders[col] = le

X = df_ml.drop(columns=['TREATMENT_TARGET'])
y = df_ml['TREATMENT_TARGET']

# 3. Train-Test Split (80% Train, 20% Test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Train Random Forest Model
print("\nTraining Random Forest Classifier...")
rf_model = RandomForestClassifier(
    n_estimators=200, 
    max_depth=12, 
    min_samples_split=5, 
    class_weight='balanced', 
    random_state=42
)
rf_model.fit(X_train_scaled, y_train)

# 5. Predict & Evaluate
y_pred_rf = rf_model.predict(X_test_scaled)
y_proba_rf = rf_model.predict_proba(X_test_scaled)[:, 1]

acc = accuracy_score(y_test, y_pred_rf)
prec = precision_score(y_test, y_pred_rf, zero_division=0)
rec = recall_score(y_test, y_pred_rf, zero_division=0)
f1 = f1_score(y_test, y_pred_rf, zero_division=0)
auc = roc_auc_score(y_test, y_proba_rf)

print("\n==================================================")
print("       RANDOM FOREST MODEL EVALUATION METRICS     ")
print("==================================================")
print(f"Accuracy:  {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall:    {rec:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"ROC AUC:   {auc:.4f}")
print("\n--- Detailed Classification Report ---")
print(classification_report(y_test, y_pred_rf, target_names=['No Treatment', 'Treatment']))

# 6. Random Forest Confusion Matrix Heatmap
plt.figure(figsize=(6.5, 5), dpi=300)
cm = confusion_matrix(y_test, y_pred_rf)
sns.heatmap(
    cm, annot=True, fmt='d', cmap='Oranges', square=True,
    xticklabels=['No Treatment', 'Treatment'],
    yticklabels=['No Treatment', 'Treatment'],
    cbar_kws={'label': 'Count'}
)
plt.title('Random Forest - Confusion Matrix Heatmap', fontsize=13, fontweight='bold', pad=12)
plt.xlabel('Predicted Label', fontweight='bold')
plt.ylabel('Actual Label', fontweight='bold')
plt.tight_layout()
plt.savefig('rf_confusion_matrix.png', dpi=300)
plt.close()
print("Saved rf_confusion_matrix.png")

# 7. Random Forest Feature Importance Heatmap / Bar Plot
plt.figure(figsize=(9, 5.5), dpi=300)
feature_importances = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf_model.feature_importances_
}).sort_values(by='Importance', ascending=False)

sns.barplot(data=feature_importances, x='Importance', y='Feature', palette='Oranges_r')
plt.title('Random Forest Feature Importance Analysis', fontsize=13, fontweight='bold', pad=12)
plt.xlabel('Importance Score', fontweight='bold')
plt.ylabel('Feature', fontweight='bold')
plt.tight_layout()
plt.savefig('rf_feature_importance.png', dpi=300)
plt.close()
print("Saved rf_feature_importance.png")

# 8. Random Forest ROC Curve Plot
plt.figure(figsize=(6.5, 5), dpi=300)
fpr, tpr, _ = roc_curve(y_test, y_proba_rf)
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'Random Forest (AUC = {auc:.3f})')
plt.plot([0, 1], [0, 1], color='navy', lw=1.5, linestyle='--', label='Chance (AUC = 0.50)')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate', fontweight='bold')
plt.ylabel('True Positive Rate', fontweight='bold')
plt.title('Random Forest ROC Curve', fontsize=13, fontweight='bold', pad=12)
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig('rf_roc_curve.png', dpi=300)
plt.close()
print("Saved rf_roc_curve.png")

print("\nRandom Forest generation completed successfully!")
