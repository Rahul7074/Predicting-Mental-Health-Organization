import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# Set overall seaborn aesthetic style
sns.set_theme(style="white", font="sans-serif")
plt.rcParams['font.sans-serif'] = 'Segoe UI'

# Load Dataset
df = pd.read_csv('Mental_Health.csv')

# Preprocessing
if 'TIMESTAMP' in df.columns:
    df_clean = df.drop(columns=['TIMESTAMP'])
else:
    df_clean = df.copy()

# Encode categorical variables for correlation heatmap
df_encoded = df_clean.copy()
le_dict = {}
for col in df_encoded.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    df_encoded[col] = le.fit_transform(df_encoded[col])
    le_dict[col] = le

# -------------------------------------------------------------
# 1. Feature Correlation Heatmap
# -------------------------------------------------------------
plt.figure(figsize=(11, 8.5), dpi=300)
corr_matrix = df_encoded.corr()

# Mask for upper triangle for clean visual layout
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

cmap = sns.diverging_palette(230, 20, as_cmap=True)

sns.heatmap(
    corr_matrix, 
    mask=mask, 
    cmap='coolwarm', 
    vmax=1.0, 
    vmin=-1.0, 
    center=0,
    annot=True, 
    fmt='.2f', 
    square=True, 
    linewidths=.8, 
    cbar_kws={"shrink": .8, "label": "Pearson Correlation Coefficient"}
)

plt.title('Mental Health Feature Correlation Heatmap', fontsize=15, fontweight='bold', pad=15)
plt.xticks(rotation=45, ha='right', fontsize=10, fontweight='medium')
plt.yticks(rotation=0, fontsize=10, fontweight='medium')
plt.tight_layout()
plt.savefig('feature_correlation_heatmap.png', dpi=300)
plt.close()
print("Saved feature_correlation_heatmap.png")

# -------------------------------------------------------------
# 2. Model Confusion Matrices Heatmaps
# -------------------------------------------------------------
X = df_encoded.drop(columns=['TREATMENT']) if 'TREATMENT' in df_encoded.columns else df_encoded.drop(columns=['TREATMENT_TARGET'])
y = df_encoded['TREATMENT'] if 'TREATMENT' in df_encoded.columns else df_encoded['TREATMENT_TARGET']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
    'Naive Bayes': GaussianNB(),
    'Support Vector Machine': SVC(probability=True, random_state=42)
}

fig, axes = plt.subplots(2, 3, figsize=(15, 9.5), dpi=300)
axes = axes.flatten()

metrics_data = []

for idx, (name, model) in enumerate(models.items()):
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1] if hasattr(model, 'predict_proba') else y_pred
    
    # Calculate performance metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_proba)
    
    metrics_data.append({
        'Model': name,
        'Accuracy': acc,
        'Precision': prec,
        'Recall': rec,
        'F1-Score': f1,
        'ROC-AUC': auc
    })
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx], cbar=False,
                xticklabels=['No Treatment', 'Treatment'],
                yticklabels=['No Treatment', 'Treatment'])
    axes[idx].set_title(f'{name}\n(Acc: {acc:.2%}, F1: {f1:.2%})', fontsize=11, fontweight='bold')
    axes[idx].set_xlabel('Predicted Label', fontsize=9)
    axes[idx].set_ylabel('Actual Label', fontsize=9)

plt.suptitle('Machine Learning Models - Confusion Matrix Heatmaps', fontsize=16, fontweight='bold', y=0.98)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig('model_confusion_matrices_heatmap.png', dpi=300)
plt.close()
print("Saved model_confusion_matrices_heatmap.png")

# -------------------------------------------------------------
# 3. Model Performance Comparison Heatmap
# -------------------------------------------------------------
metrics_df = pd.DataFrame(metrics_data).set_index('Model')

plt.figure(figsize=(9.5, 5.5), dpi=300)
sns.heatmap(metrics_df, annot=True, fmt='.3f', cmap='YlGnBu', vmin=0.5, vmax=1.0, linewidths=1.2, cbar_kws={'label': 'Score'})
plt.title('ML Models Performance Metrics Comparison Heatmap', fontsize=14, fontweight='bold', pad=15)
plt.ylabel('Machine Learning Model', fontsize=11, fontweight='bold')
plt.xlabel('Evaluation Metrics', fontsize=11, fontweight='bold')
plt.xticks(fontsize=10, fontweight='medium')
plt.yticks(fontsize=10, fontweight='medium', rotation=0)
plt.tight_layout()
plt.savefig('model_performance_heatmap.png', dpi=300)
plt.close()
print("Saved model_performance_heatmap.png")

print("All heatmaps generated successfully!")
