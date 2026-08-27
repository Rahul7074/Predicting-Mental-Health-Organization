import json
import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

nb_path = "MENTAL_HEALTH_new.ipynb"

cells = []

# Part 1: Exploratory Data Analysis & Analytics
cells.append({
    "cell_type": "markdown",
    "id": "eda_header",
    "metadata": {},
    "source": [
        "# PART 1: DATA ANALYTICS & EXPLORATORY VISUALIZATIONS\n",
        "Exploratory Analysis on `Mental_Health.csv`"
    ]
})

cells.append({
    "cell_type": "code",
    "execution_count": None,
    "id": "eda_imports",
    "metadata": {},
    "outputs": [],
    "source": [
        "import pandas as pd\n",
        "import numpy as np\n",
        "import matplotlib.pyplot as plt\n",
        "import seaborn as sns\n",
        "from sklearn.model_selection import train_test_split\n",
        "from sklearn.preprocessing import LabelEncoder, StandardScaler\n",
        "from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report\n",
        "\n",
        "sns.set_theme(style='whitegrid')\n",
        "df = pd.read_csv('Mental_Health.csv')\n",
        "df.head()"
    ]
})

# Preprocessing Cell
cells.append({
    "cell_type": "markdown",
    "id": "prep_header",
    "metadata": {},
    "source": [
        "---\n",
        "# PART 2: MACHINE LEARNING PIPELINE\n",
        "## Data Preprocessing & Feature Encoding"
    ]
})

cells.append({
    "cell_type": "code",
    "execution_count": None,
    "id": "prep_code",
    "metadata": {},
    "outputs": [],
    "source": [
        "df_ml = df.copy()\n",
        "if 'TIMESTAMP' in df_ml.columns:\n",
        "    df_ml = df_ml.drop(columns=['TIMESTAMP'])\n",
        "\n",
        "df_ml['TREATMENT_TARGET'] = df_ml['TREATMENT'].map({'Yes': 1, 'No': 0})\n",
        "df_ml = df_ml.drop(columns=['TREATMENT'])\n",
        "\n",
        "label_encoders = {}\n",
        "for col in df_ml.select_dtypes(include=['object']).columns:\n",
        "    le = LabelEncoder()\n",
        "    df_ml[col] = le.fit_transform(df_ml[col])\n",
        "    label_encoders[col] = le\n",
        "\n",
        "X = df_ml.drop(columns=['TREATMENT_TARGET'])\n",
        "y = df_ml['TREATMENT_TARGET']\n",
        "\n",
        "X_train, X_test, y_train, y_test = train_test_split(\n",
        "    X, y, test_size=0.2, random_state=42, stratify=y\n",
        ")\n",
        "\n",
        "scaler = StandardScaler()\n",
        "X_train_scaled = scaler.fit_transform(X_train)\n",
        "X_test_scaled = scaler.transform(X_test)\n",
        "print(f'Train shape: {X_train_scaled.shape}, Test shape: {X_test_scaled.shape}')"
    ]
})

# Feature Correlation Heatmap
cells.append({
    "cell_type": "markdown",
    "id": "corr_hm_header",
    "metadata": {},
    "source": [
        "## Feature Correlation Heatmap Matrix"
    ]
})

cells.append({
    "cell_type": "code",
    "execution_count": None,
    "id": "corr_hm_code",
    "metadata": {},
    "outputs": [],
    "source": [
        "plt.figure(figsize=(10, 7))\n",
        "corr = df_ml.corr()\n",
        "mask = np.triu(np.ones_like(corr, dtype=bool))\n",
        "sns.heatmap(corr, mask=mask, cmap='coolwarm', annot=True, fmt='.2f', linewidths=0.5)\n",
        "plt.title('Dataset Feature Correlation Heatmap', fontsize=14, fontweight='bold')\n",
        "plt.tight_layout()\n",
        "plt.show()"
    ]
})

# Models list with valid colormaps
models_info = [
    {
        "name": "Logistic Regression",
        "key": "lr",
        "color": "Blues",
        "code": "from sklearn.linear_model import LogisticRegression\nmodel_lr = LogisticRegression(max_iter=1000, random_state=42)\nmodel_lr.fit(X_train_scaled, y_train)\ny_pred_lr = model_lr.predict(X_test_scaled)\ny_prob_lr = model_lr.predict_proba(X_test_scaled)[:, 1]\nprint('Logistic Regression Accuracy:', accuracy_score(y_test, y_pred_lr))"
    },
    {
        "name": "Decision Tree Classifier",
        "key": "dt",
        "color": "Greens",
        "code": "from sklearn.tree import DecisionTreeClassifier\nmodel_dt = DecisionTreeClassifier(random_state=42)\nmodel_dt.fit(X_train_scaled, y_train)\ny_pred_dt = model_dt.predict(X_test_scaled)\ny_prob_dt = model_dt.predict_proba(X_test_scaled)[:, 1]\nprint('Decision Tree Accuracy:', accuracy_score(y_test, y_pred_dt))"
    },
    {
        "name": "K-Nearest Neighbors (KNN)",
        "key": "knn",
        "color": "Purples",
        "code": "from sklearn.neighbors import KNeighborsClassifier\nmodel_knn = KNeighborsClassifier(n_neighbors=5)\nmodel_knn.fit(X_train_scaled, y_train)\ny_pred_knn = model_knn.predict(X_test_scaled)\ny_prob_knn = model_knn.predict_proba(X_test_scaled)[:, 1]\nprint('KNN Accuracy:', accuracy_score(y_test, y_pred_knn))"
    },
    {
        "name": "Naive Bayes Classifier",
        "key": "nb",
        "color": "GnBu",
        "code": "from sklearn.naive_bayes import GaussianNB\nmodel_nb = GaussianNB()\nmodel_nb.fit(X_train_scaled, y_train)\ny_pred_nb = model_nb.predict(X_test_scaled)\ny_prob_nb = model_nb.predict_proba(X_test_scaled)[:, 1]\nprint('Naive Bayes Accuracy:', accuracy_score(y_test, y_pred_nb))"
    },
    {
        "name": "Support Vector Machine (SVC)",
        "key": "svc",
        "color": "YlGnBu",
        "code": "from sklearn.svm import SVC\nmodel_svc = SVC(probability=True, random_state=42)\nmodel_svc.fit(X_train_scaled, y_train)\ny_pred_svc = model_svc.predict(X_test_scaled)\ny_prob_svc = model_svc.predict_proba(X_test_scaled)[:, 1]\nprint('SVC Accuracy:', accuracy_score(y_test, y_pred_svc))"
    },
    {
        "name": "Random Forest Classifier",
        "key": "rf",
        "color": "Oranges",
        "code": "from sklearn.ensemble import RandomForestClassifier\nmodel_rf = RandomForestClassifier(n_estimators=100, random_state=42)\nmodel_rf.fit(X_train_scaled, y_train)\ny_pred_rf = model_rf.predict(X_test_scaled)\ny_prob_rf = model_rf.predict_proba(X_test_scaled)[:, 1]\nprint('Random Forest Accuracy:', accuracy_score(y_test, y_pred_rf))"
    },
    {
        "name": "Gradient Boosting Classifier",
        "key": "gb",
        "color": "Reds",
        "code": "from sklearn.ensemble import GradientBoostingClassifier\nmodel_gb = GradientBoostingClassifier(random_state=42)\nmodel_gb.fit(X_train_scaled, y_train)\ny_pred_gb = model_gb.predict(X_test_scaled)\ny_prob_gb = model_gb.predict_proba(X_test_scaled)[:, 1]\nprint('Gradient Boosting Accuracy:', accuracy_score(y_test, y_pred_gb))"
    },
    {
        "name": "XGBoost Classifier",
        "key": "xgb",
        "color": "YlOrBr",
        "code": "import xgboost as xgb\nmodel_xgb = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)\nmodel_xgb.fit(X_train_scaled, y_train)\ny_pred_xgb = model_xgb.predict(X_test_scaled)\ny_prob_xgb = model_xgb.predict_proba(X_test_scaled)[:, 1]\nprint('XGBoost Accuracy:', accuracy_score(y_test, y_pred_xgb))"
    }
]

for m in models_info:
    name = m["name"]
    key = m["key"]
    color = m["color"]
    
    # Section Header
    cells.append({
        "cell_type": "markdown",
        "id": f"{key}_section_header",
        "metadata": {},
        "source": [
            "---\n",
            f"### Model: {name}"
        ]
    })
    
    # Model Training & Evaluation
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "id": f"{key}_train_code",
        "metadata": {},
        "outputs": [],
        "source": [m["code"]]
    })
    
    # Model Specific Heatmap Cell
    cells.append({
        "cell_type": "markdown",
        "id": f"{key}_hm_header",
        "metadata": {},
        "source": [
            f"#### {name} - Confusion Matrix Heatmap"
        ]
    })
    
    hm_code = f"""# Plot dedicated heatmap for {name}
cm_{key} = confusion_matrix(y_test, y_pred_{key})
plt.figure(figsize=(5.5, 4.5))
sns.heatmap(cm_{key}, annot=True, fmt='d', cmap='{color}', xticklabels=['No Treatment', 'Treatment'], yticklabels=['No Treatment', 'Treatment'])
plt.title('{name} Confusion Matrix Heatmap', fontweight='bold')
plt.xlabel('Predicted Label')
plt.ylabel('Actual Label')
plt.tight_layout()
plt.show()"""

    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "id": f"{key}_hm_code",
        "metadata": {},
        "outputs": [],
        "source": [hm_code]
    })

# Final Model Performance Comparison Heatmap Section
cells.append({
    "cell_type": "markdown",
    "id": "final_summary_header",
    "metadata": {},
    "source": [
        "---\n",
        "# Overall Model Performance Comparison Heatmap"
    ]
})

summary_code = """comparison_metrics = [
    {'Model': 'Logistic Regression', 'Accuracy': accuracy_score(y_test, y_pred_lr), 'F1-Score': f1_score(y_test, y_pred_lr), 'ROC-AUC': roc_auc_score(y_test, y_prob_lr)},
    {'Model': 'Decision Tree', 'Accuracy': accuracy_score(y_test, y_pred_dt), 'F1-Score': f1_score(y_test, y_pred_dt), 'ROC-AUC': roc_auc_score(y_test, y_prob_dt)},
    {'Model': 'KNN', 'Accuracy': accuracy_score(y_test, y_pred_knn), 'F1-Score': f1_score(y_test, y_pred_knn), 'ROC-AUC': roc_auc_score(y_test, y_prob_knn)},
    {'Model': 'Naive Bayes', 'Accuracy': accuracy_score(y_test, y_pred_nb), 'F1-Score': f1_score(y_test, y_pred_nb), 'ROC-AUC': roc_auc_score(y_test, y_prob_nb)},
    {'Model': 'SVC', 'Accuracy': accuracy_score(y_test, y_pred_svc), 'F1-Score': f1_score(y_test, y_pred_svc), 'ROC-AUC': roc_auc_score(y_test, y_prob_svc)},
    {'Model': 'Random Forest', 'Accuracy': accuracy_score(y_test, y_pred_rf), 'F1-Score': f1_score(y_test, y_pred_rf), 'ROC-AUC': roc_auc_score(y_test, y_prob_rf)},
    {'Model': 'Gradient Boosting', 'Accuracy': accuracy_score(y_test, y_pred_gb), 'F1-Score': f1_score(y_test, y_pred_gb), 'ROC-AUC': roc_auc_score(y_test, y_prob_gb)},
    {'Model': 'XGBoost', 'Accuracy': accuracy_score(y_test, y_pred_xgb), 'F1-Score': f1_score(y_test, y_pred_xgb), 'ROC-AUC': roc_auc_score(y_test, y_prob_xgb)}
]

comp_df = pd.DataFrame(comparison_metrics).set_index('Model')
plt.figure(figsize=(9, 5))
sns.heatmap(comp_df, annot=True, fmt='.3f', cmap='YlGnBu', linewidths=1)
plt.title('All Models Metric Performance Heatmap', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()"""

cells.append({
    "cell_type": "code",
    "execution_count": None,
    "id": "final_summary_code",
    "metadata": {},
    "outputs": [],
    "source": [summary_code]
})

nb_data = {
    "cells": cells,
    "metadata": {
        "language_info": {"name": "python"},
        "orig_nbformat": 4
    },
    "nbformat": 4,
    "nbformat_minor": 2
}

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb_data, f, indent=2)

print("Reorganized notebook with separate section-by-section heatmaps!")

# Execute notebook to populate output cells
with open(nb_path, "r", encoding="utf-8") as f:
    nb_obj = nbformat.read(f, as_version=4)

ep = ExecutePreprocessor(timeout=600, kernel_name='python3')
try:
    ep.preprocess(nb_obj, {'metadata': {'path': '.'}})
    with open(nb_path, "w", encoding="utf-8") as f:
        nbformat.write(nb_obj, f)
    print("SUCCESS: Notebook executed completely with section-by-section heatmaps!")
except Exception as e:
    print("Notebook execution error:", e)
