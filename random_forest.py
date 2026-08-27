import json

nb_path = "MENTAL_HEALTH_new.ipynb"

with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

rf_cells = [
    {
        "cell_type": "markdown",
        "id": "rf_section_header",
        "metadata": {},
        "source": [
            "---\n",
            "# Machine Learning: Random Forest Classifier\n",
            "In this section, we apply an ensemble **Random Forest Classifier** combining multiple decision trees to reduce variance, prevent overfitting, and improve prediction stability."
        ]
    },
    {
        "cell_type": "markdown",
        "id": "rf_train_header",
        "metadata": {},
        "source": [
            "## 1. Train Random Forest Classifier & Evaluate Metrics"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "id": "rf_train_code",
        "metadata": {},
        "outputs": [],
        "source": [
            "from sklearn.ensemble import RandomForestClassifier\n",
            "from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report\n",
            "import matplotlib.pyplot as plt\n",
            "import seaborn as sns\n",
            "import pandas as pd\n",
            "\n",
            "# Train Random Forest Classifier\n",
            "rf_model = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)\n",
            "rf_model.fit(X_train_scaled, y_train)\n",
            "\n",
            "# Predict & Evaluate\n",
            "y_pred_rf = rf_model.predict(X_test_scaled)\n",
            "y_proba_rf = rf_model.predict_proba(X_test_scaled)[:, 1]\n",
            "\n",
            "acc_rf = accuracy_score(y_test, y_pred_rf)\n",
            "prec_rf = precision_score(y_test, y_pred_rf, zero_division=0)\n",
            "rec_rf = recall_score(y_test, y_pred_rf, zero_division=0)\n",
            "f1_rf = f1_score(y_test, y_pred_rf, zero_division=0)\n",
            "auc_rf = roc_auc_score(y_test, y_proba_rf)\n",
            "\n",
            "print('=== RANDOM FOREST EVALUATION METRICS ===')\n",
            "print(f'Accuracy:  {acc_rf:.4f}')\n",
            "print(f'Precision: {prec_rf:.4f}')\n",
            "print(f'Recall:    {rec_rf:.4f}')\n",
            "print(f'F1 Score:  {f1_rf:.4f}')\n",
            "print(f'ROC AUC:   {auc_rf:.4f}')\n",
            "print('\\n--- Classification Report ---')\n",
            "print(classification_report(y_test, y_pred_rf, target_names=['No Treatment', 'Treatment']))"
        ]
    },
    {
        "cell_type": "markdown",
        "id": "rf_cm_header",
        "metadata": {},
        "source": [
            "## 2. Random Forest Confusion Matrix"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "id": "rf_cm_code",
        "metadata": {},
        "outputs": [],
        "source": [
            "# Confusion Matrix Heatmap\n",
            "cm_rf = confusion_matrix(y_test, y_pred_rf)\n",
            "plt.figure(figsize=(6, 4.5))\n",
            "sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Oranges', xticklabels=['No Treatment', 'Treatment'], yticklabels=['No Treatment', 'Treatment'])\n",
            "plt.title('Confusion Matrix - Random Forest Classifier', fontweight='bold')\n",
            "plt.xlabel('Predicted Label')\n",
            "plt.ylabel('Actual Label')\n",
            "plt.tight_layout()\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "markdown",
        "id": "rf_fi_header",
        "metadata": {},
        "source": [
            "## 3. Random Forest Feature Importance Analysis"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "id": "rf_fi_code",
        "metadata": {},
        "outputs": [],
        "source": [
            "# Feature Importances\n",
            "rf_importances = rf_model.feature_importances_\n",
            "rf_imp_df = pd.DataFrame({'Feature': X.columns, 'Importance': rf_importances}).sort_values(by='Importance', ascending=False)\n",
            "\n",
            "plt.figure(figsize=(9, 5))\n",
            "sns.barplot(data=rf_imp_df, x='Importance', y='Feature', palette='magma')\n",
            "plt.title('Random Forest Feature Importance', fontweight='bold')\n",
            "plt.xlabel('Importance Score')\n",
            "plt.ylabel('Feature')\n",
            "plt.tight_layout()\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "markdown",
        "id": "comp_header",
        "metadata": {},
        "source": [
            "---\n",
            "# Final Model Comparison (Logistic Regression vs Decision Tree vs KNN vs Random Forest)"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "id": "comp_code",
        "metadata": {},
        "outputs": [],
        "source": [
            "# Summary Table Comparison\n",
            "comparison_data = [\n",
            "    {'Model': 'Logistic Regression', 'Accuracy': round(acc, 4), 'Precision': round(prec, 4), 'Recall': round(rec, 4), 'F1 Score': round(f1, 4), 'ROC AUC': round(auc, 4)},\n",
            "    {'Model': 'Decision Tree', 'Accuracy': round(acc_dt, 4), 'Precision': round(prec_dt, 4), 'Recall': round(rec_dt, 4), 'F1 Score': round(f1_dt, 4), 'ROC AUC': round(auc_dt, 4)},\n",
            "    {'Model': 'K-Nearest Neighbors', 'Accuracy': round(acc_knn, 4), 'Precision': round(prec_knn, 4), 'Recall': round(rec_knn, 4), 'F1 Score': round(f1_knn, 4), 'ROC AUC': round(auc_knn, 4)},\n",
            "    {'Model': 'Random Forest', 'Accuracy': round(acc_rf, 4), 'Precision': round(prec_rf, 4), 'Recall': round(rec_rf, 4), 'F1 Score': round(f1_rf, 4), 'ROC AUC': round(auc_rf, 4)}\n",
            "]\n",
            "\n",
            "comp_df = pd.DataFrame(comparison_data).sort_values(by='F1 Score', ascending=False).reset_index(drop=True)\n",
            "display(comp_df)\n",
            "\n",
            "# Multi-Metric Bar Chart\n",
            "plt.figure(figsize=(10, 5))\n",
            "melted = pd.melt(comp_df, id_vars=['Model'], value_vars=['Accuracy', 'F1 Score', 'ROC AUC'], var_name='Metric', value_name='Score')\n",
            "sns.barplot(data=melted, x='Model', y='Score', hue='Metric', palette='viridis')\n",
            "plt.title('All Machine Learning Models Performance Comparison', fontsize=13, fontweight='bold')\n",
            "plt.ylim(0, 1.0)\n",
            "plt.tight_layout()\n",
            "plt.show()"
        ]
    }
]

nb['cells'].extend(rf_cells)

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2)

print("Random Forest and Final Model Comparison added to MENTAL_HEALTH_new.ipynb successfully!")
