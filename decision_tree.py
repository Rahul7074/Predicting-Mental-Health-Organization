import json

nb_path = "MENTAL_HEALTH_new.ipynb"

with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

dt_cells = [
    {
        "cell_type": "markdown",
        "id": "dt_section_header",
        "metadata": {},
        "source": [
            "---\n",
            "# Machine Learning: Decision Tree Classifier\n",
            "In this section, we apply a **Decision Tree Classifier** to model nonlinear decision boundaries and identify key rules predicting mental health treatment seeking."
        ]
    },
    {
        "cell_type": "markdown",
        "id": "dt_train_header",
        "metadata": {},
        "source": [
            "## 1. Train Decision Tree Classifier & Evaluate Performance"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "id": "dt_train_code",
        "metadata": {},
        "outputs": [],
        "source": [
            "from sklearn.tree import DecisionTreeClassifier, plot_tree\n",
            "from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report\n",
            "import matplotlib.pyplot as plt\n",
            "import seaborn as sns\n",
            "import pandas as pd\n",
            "\n",
            "# Train Decision Tree Classifier\n",
            "dt_model = DecisionTreeClassifier(max_depth=5, class_weight='balanced', random_state=42)\n",
            "dt_model.fit(X_train_scaled, y_train)\n",
            "\n",
            "# Predict & Evaluate\n",
            "y_pred_dt = dt_model.predict(X_test_scaled)\n",
            "y_proba_dt = dt_model.predict_proba(X_test_scaled)[:, 1]\n",
            "\n",
            "acc_dt = accuracy_score(y_test, y_pred_dt)\n",
            "prec_dt = precision_score(y_test, y_pred_dt, zero_division=0)\n",
            "rec_dt = recall_score(y_test, y_pred_dt, zero_division=0)\n",
            "f1_dt = f1_score(y_test, y_pred_dt, zero_division=0)\n",
            "auc_dt = roc_auc_score(y_test, y_proba_dt)\n",
            "\n",
            "print('=== DECISION TREE EVALUATION METRICS ===')\n",
            "print(f'Accuracy:  {acc_dt:.4f}')\n",
            "print(f'Precision: {prec_dt:.4f}')\n",
            "print(f'Recall:    {rec_dt:.4f}')\n",
            "print(f'F1 Score:  {f1_dt:.4f}')\n",
            "print(f'ROC AUC:   {auc_dt:.4f}')\n",
            "print('\\n--- Classification Report ---')\n",
            "print(classification_report(y_test, y_pred_dt, target_names=['No Treatment', 'Treatment']))"
        ]
    },
    {
        "cell_type": "markdown",
        "id": "dt_cm_header",
        "metadata": {},
        "source": [
            "## 2. Decision Tree Confusion Matrix"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "id": "dt_cm_code",
        "metadata": {},
        "outputs": [],
        "source": [
            "# Confusion Matrix Heatmap\n",
            "cm_dt = confusion_matrix(y_test, y_pred_dt)\n",
            "plt.figure(figsize=(6, 4.5))\n",
            "sns.heatmap(cm_dt, annot=True, fmt='d', cmap='Greens', xticklabels=['No Treatment', 'Treatment'], yticklabels=['No Treatment', 'Treatment'])\n",
            "plt.title('Confusion Matrix - Decision Tree Classifier', fontweight='bold')\n",
            "plt.xlabel('Predicted Label')\n",
            "plt.ylabel('Actual Label')\n",
            "plt.tight_layout()\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "markdown",
        "id": "dt_fi_header",
        "metadata": {},
        "source": [
            "## 3. Feature Importance & Tree Structure Visualization"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "id": "dt_fi_code",
        "metadata": {},
        "outputs": [],
        "source": [
            "# Feature Importances\n",
            "dt_importances = dt_model.feature_importances_\n",
            "dt_imp_df = pd.DataFrame({'Feature': X.columns, 'Importance': dt_importances}).sort_values(by='Importance', ascending=False)\n",
            "\n",
            "plt.figure(figsize=(9, 5))\n",
            "sns.barplot(data=dt_imp_df, x='Importance', y='Feature', palette='plasma')\n",
            "plt.title('Decision Tree Feature Importance', fontweight='bold')\n",
            "plt.xlabel('Importance Score')\n",
            "plt.ylabel('Feature')\n",
            "plt.tight_layout()\n",
            "plt.show()\n",
            "\n",
            "# Visualizing Top Decision Tree Rules\n",
            "plt.figure(figsize=(16, 8))\n",
            "plot_tree(dt_model, feature_names=X.columns, class_names=['No Treatment', 'Treatment'], filled=True, max_depth=3, fontsize=9)\n",
            "plt.title('Decision Tree Structure (Max Depth = 3 View)', fontweight='bold', fontsize=14)\n",
            "plt.tight_layout()\n",
            "plt.show()"
        ]
    }
]

nb['cells'].extend(dt_cells)

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2)

print("Decision Tree section added to MENTAL_HEALTH_new.ipynb successfully!")
