import json

nb_path = "MENTAL_HEALTH_new.ipynb"

with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

knn_cells = [
    {
        "cell_type": "markdown",
        "id": "knn_section_header",
        "metadata": {},
        "source": [
            "---\n",
            "# Machine Learning: K-Nearest Neighbors (KNN) Classifier\n",
            "In this section, we apply the **K-Nearest Neighbors (KNN)** distance-based algorithm to classify individuals based on the mental health treatment status of their $K$ nearest data points."
        ]
    },
    {
        "cell_type": "markdown",
        "id": "knn_train_header",
        "metadata": {},
        "source": [
            "## 1. Train K-Nearest Neighbors Classifier & Evaluate Metrics"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "id": "knn_train_code",
        "metadata": {},
        "outputs": [],
        "source": [
            "from sklearn.neighbors import KNeighborsClassifier\n",
            "from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report\n",
            "import matplotlib.pyplot as plt\n",
            "import seaborn as sns\n",
            "import pandas as pd\n",
            "\n",
            "# Train KNN Model (k=7)\n",
            "knn_model = KNeighborsClassifier(n_neighbors=7)\n",
            "knn_model.fit(X_train_scaled, y_train)\n",
            "\n",
            "# Predict & Evaluate\n",
            "y_pred_knn = knn_model.predict(X_test_scaled)\n",
            "y_proba_knn = knn_model.predict_proba(X_test_scaled)[:, 1]\n",
            "\n",
            "acc_knn = accuracy_score(y_test, y_pred_knn)\n",
            "prec_knn = precision_score(y_test, y_pred_knn, zero_division=0)\n",
            "rec_knn = recall_score(y_test, y_pred_knn, zero_division=0)\n",
            "f1_knn = f1_score(y_test, y_pred_knn, zero_division=0)\n",
            "auc_knn = roc_auc_score(y_test, y_proba_knn)\n",
            "\n",
            "print('=== K-NEAREST NEIGHBORS EVALUATION METRICS ===')\n",
            "print(f'Accuracy:  {acc_knn:.4f}')\n",
            "print(f'Precision: {prec_knn:.4f}')\n",
            "print(f'Recall:    {rec_knn:.4f}')\n",
            "print(f'F1 Score:  {f1_knn:.4f}')\n",
            "print(f'ROC AUC:   {auc_knn:.4f}')\n",
            "print('\\n--- Classification Report ---')\n",
            "print(classification_report(y_test, y_pred_knn, target_names=['No Treatment', 'Treatment']))"
        ]
    },
    {
        "cell_type": "markdown",
        "id": "knn_cm_header",
        "metadata": {},
        "source": [
            "## 2. K-Nearest Neighbors Confusion Matrix"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "id": "knn_cm_code",
        "metadata": {},
        "outputs": [],
        "source": [
            "# Confusion Matrix Heatmap\n",
            "cm_knn = confusion_matrix(y_test, y_pred_knn)\n",
            "plt.figure(figsize=(6, 4.5))\n",
            "sns.heatmap(cm_knn, annot=True, fmt='d', cmap='Purples', xticklabels=['No Treatment', 'Treatment'], yticklabels=['No Treatment', 'Treatment'])\n",
            "plt.title('Confusion Matrix - K-Nearest Neighbors (K=7)', fontweight='bold')\n",
            "plt.xlabel('Predicted Label')\n",
            "plt.ylabel('Actual Label')\n",
            "plt.tight_layout()\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "markdown",
        "id": "knn_k_curve_header",
        "metadata": {},
        "source": [
            "## 3. Optimal K-Value Selection (K = 1 to 20)"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "id": "knn_k_curve_code",
        "metadata": {},
        "outputs": [],
        "source": [
            "# Testing K values from 1 to 20\n",
            "k_range = range(1, 21)\n",
            "acc_scores = []\n",
            "f1_scores = []\n",
            "\n",
            "for k in k_range:\n",
            "    knn = KNeighborsClassifier(n_neighbors=k)\n",
            "    knn.fit(X_train_scaled, y_train)\n",
            "    y_p = knn.predict(X_test_scaled)\n",
            "    acc_scores.append(accuracy_score(y_test, y_p))\n",
            "    f1_scores.append(f1_score(y_test, y_p, zero_division=0))\n",
            "\n",
            "# Plot Optimal K-Value Curve\n",
            "plt.figure(figsize=(10, 5))\n",
            "plt.plot(k_range, acc_scores, marker='o', color='purple', label='Accuracy')\n",
            "plt.plot(k_range, f1_scores, marker='s', color='orange', label='F1 Score')\n",
            "plt.title('KNN Accuracy & F1 Score vs. Number of Neighbors (K)', fontweight='bold', fontsize=13)\n",
            "plt.xlabel('Number of Neighbors (K)')\n",
            "plt.ylabel('Score')\n",
            "plt.xticks(k_range)\n",
            "plt.grid(True, linestyle='--', alpha=0.5)\n",
            "plt.legend()\n",
            "plt.tight_layout()\n",
            "plt.show()"
        ]
    }
]

nb['cells'].extend(knn_cells)

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2)

print("K-Nearest Neighbors section added to MENTAL_HEALTH_new.ipynb successfully!")
