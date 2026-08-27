import json

nb_path = "MENTAL_HEALTH_new.ipynb"

with open(nb_path, "r", encoding="utf-8") as f:
    nb = json.load(f)

# Find index where ML section starts if any
ml_index = None
for i, cell in enumerate(nb['cells']):
    if cell['cell_type'] == 'markdown' and 'Machine Learning' in ''.join(cell['source']):
        ml_index = i
        break

if ml_index is not None:
    nb['cells'] = nb['cells'][:ml_index]

lr_cells = [
    {
        "cell_type": "markdown",
        "id": "lr_section_header",
        "metadata": {},
        "source": [
            "---\n",
            "# Machine Learning: Logistic Regression Model\n",
            "In this section, we apply **Logistic Regression** to predict whether an individual seeks **TREATMENT** for mental health based on demographic information (`AGE`, `GENDER`, `COUNTRY`), family history, workplace benefits, and health impact factors."
        ]
    },
    {
        "cell_type": "markdown",
        "id": "lr_prep_header",
        "metadata": {},
        "source": [
            "## 1. Data Preprocessing & Feature Engineering"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "id": "lr_prep_code",
        "metadata": {},
        "outputs": [],
        "source": [
            "from sklearn.model_selection import train_test_split\n",
            "from sklearn.preprocessing import LabelEncoder, StandardScaler\n",
            "from sklearn.linear_model import LogisticRegression\n",
            "from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report\n",
            "import matplotlib.pyplot as plt\n",
            "import seaborn as sns\n",
            "import pandas as pd\n",
            "import numpy as np\n",
            "\n",
            "# Copy dataset\n",
            "df_ml = df.copy()\n",
            "\n",
            "# Drop non-predictive TIMESTAMP if present\n",
            "if 'TIMESTAMP' in df_ml.columns:\n",
            "    df_ml = df_ml.drop(columns=['TIMESTAMP'])\n",
            "\n",
            "# Encode Target Variable (TREATMENT: Yes -> 1, No -> 0)\n",
            "df_ml['TREATMENT_TARGET'] = df_ml['TREATMENT'].map({'Yes': 1, 'No': 0})\n",
            "df_ml = df_ml.drop(columns=['TREATMENT'])\n",
            "\n",
            "# Encode Categorical Features\n",
            "label_encoders = {}\n",
            "cat_cols = df_ml.select_dtypes(include=['object']).columns\n",
            "for col in cat_cols:\n",
            "    le = LabelEncoder()\n",
            "    df_ml[col] = le.fit_transform(df_ml[col])\n",
            "    label_encoders[col] = le\n",
            "\n",
            "# Features and Target\n",
            "X = df_ml.drop(columns=['TREATMENT_TARGET'])\n",
            "y = df_ml['TREATMENT_TARGET']\n",
            "\n",
            "# Train-Test Split (80% Train, 20% Test)\n",
            "X_train, X_test, y_train, y_test = train_test_split(\n",
            "    X, y, test_size=0.2, random_state=42, stratify=y\n",
            ")\n",
            "\n",
            "# Feature Scaling\n",
            "scaler = StandardScaler()\n",
            "X_train_scaled = scaler.fit_transform(X_train)\n",
            "X_test_scaled = scaler.transform(X_test)\n",
            "\n",
            "print('Data Preprocessing Completed!')\n",
            "print(f'Training set: {X_train.shape}')\n",
            "print(f'Testing set:  {X_test.shape}')\n",
            "df_ml.head()"
        ]
    },
    {
        "cell_type": "markdown",
        "id": "lr_train_header",
        "metadata": {},
        "source": [
            "## 2. Train Logistic Regression Model & Evaluate Performance"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "id": "lr_train_code",
        "metadata": {},
        "outputs": [],
        "source": [
            "# Train Logistic Regression Classifier\n",
            "lr_model = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)\n",
            "lr_model.fit(X_train_scaled, y_train)\n",
            "\n",
            "# Predict\n",
            "y_pred = lr_model.predict(X_test_scaled)\n",
            "y_proba = lr_model.predict_proba(X_test_scaled)[:, 1]\n",
            "\n",
            "# Metrics\n",
            "acc = accuracy_score(y_test, y_pred)\n",
            "prec = precision_score(y_test, y_pred, zero_division=0)\n",
            "rec = recall_score(y_test, y_pred, zero_division=0)\n",
            "f1 = f1_score(y_test, y_pred, zero_division=0)\n",
            "auc = roc_auc_score(y_test, y_proba)\n",
            "\n",
            "print('=== LOGISTIC REGRESSION EVALUATION METRICS ===')\n",
            "print(f'Accuracy:  {acc:.4f}')\n",
            "print(f'Precision: {prec:.4f}')\n",
            "print(f'Recall:    {rec:.4f}')\n",
            "print(f'F1 Score:  {f1:.4f}')\n",
            "print(f'ROC AUC:   {auc:.4f}')\n",
            "print('\\n--- Classification Report ---')\n",
            "print(classification_report(y_test, y_pred, target_names=['No Treatment', 'Treatment']))"
        ]
    },
    {
        "cell_type": "markdown",
        "id": "lr_cm_header",
        "metadata": {},
        "source": [
            "## 3. Logistic Regression Confusion Matrix"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "id": "lr_cm_code",
        "metadata": {},
        "outputs": [],
        "source": [
            "# Plot Confusion Matrix\n",
            "cm = confusion_matrix(y_test, y_pred)\n",
            "plt.figure(figsize=(6, 4.5))\n",
            "sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['No Treatment', 'Treatment'], yticklabels=['No Treatment', 'Treatment'])\n",
            "plt.title('Confusion Matrix - Logistic Regression', fontweight='bold')\n",
            "plt.xlabel('Predicted Label')\n",
            "plt.ylabel('Actual Label')\n",
            "plt.tight_layout()\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "markdown",
        "id": "lr_coef_header",
        "metadata": {},
        "source": [
            "## 4. Feature Coefficients Analysis (Odds Ratios)"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "id": "lr_coef_code",
        "metadata": {},
        "outputs": [],
        "source": [
            "# Feature Log-Odds Coefficients\n",
            "coefficients = lr_model.coef_[0]\n",
            "coef_df = pd.DataFrame({'Feature': X.columns, 'Coefficient': coefficients}).sort_values(by='Coefficient', ascending=False)\n",
            "\n",
            "plt.figure(figsize=(9, 5))\n",
            "sns.barplot(data=coef_df, x='Coefficient', y='Feature', palette='vlag')\n",
            "plt.title('Logistic Regression Feature Coefficients', fontweight='bold')\n",
            "plt.xlabel('Coefficient Value (Impact on Log-Odds of Treatment)')\n",
            "plt.tight_layout()\n",
            "plt.show()"
        ]
    }
]

nb['cells'].extend(lr_cells)

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=2)

print("Successfully added Logistic Regression section to MENTAL_HEALTH_new.ipynb!")
