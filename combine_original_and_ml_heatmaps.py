import json
import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

nb_path = "MENTAL_HEALTH_new.ipynb"

def code_cell(source_lines):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source_lines
    }

def md_cell(source_lines):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source_lines
    }

cells = []

# ==============================================================================
# PART 1: ORIGINAL USER DATA ANALYTICS & EDA (ALL 46 CELLS PRESERVED)
# ==============================================================================

# Cell 1: Imports
cells.append(code_cell([
    "import numpy as np\n",
    "import pandas as pd\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "import plotly.express as px\n",
    "import warnings\n",
    "warnings.filterwarnings('ignore')\n"
]))

# Cell 2: Section header
cells.append(md_cell(["# PART 1: EXPLORATORY DATA ANALYSIS & ANALYTICS"]))

# Cell 3: Load CSV
cells.append(code_cell([
    "# Auto-detect: Colab vs Local\n",
    "import os\n",
    "if os.path.exists('/content/Mental_Health.csv'):\n",
    "    filepath = '/content/Mental_Health.csv'\n",
    "elif os.path.exists('/content/Mental_Health(1).csv'):\n",
    "    filepath = '/content/Mental_Health(1).csv'\n",
    "else:\n",
    "    filepath = 'Mental_Health.csv'\n",
    "\n",
    "df = pd.read_csv(filepath)\n",
    "df.head()\n"
]))

# Cell 4: head
cells.append(code_cell(["df.head()\n"]))

# Cell 5: index
cells.append(code_cell(["df.index\n"]))

# Cell 6: columns
cells.append(code_cell(["df.columns\n"]))

# Cell 7: info
cells.append(code_cell(["df.info()\n"]))

# Cell 8: describe
cells.append(code_cell(["df.describe().reset_index()\n"]))

# Cell 9: size
cells.append(code_cell(["df.size\n"]))

# Cell 10: count
cells.append(code_cell(["df.count()\n"]))

# Cell 11: isnull
cells.append(code_cell(["df.isnull().sum()\n"]))

# Cell 12: timestamp unique
cells.append(code_cell(["df.TIMESTAMP.unique()\n"]))

# Cell 13: country unique
cells.append(code_cell(["df.COUNTRY.unique()\n"]))

# Cell 14: country value_counts
cells.append(code_cell(["df['COUNTRY'].value_counts()\n"]))

# Cell 15: country nunique
cells.append(code_cell(["df.COUNTRY.nunique()\n"]))

# Cell 16: age nunique
cells.append(code_cell(["df.AGE.nunique()\n"]))

# Cell 17: Age by Country barplot
cells.append(code_cell([
    "plt.figure(figsize=(12,5))\n",
    "sns.barplot(x='COUNTRY', y='AGE', data=df, hue='GENDER', errorbar=None)\n",
    "plt.title('Age Distribution by Country')\n",
    "plt.show()\n"
]))

# Cell 18: groupby country age sum
cells.append(code_cell([
    "age_by_country = df.groupby('COUNTRY')['AGE'].sum().reset_index()\n",
    "age_by_country = age_by_country.sort_values(by=['AGE'], ascending=False).reset_index()\n",
    "age_by_country\n"
]))

# Cell 19: barplot age by country
cells.append(code_cell([
    "sns.barplot(data=age_by_country, x='COUNTRY', y='AGE', hue='COUNTRY',\n",
    "            palette=['blue', 'green', 'red', 'purple', 'orange', 'brown'], legend=False)\n",
    "plt.title('Age Distribution by Country')\n",
    "plt.show()\n"
]))

# Cell 20: groupby country gender age
cells.append(code_cell([
    "df.groupby(['COUNTRY', 'GENDER'])['AGE'].sum().reset_index().sort_values(by=['COUNTRY'])\n"
]))

# Cell 21: pie chart
cells.append(code_cell([
    "# Pie chart for Gender distribution\n",
    "fig = px.pie(df, names='GENDER', title='Distribution of Gender')\n",
    "fig.show()\n"
]))

# Cell 22: markdown - top 5
cells.append(md_cell(["## Top 5 Countries Affected by Mental Health"]))

# Cell 23: top 5 affected
cells.append(code_cell([
    "affected = df[df['MENTAL_HEALTH_AFFECT'] == 'Yes'].groupby('COUNTRY').size().reset_index(name='AFFECTED_COUNT')\n",
    "affected = affected.sort_values(by='AFFECTED_COUNT', ascending=False).head(5)\n",
    "affected\n"
]))

# Cell 24: barplot top 5
cells.append(code_cell([
    "sns.barplot(data=affected, x='COUNTRY', y='AFFECTED_COUNT', hue='COUNTRY', palette='viridis', legend=False)\n",
    "plt.title('Top 5 Countries Most Affected by Mental Health Issues')\n",
    "plt.xticks(rotation=45)\n",
    "plt.tight_layout()\n",
    "plt.show()\n"
]))

# Cell 25: markdown
cells.append(md_cell(["**Affected patients from particular country**"]))

# Cell 26: groupby country gender mental health
cells.append(code_cell([
    "df1 = df.groupby(['COUNTRY','GENDER'])['MENTAL_HEALTH_AFFECT'].value_counts().reset_index()\n",
    "df1 = df1.sort_values(by='MENTAL_HEALTH_AFFECT', ascending=False)\n",
    "df1\n"
]))

# Cell 27: markdown
cells.append(md_cell(["**Affected patients from particular country**"]))

# Cell 28: filter Yes
cells.append(code_cell([
    "df2 = df1[df1['MENTAL_HEALTH_AFFECT'] == 'Yes']\n",
    "df2\n"
]))

# Cell 29: barplot affected by country gender
cells.append(code_cell([
    "sns.barplot(data=df2, x='COUNTRY', y='count', hue='GENDER', palette=['red','green','blue'])\n",
    "plt.title('Affected Patients from Particular Country')\n",
    "plt.xticks(rotation=45)\n",
    "plt.tight_layout()\n",
    "plt.show()\n"
]))

# Cell 30: markdown
cells.append(md_cell(["**Percentages of Male and Female**"]))

# Cell 31: pie chart gender ratio
cells.append(code_cell([
    "A = df2.groupby('GENDER').size().plot(kind='pie', title='Gender Ratio', autopct='%1.1f%%')\n",
    "A\n"
]))

# Cell 32: male count
cells.append(code_cell([
    "int(df[df.GENDER == 'Male'].value_counts().sum())\n"
]))

# Cell 33: female count
cells.append(code_cell([
    "int(df[df.GENDER == 'Female'].value_counts().sum())\n"
]))

# Cell 34: markdown
cells.append(md_cell(["**Family History**"]))

# Cell 35: family history groupby
cells.append(code_cell([
    "test = df.groupby(['COUNTRY','MENTAL_HEALTH_AFFECT'])['FAMILY_HISTORY'].value_counts().reset_index()\n",
    "test = test.sort_values(by='count', ascending=False)\n",
    "test\n"
]))

# Cell 36: family history barplot
cells.append(code_cell([
    "sns.barplot(data=test, x='FAMILY_HISTORY', y='count', hue='MENTAL_HEALTH_AFFECT',\n",
    "            palette=['red','green','blue'], errorbar=None)\n",
    "plt.title('Family History')\n",
    "plt.show()\n"
]))

# Cell 37: filter family yes
cells.append(code_cell([
    "family = test[test['FAMILY_HISTORY'] == 'Yes']\n",
    "family\n"
]))

# Cell 38: boxplot family
cells.append(code_cell([
    "sns.boxplot(data=family, x='count')\n",
    "plt.show()\n"
]))

# Cell 39: markdown
cells.append(md_cell(["**Benefit**"]))

# Cell 40: treatment groupby
cells.append(code_cell([
    "treatment = df.groupby(['COUNTRY','TREATMENT','AGE'])['BENEFIT'].value_counts().reset_index()\n",
    "treatment = treatment.sort_values(by=['count','TREATMENT'], ascending=False)\n",
    "treatment\n"
]))

# Cell 41: benefit barplot
cells.append(code_cell([
    "sns.barplot(data=treatment, x='BENEFIT', y='count', hue='BENEFIT',\n",
    "            errorbar=None, palette=['green','blue','red'], legend=False)\n",
    "plt.title('Benefit')\n",
    "plt.show()\n"
]))

# Cell 42: filter benefit yes
cells.append(code_cell([
    "d_yes = treatment[treatment['BENEFIT'] == 'Yes'].reset_index()\n",
    "d_yes\n"
]))

# Cell 43: benefit by country barplot
cells.append(code_cell([
    "plt.figure(figsize=(8,5))\n",
    "sns.barplot(data=d_yes, x='COUNTRY', y='count', hue='COUNTRY',\n",
    "            palette=['red','green','blue','yellow','brown','black'],\n",
    "            errorbar=None, legend=False)\n",
    "plt.title('Benefit')\n",
    "plt.xticks(rotation=45)\n",
    "plt.tight_layout()\n",
    "plt.show()\n"
]))

# Cell 44: boxplot benefit
cells.append(code_cell([
    "sns.boxplot(data=d_yes, x='count', color='red')\n",
    "plt.show()\n"
]))

# Cell 45: displot age gender mental health
cells.append(code_cell([
    "sns.displot(data=df,\n",
    "            x='AGE',\n",
    "            kind='hist',\n",
    "            row='GENDER',\n",
    "            col='MENTAL_HEALTH_AFFECT',\n",
    "            height=3,\n",
    "            aspect=1.5,\n",
    "            color='blue')\n",
    "plt.show()\n"
]))

# Cell 46: displot age gender benefit
cells.append(code_cell([
    "sns.displot(data=df, x='AGE',\n",
    "            kind='hist',\n",
    "            hue='GENDER',\n",
    "            col='BENEFIT')\n",
    "plt.show()\n"
]))

# ==============================================================================
# PART 2: MACHINE LEARNING MODELS WITH DEDICATED SECTION-BY-SECTION HEATMAPS
# ==============================================================================

cells.append(md_cell([
    "---\n",
    "# PART 2: MACHINE LEARNING MODEL PIPELINE & DEDICATED HEATMAPS\n",
    "Data Preprocessing, Train-Test Split, and Model Evaluations"
]))

# Data Preprocessing
cells.append(code_cell([
    "from sklearn.model_selection import train_test_split\n",
    "from sklearn.preprocessing import LabelEncoder, StandardScaler\n",
    "from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report\n",
    "\n",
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
    "print(f'Preprocessing Completed! Train: {X_train_scaled.shape}, Test: {X_test_scaled.shape}')\n"
]))

# Dataset Feature Correlation Heatmap
cells.append(md_cell(["### Feature Correlation Matrix Heatmap"]))
cells.append(code_cell([
    "plt.figure(figsize=(10, 7))\n",
    "corr = df_ml.corr()\n",
    "mask = np.triu(np.ones_like(corr, dtype=bool))\n",
    "sns.heatmap(corr, mask=mask, cmap='coolwarm', annot=True, fmt='.2f', linewidths=0.5)\n",
    "plt.title('Dataset Feature Correlation Heatmap Matrix', fontsize=14, fontweight='bold')\n",
    "plt.tight_layout()\n",
    "plt.show()\n"
]))

# Model definitions for section-by-section insertion
models_info = [
    {
        "name": "Logistic Regression Classifier",
        "key": "lr",
        "color": "Blues",
        "code": "from sklearn.linear_model import LogisticRegression\nmodel_lr = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)\nmodel_lr.fit(X_train_scaled, y_train)\ny_pred_lr = model_lr.predict(X_test_scaled)\ny_prob_lr = model_lr.predict_proba(X_test_scaled)[:, 1]\nprint('=== LOGISTIC REGRESSION EVALUATION ===')\nprint(f'Accuracy:  {accuracy_score(y_test, y_pred_lr):.4f}')\nprint(f'F1 Score:  {f1_score(y_test, y_pred_lr, zero_division=0):.4f}')\nprint(f'ROC AUC:   {roc_auc_score(y_test, y_prob_lr):.4f}')\n"
    },
    {
        "name": "Decision Tree Classifier",
        "key": "dt",
        "color": "Greens",
        "code": "from sklearn.tree import DecisionTreeClassifier\nmodel_dt = DecisionTreeClassifier(random_state=42)\nmodel_dt.fit(X_train_scaled, y_train)\ny_pred_dt = model_dt.predict(X_test_scaled)\ny_prob_dt = model_dt.predict_proba(X_test_scaled)[:, 1]\nprint('=== DECISION TREE EVALUATION ===')\nprint(f'Accuracy:  {accuracy_score(y_test, y_pred_dt):.4f}')\nprint(f'F1 Score:  {f1_score(y_test, y_pred_dt, zero_division=0):.4f}')\nprint(f'ROC AUC:   {roc_auc_score(y_test, y_prob_dt):.4f}')\n"
    },
    {
        "name": "K-Nearest Neighbors (KNN) Classifier",
        "key": "knn",
        "color": "Purples",
        "code": "from sklearn.neighbors import KNeighborsClassifier\nmodel_knn = KNeighborsClassifier(n_neighbors=5)\nmodel_knn.fit(X_train_scaled, y_train)\ny_pred_knn = model_knn.predict(X_test_scaled)\ny_prob_knn = model_knn.predict_proba(X_test_scaled)[:, 1]\nprint('=== KNN EVALUATION ===')\nprint(f'Accuracy:  {accuracy_score(y_test, y_pred_knn):.4f}')\nprint(f'F1 Score:  {f1_score(y_test, y_pred_knn, zero_division=0):.4f}')\nprint(f'ROC AUC:   {roc_auc_score(y_test, y_prob_knn):.4f}')\n"
    },
    {
        "name": "Naive Bayes Classifier",
        "key": "nb",
        "color": "GnBu",
        "code": "from sklearn.naive_bayes import GaussianNB\nmodel_nb = GaussianNB()\nmodel_nb.fit(X_train_scaled, y_train)\ny_pred_nb = model_nb.predict(X_test_scaled)\ny_prob_nb = model_nb.predict_proba(X_test_scaled)[:, 1]\nprint('=== NAIVE BAYES EVALUATION ===')\nprint(f'Accuracy:  {accuracy_score(y_test, y_pred_nb):.4f}')\nprint(f'F1 Score:  {f1_score(y_test, y_pred_nb, zero_division=0):.4f}')\nprint(f'ROC AUC:   {roc_auc_score(y_test, y_prob_nb):.4f}')\n"
    },
    {
        "name": "Support Vector Machine (SVC)",
        "key": "svc",
        "color": "YlGnBu",
        "code": "from sklearn.svm import SVC\nmodel_svc = SVC(probability=True, random_state=42)\nmodel_svc.fit(X_train_scaled, y_train)\ny_pred_svc = model_svc.predict(X_test_scaled)\ny_prob_svc = model_svc.predict_proba(X_test_scaled)[:, 1]\nprint('=== SUPPORT VECTOR MACHINE EVALUATION ===')\nprint(f'Accuracy:  {accuracy_score(y_test, y_pred_svc):.4f}')\nprint(f'F1 Score:  {f1_score(y_test, y_pred_svc, zero_division=0):.4f}')\nprint(f'ROC AUC:   {roc_auc_score(y_test, y_prob_svc):.4f}')\n"
    },
    {
        "name": "Random Forest Classifier",
        "key": "rf",
        "color": "Oranges",
        "code": "from sklearn.ensemble import RandomForestClassifier\nmodel_rf = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)\nmodel_rf.fit(X_train_scaled, y_train)\ny_pred_rf = model_rf.predict(X_test_scaled)\ny_prob_rf = model_rf.predict_proba(X_test_scaled)[:, 1]\nprint('=== RANDOM FOREST EVALUATION ===')\nprint(f'Accuracy:  {accuracy_score(y_test, y_pred_rf):.4f}')\nprint(f'F1 Score:  {f1_score(y_test, y_pred_rf, zero_division=0):.4f}')\nprint(f'ROC AUC:   {roc_auc_score(y_test, y_prob_rf):.4f}')\n"
    },
    {
        "name": "Gradient Boosting Classifier",
        "key": "gb",
        "color": "Reds",
        "code": "from sklearn.ensemble import GradientBoostingClassifier\nmodel_gb = GradientBoostingClassifier(random_state=42)\nmodel_gb.fit(X_train_scaled, y_train)\ny_pred_gb = model_gb.predict(X_test_scaled)\ny_prob_gb = model_gb.predict_proba(X_test_scaled)[:, 1]\nprint('=== GRADIENT BOOSTING EVALUATION ===')\nprint(f'Accuracy:  {accuracy_score(y_test, y_pred_gb):.4f}')\nprint(f'F1 Score:  {f1_score(y_test, y_pred_gb, zero_division=0):.4f}')\nprint(f'ROC AUC:   {roc_auc_score(y_test, y_prob_gb):.4f}')\n"
    },
    {
        "name": "XGBoost Classifier",
        "key": "xgb",
        "color": "YlOrBr",
        "code": "import xgboost as xgb\nmodel_xgb = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)\nmodel_xgb.fit(X_train_scaled, y_train)\ny_pred_xgb = model_xgb.predict(X_test_scaled)\ny_prob_xgb = model_xgb.predict_proba(X_test_scaled)[:, 1]\nprint('=== XGBOOST EVALUATION ===')\nprint(f'Accuracy:  {accuracy_score(y_test, y_pred_xgb):.4f}')\nprint(f'F1 Score:  {f1_score(y_test, y_pred_xgb, zero_division=0):.4f}')\nprint(f'ROC AUC:   {roc_auc_score(y_test, y_prob_xgb):.4f}')\n"
    }
]

for m in models_info:
    name = m["name"]
    key = m["key"]
    color = m["color"]
    
    # Section Header
    cells.append(md_cell(["---\n", f"## Model: {name}"]))
    
    # Training code cell
    cells.append(code_cell([m["code"]]))
    
    # Dedicated Confusion Matrix Heatmap cell
    cells.append(md_cell([f"### {name} - Dedicated Confusion Matrix Heatmap"]))
    
    hm_code = f"""cm_{key} = confusion_matrix(y_test, y_pred_{key})
plt.figure(figsize=(6, 4.5))
sns.heatmap(cm_{key}, annot=True, fmt='d', cmap='{color}', xticklabels=['No Treatment', 'Treatment'], yticklabels=['No Treatment', 'Treatment'])
plt.title('{name} Confusion Matrix Heatmap', fontweight='bold')
plt.xlabel('Predicted Label')
plt.ylabel('Actual Label')
plt.tight_layout()
plt.show()\n"""

    cells.append(code_cell([hm_code]))

# Overall Model Comparison Heatmap
cells.append(md_cell(["---\n", "# OVERALL MODEL PERFORMANCE METRICS COMPARISON HEATMAP"]))

summary_code = """comparison_metrics = [
    {'Model': 'Logistic Regression', 'Accuracy': accuracy_score(y_test, y_pred_lr), 'F1-Score': f1_score(y_test, y_pred_lr, zero_division=0), 'ROC-AUC': roc_auc_score(y_test, y_prob_lr)},
    {'Model': 'Decision Tree', 'Accuracy': accuracy_score(y_test, y_pred_dt), 'F1-Score': f1_score(y_test, y_pred_dt, zero_division=0), 'ROC-AUC': roc_auc_score(y_test, y_prob_dt)},
    {'Model': 'KNN', 'Accuracy': accuracy_score(y_test, y_pred_knn), 'F1-Score': f1_score(y_test, y_pred_knn, zero_division=0), 'ROC-AUC': roc_auc_score(y_test, y_prob_knn)},
    {'Model': 'Naive Bayes', 'Accuracy': accuracy_score(y_test, y_pred_nb), 'F1-Score': f1_score(y_test, y_pred_nb, zero_division=0), 'ROC-AUC': roc_auc_score(y_test, y_prob_nb)},
    {'Model': 'SVC', 'Accuracy': accuracy_score(y_test, y_pred_svc), 'F1-Score': f1_score(y_test, y_pred_svc, zero_division=0), 'ROC-AUC': roc_auc_score(y_test, y_prob_svc)},
    {'Model': 'Random Forest', 'Accuracy': accuracy_score(y_test, y_pred_rf), 'F1-Score': f1_score(y_test, y_pred_rf, zero_division=0), 'ROC-AUC': roc_auc_score(y_test, y_prob_rf)},
    {'Model': 'Gradient Boosting', 'Accuracy': accuracy_score(y_test, y_pred_gb), 'F1-Score': f1_score(y_test, y_pred_gb, zero_division=0), 'ROC-AUC': roc_auc_score(y_test, y_prob_gb)},
    {'Model': 'XGBoost', 'Accuracy': accuracy_score(y_test, y_pred_xgb), 'F1-Score': f1_score(y_test, y_pred_xgb, zero_division=0), 'ROC-AUC': roc_auc_score(y_test, y_prob_xgb)}
]

comp_df = pd.DataFrame(comparison_metrics).set_index('Model')
plt.figure(figsize=(9, 5))
sns.heatmap(comp_df, annot=True, fmt='.3f', cmap='YlGnBu', linewidths=1)
plt.title('All Machine Learning Models Performance Comparison Heatmap', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()
"""

cells.append(code_cell([summary_code]))

# Save Notebook
nb_data = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.13.0",
            "mimetype": "text/x-python",
            "file_extension": ".py"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

with open(nb_path, "w", encoding="utf-8") as f:
    json.dump(nb_data, f, indent=2, ensure_ascii=False)

print(f"Combined original EDA (46 cells) + ML Pipeline & dedicated heatmaps into {nb_path}!")

# Execute notebook to pre-render outputs
with open(nb_path, "r", encoding="utf-8") as f:
    nb_obj = nbformat.read(f, as_version=4)

ep = ExecutePreprocessor(timeout=600, kernel_name='python3')
try:
    ep.preprocess(nb_obj, {'metadata': {'path': '.'}})
    with open(nb_path, "w", encoding="utf-8") as f:
        nbformat.write(nb_obj, f)
    print("SUCCESS: Notebook executed completely! All original plots & model heatmaps are saved.")
except Exception as e:
    print("Notebook execution error:", e)
