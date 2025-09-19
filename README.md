# Elements of Data Processing - Assignment 2 - W05G03

## Overview

The project is structured into the following core components:

- Data Pre-processing 
- Data Insights
- Correlation Analysis
- Supervised Machine Learning (SML)
- Clustering (Unsupervised Learning)

---

## Requirements

To run the tasks in this project, install the following Python libraries:

```bash
pip install pandas matplotlib scikit-learn kmodes
```

---

## Executing Python Files

Run tasks from the root path with the following command: python task/task.py.

For example: python pre_processing/pre_processing.py

---

## 1. Data Pre-processing

Pre-processing steps are applied to clean and transform the data before modeling. Tasks include:

- Handling missing values
- Encoding categorical variables
- Merging Datasets

**Tools Used**: Pandas

---

## 2. Data Insights

In this phase, we perform Exploratory Data Analysis (EDA) to understand the structure and nature of the data. Key tasks include:

- Summary statistics
- Distribution plots
- Outlier detection
- Missing value analysis

**Tools Used**: Pandas, Matplotlib

---

## 3. Correlation

This step involves exploring relationships between variables using Mutual Information:

- Identify strongly correlated features.
- Guide feature selection for modeling.

**Tools Used**: Pandas, Matplotlib

---

## 4. Supervised Machine Learning (SML)

This section involves building and evaluating predictive models for classification or regression tasks, depending on the dataset.

**Steps:**

- Splitting the dataset into training and testing sets
- Model selection (e.g., Logistic Regression, Random Forest, SVM)
- Evaluation using metrics such as accuracy, precision, recall, and F1-score

**Tools Used**: Sklearn, Pandas, Matplotlib

---

## 5. Clustering (Unsupervised Learning)

This section applies unsupervised learning to uncover hidden groupings among vehicle occupants involved in road crashes. The goal is to identify meaningful clusters that share similar demographic, behavioral, and contextual characteristics — which can reveal distinct risk profiles.

**Key Steps:**
- Feature Preparation: Categorical and numerical variables were cleaned, encoded, and scaled. Age was bucketed into four broader groups for clarity.
- Clustering Algorithm: K-Prototypes was selected for its ability to handle mixed data types (categorical + numerical).
- Optimal Cluster Selection: The Elbow Method was used to determine the most appropriate number of clusters based on clustering cost.
-Cluster Profiling: Cluster-specific insights were generated using visualizations (age/sex distribution and serious injury rate) and descriptive statistics.

**Tools and Libraries:** Pandas, Matplotlib, Scikit-learn (Sklearn), Kmodes (K-Prototypes)
