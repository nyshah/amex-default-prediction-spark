# 💳 American Express Default Prediction Using Apache Spark ML
 
Predicting customer credit default risk using machine learning and Apache Spark.
 
---
 
## 📖 Project Overview
 
This project develops and evaluates multiple machine learning models to predict customer credit default risk using the American Express Default Prediction dataset.
 
The objective is to identify customers who are most likely to default based on historical payment behavior, balances, spending trends, and delinquency indicators.
 
Using Apache Spark MLlib, multiple classification algorithms were trained, tuned, and compared to determine the most effective model for large-scale credit risk prediction.

The Notebook folder contains python files for all the teammates for their model.
The results folder contains the project results.
Visualization contains project visualizations.
 
---
 
## 🎯 Business Problem
 
Financial institutions need to identify high-risk customers before defaults occur.
 
Accurate default prediction can help:
 
- ✅ Reduce credit losses
- ✅ Improve risk management strategies
- ✅ Support lending decisions
- ✅ Prioritize collection efforts
- ✅ Optimize customer risk assessment
 
The goal of this project is to predict whether a customer will:
 
| Target | Meaning |
|----------|-----------|
| 0 | Customer paid |
| 1 | Customer defaulted |
 
---
 
## 🏗️ Project Workflow
 
```text
Raw Data
   ↓
Data Cleaning
   ↓
Feature Engineering
   ↓
Feature Assembly & Scaling
   ↓
Model Training
   ↓
Hyperparameter Tuning
   ↓
Model Evaluation
```
 
---
 
## 📊 Dataset
 
### Source
 
American Express Default Prediction Dataset (Kaggle)
 
### Features Include
 
- 💰 Payment History
- 💳 Account Balances
- 📈 Spending Patterns
- ⚠️ Delinquency Indicators
- 📉 Credit Utilization Metrics
 
Feature families include:
 
- **P_\*** = Payment features
- **B_\*** = Balance features
- **D_\*** = Delinquency features
- **R_\*** = Risk features
- **S_\*** = Statement features
 
---
 
## 🤖 Models Evaluated
 
### Logistic Regression
 
A weighted combination of features used to estimate the probability of default.
 
**Strengths**
 
- Fast
- Simple
- Highly interpretable
 
---
 
### Decision Tree
 
Uses a sequence of yes/no decisions to classify customers.
 
**Strengths**
 
- Easy to explain
- Transparent decision rules
- Business-friendly
 
---
 
### Random Forest
 
Builds many decision trees and combines their predictions through voting.
 
**Strengths**
 
- Reduces overfitting
- Strong predictive performance
- More stable than a single tree
 
---
 
### Gradient-Boosted Trees (GBT)
 
Builds trees sequentially, with each tree correcting errors from previous trees.
 
**Strengths**
 
- High predictive accuracy
- Captures complex patterns
- Strong overall performance
 
---
 
## ⚙️ Hyperparameter Tuning
 
Two tuning strategies were evaluated.
 
### 🔄 CrossValidator (CV)
 
- Uses 3-fold cross-validation
- More reliable evaluation
- Higher computational cost
 
### ⚡ TrainValidationSplit (TVS)
 
- Uses an 80/20 validation split
- Faster training
- Lower computational cost
 
---
 
## 📏 Evaluation Metrics
 
### Accuracy
 
Percentage of correct predictions.
 
### Precision
 
Of all customers predicted to default, how many actually defaulted.
 
### Recall
 
Of all actual defaulters, how many were correctly identified.
 
### F1 Score
 
Balances Precision and Recall.
 
### AUC (Area Under the ROC Curve)
 
Measures how well the model separates defaulting customers from non-defaulting customers.
 
**Why AUC?**
 
AUC remains reliable even when the dataset is imbalanced.
 
- 0.50 = Random guessing
- 0.80 = Good
- 0.90+ = Excellent
- 1.00 = Perfect
 
---
 
## 🏆 Model Performance
 
| Model | Tuning | AUC |
|---------|---------|---------|
| Logistic Regression | CV | **0.957** |
| Logistic Regression | TVS | **0.957** |
| Gradient-Boosted Trees | CV | **0.953** |
| Gradient-Boosted Trees | TVS | **0.953** |
| Random Forest | CV | **0.950** |
| Random Forest | TVS | **0.950** |
| Decision Tree | CV | **0.874** |
| Decision Tree | TVS | **0.874** |
 
---
 
## 🔍 Key Findings
 
### 🥇 Best Overall Model
 
**Logistic Regression** achieved the highest AUC:
 
**AUC = 0.957**
 
Despite being the simplest model, it outperformed more complex tree-based approaches.
 
---
 
### 🌲 Strong Ensemble Performance
 
| Model | AUC |
|---------|---------|
| Gradient-Boosted Trees | 0.953 |
| Random Forest | 0.950 |
 
Both ensemble methods achieved excellent predictive performance.
 
---
 
### 🔎 Most Interpretable Model
 
**Decision Tree**
 
- Easy to explain
- Transparent decision making
- Strong business interpretability
 
AUC = **0.874**
 
---
 
### ⏱️ Tuning Insight
 
TrainValidationSplit produced nearly identical results compared to CrossValidator while requiring significantly less training time.
 
**Takeaway:** Same performance, faster tuning.
 
---
 
### 📌 Feature Importance
 
The most important Decision Tree feature was:
 
```text
P_2_last
```
 
This suggests that recent payment behavior is one of the strongest indicators of future customer default.
 
---
 
## 🛠️ Technologies Used
 
- Apache Spark MLlib
- PySpark
- Python
- Pandas
- NumPy
- Matplotlib
- Databricks
- GitHub
 
---
 
## 📂 Repository Structure
 
```text
amex-default-prediction-spark
│
├── Notebook/
├── results/
├── visualizations/
├── prep_amex.py
└── README.md
```
 
---
 
## ✅ Conclusion
 
This project demonstrates how Apache Spark ML can be used to solve large-scale credit risk prediction problems.
 
### Final Ranking by AUC
 
| Rank | Model | AUC |
|--------|--------|--------|
| 🥇 | Logistic Regression | 0.957 |
| 🥈 | Gradient-Boosted Trees | 0.953 |
| 🥉 | Random Forest | 0.950 |
| 4️⃣ | Decision Tree | 0.874 |
 
Logistic Regression achieved the best overall predictive performance, while the Decision Tree provided the highest interpretability. Ensemble methods delivered strong, balanced results and demonstrated the effectiveness of Spark ML for large-scale classification tasks.
 
---
 

