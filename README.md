💳 American Express Default Prediction Using Apache Spark ML
Predicting customer credit default risk using machine learning and Apache Spark MLlib.

PythonSparkMachine LearningStatus

📖 Project Overview
This project develops and evaluates multiple machine learning models to predict customer credit default risk using the American Express Default Prediction dataset.

The objective is to identify customers who are most likely to default based on historical payment behavior, balances, spending trends, and delinquency indicators.

Using Apache Spark MLlib, multiple classification algorithms were trained, tuned, and compared to determine the most effective model for large-scale credit risk prediction.

🎯 Business Problem
Financial institutions need to identify high-risk customers before defaults occur.

Accurate default prediction can help:

✅ Reduce credit losses
✅ Improve risk management strategies
✅ Support lending decisions
✅ Prioritize collection efforts
✅ Optimize customer risk assessment

The goal of this project is to predict whether a customer will:

Target	Meaning
0	Customer paid
1	Customer defaulted
🏗️ Project Workflow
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
📊 Dataset
Source
American Express Default Prediction Dataset (Kaggle)

Features Include
💰 Payment History

📈 Spending Patterns

💳 Account Balances

⚠️ Delinquency Indicators

📉 Credit Utilization Metrics

Examples of feature families:

Feature Group	Description
P_*	Payment Features
B_*	Balance Features
D_*	Delinquency Features
R_*	Risk Features
S_*	Statement Features
🤖 Models Evaluated
1️⃣ Logistic Regression
How it works:
Combines feature weights to estimate the probability of default.

Strengths
Fast
Simple
Highly interpretable
2️⃣ Decision Tree
How it works:
Uses a sequence of yes/no decisions to classify customers.

Strengths
Easy to explain
Visual decision-making process
3️⃣ Random Forest
How it works:
Builds many decision trees and lets them vote on the prediction.

Strengths
Reduces overfitting
Strong predictive performance
4️⃣ Gradient-Boosted Trees (GBT)
How it works:
Builds trees sequentially, with each tree correcting errors from the previous ones.

Strengths
High predictive accuracy
Captures complex patterns
⚙️ Hyperparameter Tuning
Two tuning approaches were evaluated.

🔄 CrossValidator (CV)
✅ More reliable

✅ Uses 3-fold cross validation

❌ Slower training

⚡ TrainValidationSplit (TVS)
✅ Faster training

✅ 80/20 validation split

❌ Slightly less robust

📏 Evaluation Metrics
Metric	Simple Explanation
Accuracy	How often the model is correct
Precision	How often a default prediction is correct
Recall	How many actual defaults were detected
F1 Score	Balance between Precision and Recall
AUC	How well the model separates risky and safe customers
Why AUC?
AUC was used as the primary evaluation metric because it performs well even when the dataset is imbalanced.

AUC = 0.50 → Random guessing
AUC = 1.00 → Perfect classification
🏆 Model Performance
Model	Tuning	AUC	Precision	Recall	F1
Logistic Regression	CV	0.957	0.819	0.779	0.795
Logistic Regression	TVS	0.957	0.819	0.773	0.795
Random Forest	CV	0.950	0.792	0.775	0.783
Random Forest	TVS	0.950	0.792	0.775	0.783
GBT	CV	0.953	0.797	0.783	0.790
GBT	TVS	0.953	0.797	0.783	0.790
Decision Tree	CV	0.874	0.783	0.673	0.724
Decision Tree	TVS	0.874	0.783	0.673	0.724
🔍 Key Findings
🥇 Best Overall Model
Logistic Regression achieved the highest AUC:

AUC = 0.957

Despite being the simplest model, it outperformed more complex tree-based approaches.

🌲 Strong Ensemble Performance
Both ensemble models performed exceptionally well:

Model	AUC
Random Forest	0.950
Gradient-Boosted Trees	0.953
These models captured complex patterns while maintaining excellent predictive accuracy.

🔎 Most Interpretable Model
Decision Tree

✅ Easy to explain

✅ Transparent decision rules

✅ Business-friendly interpretation

AUC = 0.874

⏱️ Tuning Insight
TrainValidationSplit produced nearly identical model performance while requiring significantly less computation time than CrossValidator.

Takeaway
Same performance, faster tuning.

📌 Feature Importance
For tree-based models, payment-related variables consistently emerged as the strongest predictors of default risk.

Most Important Decision Tree Feature
P_2_last
This indicates that recent payment behavior is one of the strongest signals of future customer default.

🛠️ Technologies Used
Apache Spark MLlib
PySpark
Python
Pandas
NumPy
Matplotlib
Databricks
GitHub
📂 Repository Structure
amex-default-prediction-spark
│
├── Notebook/
│
├── results/
│
├── visualizations/
│
├── prep_amex.py
│
└── README.md
✅ Conclusion
This project demonstrates how Apache Spark ML can be used to solve large-scale credit risk prediction problems.

Final Model Ranking (by AUC)
🥇 Logistic Regression — 0.957

🥈 Gradient-Boosted Trees — 0.953

🥉 Random Forest — 0.950

4️⃣ Decision Tree — 0.874

The results show that ensemble methods and logistic regression are highly effective for predicting credit default, while decision trees provide greater interpretability and transparency.

👤 Author
Radhika Mehra

MS Business Analytics • California State University, Los Angeles

Areas of Interest:

Machine Learning
Predictive Analytics
Credit Risk Modeling
Data Engineering
Business Intelligence




