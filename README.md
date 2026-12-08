# amex-default-prediction-spark

American Express Default Prediction Using Apache Spark ML
Overview
This project builds and evaluates multiple machine learning models to predict customer default risk using the American Express Default Prediction dataset. The objective is to identify customers who are most likely to default based on historical payment behavior, balances, and delinquency-related features.

The project was implemented using Apache Spark MLlib to demonstrate scalable machine learning workflows, model tuning, and performance evaluation on a large financial dataset.

Business Problem
Credit card issuers need to identify high-risk customers before defaults occur.

Accurate default prediction can help financial institutions:

Reduce credit losses
Improve risk management
Support lending decisions
Optimize collection strategies
Allocate resources more effectively
The goal of this project is to predict whether a customer will default (1) or remain current (0) using historical account information.

Dataset
Source: American Express Default Prediction Dataset (Kaggle)

The dataset contains customer-level financial information including:

Payment history
Account balances
Delinquency indicators
Spending behavior
Credit utilization metrics
Target Variable
Value	Meaning
0	Customer paid
1	Customer defaulted
Project Workflow
1. Data Preparation
Data cleaning
Missing value handling
Feature engineering
Feature vector assembly
Feature scaling
2. Model Development
Four Spark ML classification algorithms were trained:

Logistic Regression
Decision Tree
Random Forest
Gradient-Boosted Trees (GBT)
3. Hyperparameter Tuning
Two tuning strategies were evaluated:

CrossValidator (CV)
3-fold cross validation
More robust evaluation
Higher computational cost
TrainValidationSplit (TVS)
80/20 train-validation split
Faster training
Lower computational cost
4. Model Evaluation
Models were compared using:

AUC (Area Under the ROC Curve)
Precision
Recall
F1 Score
Accuracy
Training Time
Model Performance
Model	Tuning	AUC	Precision	Recall	F1
Logistic Regression	CV	0.957	0.819	0.779	0.795
Logistic Regression	TVS	0.957	0.819	0.773	0.795
Decision Tree	CV	0.874	0.783	0.673	0.724
Decision Tree	TVS	0.874	0.783	0.673	0.724
Random Forest	CV	0.950	0.792	0.775	0.783
Random Forest	TVS	0.950	0.792	0.775	0.783
GBT	CV	0.953	0.797	0.783	0.790
GBT	TVS	0.953	0.797	0.783	0.790
Key Findings
Best Overall Model
Logistic Regression achieved the highest AUC (0.957) and delivered the strongest overall performance.

Strong Ensemble Models
Random Forest and Gradient-Boosted Trees both achieved AUC scores above 0.95, demonstrating excellent predictive capability.

Most Interpretable Model
Decision Tree achieved an AUC of 0.874 while providing clear and explainable decision rules.

Tuning Insight
TrainValidationSplit produced nearly identical results to CrossValidator while reducing computational time significantly.

Important Features
For tree-based models, payment behavior variables were among the strongest predictors of customer default.

The most important Decision Tree feature was:

P_2_last

This suggests that recent payment activity is a strong indicator of future default risk.

Understanding the Metrics
Accuracy
Measures the percentage of correct predictions.

Precision
Of all customers predicted to default, how many actually defaulted.

Recall
Of all actual defaulters, how many were correctly identified.

F1 Score
Balances Precision and Recall.

AUC
Measures how well a model separates defaulting customers from non-defaulting customers.

AUC was used as the primary evaluation metric because it performs well even when class distributions are uneven.

Technologies Used
Apache Spark MLlib
PySpark
Python
Pandas
NumPy
Matplotlib
Databricks
GitHub
Repository Structure
amex-default-prediction-spark
│
├── Notebook/
│   ├── model_training.ipynb
│   └── analysis.ipynb
│
├── results/
│   ├── figures/
│   └── model_outputs/
│
├── visualizations/
│
├── prep_amex.py
│
└── README.md
Conclusion
This project demonstrates how Apache Spark ML can be applied to large-scale credit risk prediction problems.

While Logistic Regression achieved the best overall predictive performance, Decision Trees provided interpretability and ensemble methods such as Random Forest and Gradient-Boosted Trees delivered strong, reliable results.

Overall, the models successfully learned meaningful credit-risk patterns and demonstrated the effectiveness of Spark ML for scalable classification tasks.

