# Bank_Marketing_ML_Project
Task: Build a ML model to predict whether a customer will open a term deposit in a bank.

Data Set: https://www.kaggle.com/datasets/sahistapatel96/bankadditionalfullcsv
The data is related to direct marketing campaign direct marketing campaigns of a Portuguese banking institution.

Approach:
1. Conduct Exploratory Data Analysis and formulate hypotheses regarding the effect of individual variables on the target variable "y"
2. We use metrics to evaluate the model: F1 and ROC_AUC
3. Data preprocessing
4. We will train different types of models, such as Logistic regression, kNN, Decision tree, XGBoost and compare their results


Results:
| Model                       |   Train F1 |   Train ROC AUC |   Test F1 |   Test ROC AUC |
|:----------------------------|-----------:|----------------:|----------:|---------------:|
| Logistic Regression         |     0.4082 |          0.7835 |    0.4281 |         0.7939 |
| kNN                         |     0.4993 |          0.925  |    0.3957 |         0.7333 |
| kNN (GridSearchCV)          |     0.4627 |          0.9069 |    0.3828 |         0.7565 |
| Decision Tree               |     0.9766 |          0.9999 |    0.3526 |         0.6372 |
| Decision Tree (optimized)   |     0.4668 |          0.7866 |    0.4804 |         0.7948 |
| XGBoost                     |     0.4586 |          0.804  |    0.4725 |         0.8095 |
| XGBoost (Randomized Search) |     0.5427 |          0.8874 |    0.5118 |         0.8161 |
| XGBoost (Hyperopt)          |     0.5385 |          0.8983 |    0.5132 |         0.815  |
