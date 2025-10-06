#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec 10 16:48:49 2024

@author: bostynburris
"""

import pandas as pd

# creating data frame using output_file.csv and checking first few rows
df = pd.read_csv('output_file.csv')
print(df.head())

# removing credit history age and type of loan as requested
df = df.drop(columns=['Credit_History_Age', 'Type_of_Loan'])

# removing these for later because they are not significant for what we are
# trying to solve and prevent us from using GridSearch without creating boolean
# values for every possible ID, Customer ID, and month
df = df.drop(columns=['ID', 'Customer_ID', 'Month', 'Monthly_Balance'])

# printing categorical variables to check how many option there are for each
# need to make sure there arent too many possibilities for each so the models 
# are able to run without trouble.
print(df['Credit_Mix'].value_counts())
print(df['Occupation'].value_counts())
print(df['Payment_of_Min_Amount'].value_counts())
print(df['Payment_Behaviour'].value_counts())

# showing basic statistics for the columns
print(df.describe())

# checking numerical values for distribution
import matplotlib.pyplot as plt
df.hist(figsize=(12, 10), bins=30)
plt.tight_layout()  
plt.show()

# checking how many null values are in each of the columns
print(df.isnull().sum())

import seaborn as sns
import matplotlib.pyplot as plt

# shows distribution of Annual Income accross the data set
#
# plot shows that there is a much larger count of lower incomes 
# than high incomes and the spread is much larger for the low incomes
sns.histplot(df['Annual_Income'])
sns.boxplot(x=df['Annual_Income'])
plt.show()

# fill missing categorical values with the mode so that there are no null values
df['Occupation'].fillna(df['Occupation'].mode()[0], inplace=True)
df['Payment_of_Min_Amount'].fillna(df['Payment_of_Min_Amount'].mode()[0], inplace=True)

# fill missing numerical values with the median for no null values
df['Annual_Income'].fillna(df['Annual_Income'].median(), inplace=True)
df['Monthly_Inhand_Salary'].fillna(df['Monthly_Inhand_Salary'].median(), inplace=True)

# creating boolean values for categoricl values other than credit mix
# since credit mix is the target variable
df = pd.get_dummies(df, columns=['Occupation', 'Payment_of_Min_Amount', 'Payment_Behaviour'], drop_first=True)

from sklearn.preprocessing import StandardScaler

# creating a variable to be able to make adjustments to only numerical columns
numerical_columns = ['Age', 'Annual_Income', 'Monthly_Inhand_Salary', 'Num_Bank_Accounts', 'Num_Credit_Card', 
                     'Outstanding_Debt', 'Credit_Utilization_Ratio', 'Num_Credit_Inquiries', 'Num_of_Loan', 'Delay_from_due_date']

# scales the variables so the different numerical columns are on a similar scale
# for accurate analysis
scaler = StandardScaler()
df[numerical_columns] = scaler.fit_transform(df[numerical_columns])

from sklearn.model_selection import GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report

# target variable credix mix defined for training and test sets
X = df.drop(columns=['Credit_Mix'])
y = df['Credit_Mix']

from sklearn.model_selection import train_test_split

# fill any null values in the numerical columns with the respective median of 
# each column
df[numerical_columns] = df[numerical_columns].fillna(df[numerical_columns].median())

# remove outliers using quartiles
Q1 = df[numerical_columns].quantile(0.25)
Q3 = df[numerical_columns].quantile(0.75)
IQR = Q3 - Q1
df = df[~((df[numerical_columns] < (Q1 - 1.5 * IQR)) | (df[numerical_columns] > (Q3 + 1.5 * IQR))).any(axis=1)]

# create training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# creating base desiion tree model
dt = DecisionTreeClassifier(random_state=42)

# creating hyperparameters for fine tuning to find the best model
param_grid = {
    'max_depth': [None, 10, 20, 30],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

grid_search = GridSearchCV(estimator=dt, param_grid=param_grid, cv=5, scoring='accuracy', n_jobs=-1, verbose=1)


# fitting model to training data
grid_search.fit(X_train, y_train)
# finding the best model after fine tuning using the hyperparameters
best_dt_model = grid_search.best_estimator_

# creating a variable for the best model found using the hyperparameters
y_pred_dt = best_dt_model.predict(X)
# printing the accuracy report for the best model found
print(classification_report(y, y_pred_dt))

# check training set accuracy score
train_accuracy = best_dt_model.score(X_train, y_train)
print(train_accuracy)

# check test set accuracy score for comparrison2
test_accuracy = best_dt_model.score(X_test, y_test)
print(test_accuracy)

# Comparing the training accuracy to the test accuracy tells us if there is 
# overfitting in the model. The traiining accuracy of 1.0 is slightly higher
# than the test accuracy of 0.95, which is to be expected and tells us there 
# is a low amount of overfitting going on in the model. Although there is 
# overfitting in the model, a drop of 0.05 is slight and a test acuracy of 
# 0.950 still tells us this is a very accurate model with slight generalization
# to unseen data.

from sklearn.neural_network import MLPClassifier

# replacing values that are nan with median of each numerical column so
# the model can run
X_train[numerical_columns].fillna(df[numerical_columns].median(), inplace=True)
X_test[numerical_columns].fillna(df[numerical_columns].median(), inplace=True)

# check for null values after replacing values
print(X_train.isnull().sum())
print(X_test.isnull().sum())

# still had some remaining null values so removed remaining rows to be 
# able to run the neural network
X_train_clean = X_train.dropna()
y_train_clean = y_train[X_train_clean.index]
X_test_clean = X_test.dropna()
y_test_clean = y_test[X_test_clean.index]

# checking again after cleaning to make sure there are 0 nulls across data
print(X_train_clean.isnull().sum())
print(X_test_clean.isnull().sum())  

# null values cleared, now can run the cleaned training set
nn_model = MLPClassifier(random_state=42, max_iter=1000)
nn_model.fit(X_train_clean, y_train_clean)

# predict on the test data
y_pred_nn = nn_model.predict(X_test_clean)
print(classification_report(y_test_clean, y_pred_nn))

# neural network using training set
train_accuracy_nn = nn_model.score(X_train_clean, y_train_clean)
print(train_accuracy_nn)

# neural network using test set
test_accuracy_nn = nn_model.score(X_test_clean, y_test_clean)
print(test_accuracy_nn)

# making hyperparameters for neural network
param_grid = {
    'hidden_layer_sizes': [(100,), (50, 50)],
    'activation': ['relu'],
    'solver': ['adam'],
    'alpha': [0.0001, 0.001],
    'max_iter': [200, 500]
}

# Set up GridSearchCV to search over the parameter grid
grid_search_nn = GridSearchCV(estimator=nn_model, param_grid=param_grid, cv=5, scoring='accuracy', n_jobs=-1, verbose=1)

# fitting grid search to training set
grid_search_nn.fit(X_train_clean, y_train_clean)

# finding best model after hyperparameter tuning
best_nn_model = grid_search_nn.best_estimator_

# printing the best parameters found
print(grid_search_nn.best_params_)

# predicting using the best model found
y_pred_nn = best_nn_model.predict(X_test_clean)

# check accuracy of best model found
print(classification_report(y_test_clean, y_pred_nn))

# check accuracy of training set
train_accuracy_nn = best_dt_model.score(X_train_clean, y_train_clean)
print(train_accuracy_nn)

# check accuracy of test set
test_accuracy_nn = best_dt_model.score(X_test_clean, y_test_clean)
print(test_accuracy_nn)

# Similar to checking the accuracy of the decision tree model, we find that the
# training set accuracy is 1.0 and the test set accuracy is 0.954. This 
# says that while there is slight overfitting occuring, it is not enough to 
# discredit th model and tells us that this is a reliable model to predict 
# future data.