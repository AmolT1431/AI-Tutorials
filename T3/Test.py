import numpy as np
import pandas as pd
from pgmpy.estimators import MaximumLikelihoodEstimator
from pgmpy.models import DiscreteBayesianNetwork  # Use DiscreteBayesianNetwork instead of BayesianNetwork
from pgmpy.inference import VariableElimination

# Load the dataset
heartDisease = pd.read_csv('./T3/h.csv')
heartDisease = heartDisease.replace('?', np.nan)  # Handle missing data (?)

# Display some sample data and attributes
print('Sample instances from the dataset are given below')
print(heartDisease.head())

print('\nAttributes and datatypes:')
print(heartDisease.dtypes)

# Define the structure of the Bayesian Network
model = DiscreteBayesianNetwork([  # Use DiscreteBayesianNetwork here
    ('age', 'heartdisease'),
    ('gender', 'heartdisease'),
    ('exang', 'heartdisease'),
    ('cp', 'heartdisease'),
    ('heartdisease', 'restecg'),
    ('heartdisease', 'chol')
])

# Learning the CPDs using Maximum Likelihood Estimators
print('\nLearning CPD using Maximum likelihood estimators...')
model.fit(heartDisease, estimator=MaximumLikelihoodEstimator)

# Perform inference
print('\nInferencing with Bayesian Network:')
HeartDiseasetest_infer = VariableElimination(model)

# Query 1: Probability of HeartDisease given evidence of restecg = 1
print('\n1. Probability of HeartDisease given evidence= restecg')
q1 = HeartDiseasetest_infer.query(variables=['heartdisease'], evidence={'restecg': 1})
print(q1)

# Query 2: Probability of HeartDisease given evidence of cp = 2
print('\n2. Probability of HeartDisease given evidence= cp')
q2 = HeartDiseasetest_infer.query(variables=['heartdisease'], evidence={'cp': 2})
print(q2)
