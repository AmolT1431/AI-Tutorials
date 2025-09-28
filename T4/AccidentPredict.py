from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

# Step 1: Define the structure of the Bayesian Network (edges)
model = DiscreteBayesianNetwork([('Rain', 'Traffic Jam'), ('Traffic Jam', 'Accident')])

# Step 2: Define the CPDs (Conditional Probability Distributions)

# P(Rain)
cpd_rain = TabularCPD(variable='Rain', variable_card=2, values=[[0.7], [0.3]])  # 70% No Rain, 30% Rain

# P(Traffic Jam | Rain) 
cpd_traffic = TabularCPD(variable='Traffic Jam', variable_card=2,
                         values=[[0.9, 0.4],  # Traffic Jam: No / Yes, conditioned on Rain: No / Yes
                                 [0.1, 0.6]],  # No Traffic Jam: No / Yes, conditioned on Rain: No / Yes
                         evidence=['Rain'],
                         evidence_card=[2])

# P(Accident | Traffic Jam)
cpd_accident = TabularCPD(variable='Accident', variable_card=2,
                           values=[[0.8, 0.1],  # No Accident, conditioned on Traffic Jam: No / Yes
                                   [0.2, 0.9]],  # Accident, conditioned on Traffic Jam: No / Yes
                           evidence=['Traffic Jam'],
                           evidence_card=[2])

# Step 3: Add CPDs to the model
model.add_cpds(cpd_rain, cpd_traffic, cpd_accident)

# Step 4: Verify the model
assert model.check_model()

# Step 5: Perform inference using Variable Elimination
inference = VariableElimination(model)

# Query: What is the probability of an accident given that it is raining?
query_result = inference.query(variables=['Accident'], evidence={'Rain': 1})
print(query_result)

# Query: What is the probability of an accident given that there is a traffic jam?
query_result_traffic = inference.query(variables=['Accident'], evidence={'Traffic Jam': 1})
print(query_result_traffic)
