import pandas
'''
The following is the starting code for path2 for data reading to make your first step easier.
'dataset_2' is the clean data for path1.
'''
dataset_2 = pandas.read_csv(r"C:\Users\taluk\Downloads\Project\Project Template - ECE20875\nyc_bicycle_counts_2016.csv")
dataset_2['Brooklyn Bridge'] = pandas.to_numeric(dataset_2['Brooklyn Bridge'].replace(',','', regex=True))
dataset_2['Manhattan Bridge'] = pandas.to_numeric(dataset_2['Manhattan Bridge'].replace(',','', regex=True))
dataset_2['Queensboro Bridge'] = pandas.to_numeric(dataset_2['Queensboro Bridge'].replace(',','', regex=True))
dataset_2['Williamsburg Bridge'] = pandas.to_numeric(dataset_2['Williamsburg Bridge'].replace(',','', regex=True))
dataset_2['Williamsburg Bridge'] = pandas.to_numeric(dataset_2['Williamsburg Bridge'].replace(',','', regex=True))
# print(dataset_2.to_string()) #This line will print out your data
# ======================================================================
# Everything below this line is my own analysis (starter code above is unchanged)
# ======================================================================
import itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.metrics import r2_score, mean_squared_error, accuracy_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
# ---------------------------------------------------------------- extra cleaning
# The starter code converts the four bridge columns; 'Total' still has commas.
bridges = ['Brooklyn Bridge', 'Manhattan Bridge', 'Williamsburg Bridge', 'Queensboro Bridge']
dataset_2['Total'] = pandas.to_numeric(dataset_2['Total'].replace(',', '', regex=True))
df = dataset_2.copy()
df['Date'] = pandas.to_datetime(df['Date'] + '-2016', format='%d-%b-%Y')
print(df.describe().to_string())
print("Missing values:\n", df.isna().sum())
print("Check Total == sum of bridges:", (df[bridges].sum(axis=1) == df['Total']).all())
print("Correlation of each bridge with Total:\n", df[bridges + ['Total']].corr()['Total'])
# ------------------------------------------------------------------ Question 1
# Try every 3-bridge subset, regress Total on those 3 counts, score with 5-fold CV.
print("\n=== Q1: best 3 bridges ===")
cv = KFold(5, shuffle=True, random_state=0)
rows = []
for subset in itertools.combinations(bridges, 3):
    X, y = df[list(subset)], df['Total']
    r2 = cross_val_score(LinearRegression(), X, y, cv=cv, scoring='r2').mean()
    rmse = np.sqrt(-cross_val_score(LinearRegression(), X, y, cv=cv, scoring='neg_mean_squared_error').mean())
    rows.append((', '.join(subset), 'left out: ' + (set(bridges) - set(subset)).pop(), r2, rmse))
q1 = pandas.DataFrame(rows, columns=['Sensors', 'Left out', 'CV R2', 'CV RMSE']).sort_values('CV R2', ascending=False)
print(q1.to_string(index=False))
q1.to_csv('q1_results.csv', index=False)