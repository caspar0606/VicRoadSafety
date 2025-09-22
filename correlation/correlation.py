from sklearn.feature_selection import mutual_info_classif
import pandas as pd

data = vehicle_data = pd.read_csv('pre_processing/combined_person_vehicle2.csv')

'''Correlation'''
mi_data = data.copy()

# Select Features and Target
X = mi_data[['SEATBELT_USED', 'SEAT_CATEGORY', 'SPEED_CATEGORY', 'ACCIDENT_CATEGORY']]
Y =  mi_data['SERIOUS_INJURY']

# Compute Mutual Information 
mi = mutual_info_classif(X, Y, random_state=42) #Fixed Seed For Reproducability
mi_results = pd.Series(mi, index=X.columns)

# Print Results
print(f'Mutual Information between seatbelt usage and injury severity: {mi[0]}')
print(mi_results.sort_values(ascending=False))

#test test