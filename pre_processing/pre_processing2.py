import pandas as pd

# Load CSV File
df = pd.read_csv('datasets/combined_person_vehicle.csv')

# Removes unknown road surface types (category 9)
df = df[df['ROAD_SURFACE_TYPE'].isin([1, 2, 3])]
    # 1 Paved 
    # 2 Unpaved 
    # 3 Gravel

# Combines SPEED_ZONE categories
df['SPEED_CATEGORY'] = df['SPEED_ZONE'].map({
    30: 1, 40: 1,                   # <50
    50: 2, 60: 2, 70: 2, 75: 2,     # 50-75
    80: 3, 90: 3, 100: 3, 110: 3,   # 80-110
    777: 4, 888: 2, 999: 2          # Others, Unknown
})

# Combines ACCIDENT_TYPE categories
df['ACCIDENT_CATEGORY'] = df['ACCIDENT_TYPE'].map({
    1: 1, 2: 1, 3: 1,           # with vehicle, person, animal
    4: 2, 5: 2,                 # with object
    6: 3, 7: 3, 8: 3, 9: 3      # no collision / other accident
})

# Drop empty rows
df = df.dropna(subset = ['ACCIDENT_TYPE', 'ACCIDENT_CATEGORY'])

# Write to new CSV
df.to_csv("combined_person_vehicle2.csv", index = False)