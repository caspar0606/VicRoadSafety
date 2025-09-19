"""
pre_processing.py

This script filters, cleans, and merges accident, vehicle, and person datasets
to prepare data for analysis. The final output focuses on seatbelt usage and 
seating position of individuals involved in sedan-like vehicle crashes, aligned with 
the research question: 

    "How does seatbelt usage and seating position affect injury severity in sedan-like cars?"

---------------------------------------------------------------
Assumptions Made During Preprocessing:

1. Vehicle Type Restriction
   - Vehicles are filtered using both VEHICLE_TYPE_DESC and VEHICLE_BODY_STYLE
   - Only vehicles classified as 'Car' or 'Station Wagon' and with body styles containing
     'SED' or 'WAG' are included to ensure structural and seating similarity.

2. Seatbelt and Restraint Usage Mapping
   - Codes 1 (seatbelt worn) and 3 (child restraint worn) → mapped to 1 (worn)
   - Codes 2, 4, and 5 (not worn or not fitted) → mapped to 0 (not worn)
   - Mapped into a new binary column: SEATBELT_USED

3. Seating Position Grouping
   - SEATING_POSITION values grouped into SEAT_CATEGORY:
     • 0 = Driver (D)
     • 1 = Front passenger (CF, LF)
     • 2 = Rear/side passenger (CR, LR, OR, RR)

4. Injury Severity Encoding
   - INJ_LEVEL_DESC mapped into binary column SERIOUS_INJURY:
     • 1 = Serious injury or Fatality
     • 0 = Not injured or Other injury

5. Merging Strategy
   - person.csv was merged with vehicle.csv (filtered to sedan-like vehicles) on ACCIDENT_NO and VEHICLE_ID
   - Resulting dataset merged with accident.csv on ACCIDENT_NO for contextual attributes

---------------------------------------------------------------
Final Output:
The cleaned and merged dataset is saved as:

    combined_person_vehicle.csv

This file contains the processed features (e.g., SEATBELT_USED, SEAT_CATEGORY, SERIOUS_INJURY) 
and is ready for further analysis such as correlation testing, supervised learning, and clustering.

Author: Ray Han Cheah
"""

import pandas as pd


# === Load CSV files ===
person_df = pd.read_csv('datasets/person.csv')
vehicle_df = pd.read_csv('datasets/vehicle.csv')
accident_df = pd.read_csv('datasets/accident.csv')

# === Filter for drivers and passengers only, with valid seatbelt values ===
person_df = person_df[
    (person_df['ROAD_USER_TYPE_DESC'].isin(['Drivers', 'Passengers'])) &
    (person_df['HELMET_BELT_WORN'].isin([1, 2, 3, 4, 5]))
]

# === Map HELMET_BELT_WORN to binary: 1 = worn, 0 = not worn or not fitted ===
person_df['SEATBELT_USED'] = person_df['HELMET_BELT_WORN'].map({
    1: 1,  # Seatbelt worn
    2: 0,  # Seatbelt not worn
    3: 1,  # Child restraint worn
    4: 0,  # Child restraint not worn
    5: 0   # Restraint not fitted
})

# === Keep only valid seating positions ===
valid_positions = ['D', 'CF', 'LF', 'CR', 'LR', 'OR', 'RR']
person_df = person_df[person_df['SEATING_POSITION'].isin(valid_positions)].copy()

# === Map seat categories: 0 = driver, 1 = front, 2 = rear ===
person_df['SEAT_CATEGORY'] = person_df['SEATING_POSITION'].map({
    'D': 0,
    'CF': 1, 'LF': 1,
    'CR': 2, 'LR': 2, 'OR': 2, 'RR': 2
})

# === Map injury severity to binary scale ===
injury_order = {
    'Not injured': 0,
    'Other injury': 0,
    'Serious injury': 1,
    'Fatality': 1
}

person_df['SERIOUS_INJURY'] = person_df['INJ_LEVEL_DESC'].map(injury_order)

# === Drop any remaining NaN in key columns ===
person_df = person_df.dropna(subset=['SEATBELT_USED', 'SEAT_CATEGORY', 'SERIOUS_INJURY'])

# === Filter to include sedan-like vehicles: Car or Station Wagon types with SED/WAG body styles ===
vehicle_df['VEHICLE_BODY_STYLE'] = vehicle_df['VEHICLE_BODY_STYLE'].str.upper()
vehicle_df['VEHICLE_TYPE_DESC'] = vehicle_df['VEHICLE_TYPE_DESC'].str.upper()

sedan_like_vehicles = vehicle_df[
    (vehicle_df['VEHICLE_TYPE_DESC'].isin(['CAR', 'STATION WAGON'])) &
    (vehicle_df['VEHICLE_BODY_STYLE'].str.contains('SED|WAG', na=False))
]

# === Merge person with filtered sedan-like vehicles ===
person_vehicle = pd.merge(
    person_df,
    sedan_like_vehicles,
    on=['ACCIDENT_NO', 'VEHICLE_ID'],
    how='inner'
)

# === Merge with accident table to enrich context (e.g., speed zone) ===
final_df = pd.merge(
    person_vehicle,
    accident_df,
    on='ACCIDENT_NO',
    how='left'
)

# === Check class distributions (optional, for awareness) ===
#print("Injury description distribution:\n", final_df['SERIOUS_INJURY'].value_counts(), "\n")
#print("Seatbelt usage distribution:\n", final_df['SEATBELT_USED'].value_counts(), "\n")
#print("Seating position distribution:\n", final_df['SEAT_CATEGORY'].value_counts(), "\n")

# === Final output preview ===
#print(f"Total records after merging: {len(final_df)}")
#print(final_df[['SEATBELT_USED', 'SEAT_CATEGORY', 'SERIOUS_INJURY']].head())

# === Save to CSV ===
final_df.to_csv("datasets/combined_person_vehicle.csv", index=False)
