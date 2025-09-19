import matplotlib.pyplot as plt
import pandas as pd

data = pd.read_csv('pre_processing/combined_person_vehicle2.csv')

'''Crash Type Proportions'''

# Get counts of serious vs non-serious crashes
counts = data['SERIOUS_INJURY'].value_counts()

# Safely get values (handle case where one might be missing)
serious = counts.get(1, 0)
non_serious = counts.get(0, 0)

# Pie chart labels and values
labels = ['No Serious Injury/Fatality', 'Serious Injury or Fatality']
sizes = [non_serious, serious]

# Plot
plt.figure(figsize=(6, 6))
plt.pie(sizes, labels=labels, autopct='%1.1f%%', colors=['green', 'red'])
plt.title('Crash Outcomes: Serious vs Non-Serious Injuries')
plt.savefig("data_insights/crash_outcomes_pie.png", bbox_inches='tight')

'''Vehicle Inclusion Insights'''

vehicle_df = pd.read_csv('datasets/vehicle.csv')

# === Standardize casing for vehicle type and body style ===
vehicle_df['VEHICLE_BODY_STYLE'] = vehicle_df['VEHICLE_BODY_STYLE'].str.upper()
vehicle_df['VEHICLE_TYPE_DESC'] = vehicle_df['VEHICLE_TYPE_DESC'].str.upper()

# === Filter to include sedan-like vehicles: Car or Station Wagon with SED/WAG in body style ===
vehicle_df['INCLUDED'] = (
    (vehicle_df['VEHICLE_TYPE_DESC'].isin(['CAR', 'STATION WAGON'])) &
    (vehicle_df['VEHICLE_BODY_STYLE'].str.contains('SED|WAG', na=False))
)
sedan_like_vehicles = vehicle_df[vehicle_df['INCLUDED']].copy()

# === Log and plot vehicle inclusion summary ===
include_counts = vehicle_df['INCLUDED'].value_counts().rename(index={True: 'Included', False: 'Excluded'})
include_counts_df = include_counts.reset_index()
include_counts_df.columns = ['Status', 'Vehicle Count']
print("\nVehicle Inclusion Summary:\n", include_counts_df)

# Pie chart
plt.figure(figsize=(6, 6))
plt.pie(include_counts, labels=include_counts.index, autopct='%1.1f%%', startangle=90,
        colors=['green', 'red'])
plt.title("Proportion of Vehicles Included in Study (Sedan-like only)")
plt.axis('equal')
plt.tight_layout()

# === Save the chart to a file ===
plt.savefig("data_insights/vehicle_inclusion_pie_chart.png", dpi=300)

# === Show the chart ===
plt.show()

'''Seatbelt use'''
# Get counts of serious vs non-serious crashes
seatbelt_counts = data['SEATBELT_USED'].value_counts()

# Safely get values (handle case where one might be missing)
seatbelt_used = seatbelt_counts.get(1, 0)
seatbelt_not_used = seatbelt_counts.get(0, 0)

# Pie chart labels and values
labels = ['Seatbelt Not Worn', 'Seatbelt Worn']
sizes = [seatbelt_not_used, seatbelt_used]

# Plot
plt.figure(figsize=(6, 6))
plt.pie(sizes, labels=labels, autopct='%1.1f%%', colors=['red', 'green'])
plt.title('Seatbelt Usage: Seatbelt Worn vs Seatbelt Not Worn')
plt.savefig("data_insights/seatbelt_use.png", bbox_inches='tight')

'''Injury risk by seatbelt and position'''

# Load your cleaned dataset
df = pd.read_csv('pre_processing/combined_person_vehicle2.csv')

# Optional: Map seatbelt and seating for readability
seatbelt_map = {0: 'Unbelted', 1: 'Belted'}
seat_map = {0: 'Driver', 1: 'Front Passenger', 2: 'Rear Passenger'}

df['Seatbelt'] = df['SEATBELT_USED'].map(seatbelt_map)
df['Seating Position'] = df['SEAT_CATEGORY'].map(seat_map)

# Group by the combination of seatbelt usage and seating position
grouped = df.groupby(['Seating Position', 'Seatbelt']).agg(
    Total=('SERIOUS_INJURY', 'count'),
    Serious=('SERIOUS_INJURY', 'sum')
).reset_index()

# Calculate serious injury rate in percentage
grouped['Serious Injury Rate (%)'] = (grouped['Serious'] / grouped['Total']) * 100

# Sort by highest risk group
grouped_sorted = grouped.sort_values(by='Serious Injury Rate (%)', ascending=False)

grouped_sorted.to_csv("data_insights/injury_risk_by_position_and_belt.csv", index=False)

print(grouped_sorted.to_string(index=False))