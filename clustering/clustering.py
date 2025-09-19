"""
clustering.py

Performs K-Prototypes clustering on filtered road crash data involving sedan-like vehicles.
Clustering is based on behavioral (seatbelt usage, seating position), demographic (age group bucket, sex),
vehicle context (number of occupants, vehicle age), and environmental (speed zone) features.

Key Features:
-------------
- Computes vehicle age as the difference between accident year and manufacture year.
- Converts fine-grained age groups into 4 buckets for clearer clustering.
- Cleans SPEED_ZONE, VEHICLE_AGE, AGE_GROUP, SEX, and TOTAL_NO_OCCUPANTS.
- Scale numerical data using minmax_scaler for even contributrions to clustering.
- Supports elbow method for visual selection of optimal number of clusters (k).
- Excludes injury outcome during clustering to avoid bias.
- Analyzes serious injury rate *after* clustering to identify high-risk groups.
- Outputs cluster-labeled dataset, per-cluster summary statistics, and visual plots.

Author: Ray Han Cheah
"""

import pandas as pd
import matplotlib.pyplot as plt
from kmodes.kprototypes import KPrototypes
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

# === Helper: Bucket fine-grained age groups into broader categories ===
def bucket_age_group(age):
    """
    Consolidate age categories into broader groups for better interpretability.
    """
    if age in ['0-4', '5-12', '13-15', '16-17']:
        return 'Children & Teens'
    elif age in ['18-21', '22-25', '26-29']:
        return 'Young Adults'
    elif age in ['30-39', '40-49', '50-59']:
        return 'Middle-Aged Adults'
    elif age in ['60-64', '65-69', '70+']:
        return 'Older Adults'
    else:
        return 'Other'

# === Helper: Encode categorical features with LabelEncoder ===
def encode_categorical_columns(dataframe, columns):
    """
    Converts categorical string features into numerical codes.
    """
    label_encoders = {}
    for column in columns:
        encoder = LabelEncoder()
        dataframe[column] = encoder.fit_transform(dataframe[column])
        label_encoders[column] = encoder
    return dataframe, label_encoders

# === Helper: Scale numerical features for fair clustering distance metrics ===
def scale_numerical_features(dataframe, numerical_columns):
    """
    Apply MinMaxScaler to normalize numerical columns to [0, 1] range.
    """
    scaler = MinMaxScaler()
    dataframe[numerical_columns] = scaler.fit_transform(dataframe[numerical_columns])
    return dataframe, scaler

# === Helper: Generate elbow plot to determine optimal k ===
def plot_elbow_curve(data_array, categorical_columns, k_values, save_path="elbow_curve_kprototype.png"):
    """
    Visualize clustering cost vs k to identify optimal number of clusters.
    """
    costs = []
    for k in k_values:
        try:
            model = KPrototypes(n_clusters=k, init='Huang', n_init=3, random_state=1)
            model.fit_predict(data_array, categorical=categorical_columns)
            costs.append(model.cost_)
        except ValueError as e:
            print(f"!!! Skipping k={k}: {e}")
            costs.append(None)

    valid_k = [k for k, c in zip(k_values, costs) if c is not None]
    valid_costs = [c for c in costs if c is not None]

    plt.figure(figsize=(8, 5))
    plt.plot(valid_k, valid_costs, marker='o')
    plt.title("Elbow Method for K-Prototypes Clustering")
    plt.xlabel("Number of Clusters (k)")
    plt.ylabel("Clustering Cost")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.show()
    return valid_costs

# === Helper: Fit K-Prototypes model ===
def apply_kprototypes_clustering(data_array, categorical_columns, num_clusters):
    """
    Cluster the data using K-Prototypes, suitable for mixed data types.
    """
    model = KPrototypes(n_clusters=num_clusters, init='Huang', n_init=3, random_state=1)
    return model.fit_predict(data_array, categorical=categorical_columns)

# === Preprocessing: Clean and filter relevant data ===
def preprocess_data(data):
    """
    Clean the dataset to remove unrealistic or unusable records.
    Derives vehicle age and filters acceptable ranges for inputs.
    """
    data['ACCIDENT_YEAR'] = pd.to_datetime(data['ACCIDENT_DATE']).dt.year
    data['VEHICLE_AGE'] = data['ACCIDENT_YEAR'] - data['VEHICLE_YEAR_MANUF']
    data['SPEED_ZONE'] = pd.to_numeric(data['SPEED_ZONE'], errors='coerce')
    
    # Apply value constraints and remove bad entries
    data = data[data['SPEED_ZONE'].isin([40, 50, 60, 70, 75, 80, 90, 100, 110])]
    data = data[data['VEHICLE_AGE'].between(0, 150)]
    data = data[~data['AGE_GROUP'].isin(['Unknown', 'Not known', 'U', 'NA', None])]
    data = data[~data['SEX'].astype(str).str.upper().isin(['U', 'UNKNOWN', 'NA', 'NONE'])]
    data = data[data['TOTAL_NO_OCCUPANTS'].between(1, 10)]
    data = data[data['SEATBELT_USED'].isin([0, 1])]
    data = data[data['SEAT_CATEGORY'].isin([0, 1, 2])]
    return data

# === Clustering Summary and Visualisation Helpers ===

def _plot_age_distribution(dataframe):
    """
    Stacked bar chart of age group distributions by cluster.
    """
    age_dist = pd.crosstab(index=dataframe['CLUSTER'], columns=dataframe['AGE_GROUP_LABEL'], normalize='index')
    plt.figure(figsize=(10, 5))
    age_dist.plot(kind='bar', stacked=True)
    plt.title('Age Group Distribution by Cluster')
    plt.xlabel('Cluster')
    plt.ylabel('Proportion')
    plt.legend(title='Age Group', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig("clustering/age_distribution_by_cluster.png", dpi=300, bbox_inches='tight')
    plt.show()
    return age_dist

def _plot_sex_distribution(dataframe):
    """
    Stacked bar chart of sex distribution by cluster.
    """
    sex_dist = pd.crosstab(index=dataframe['CLUSTER'], columns=dataframe['SEX_LABEL'], normalize='index')
    plt.figure(figsize=(8, 5))
    sex_dist.plot(kind='bar', stacked=True)
    plt.title('Sex Distribution by Cluster')
    plt.xlabel('Cluster')
    plt.ylabel('Proportion')
    plt.legend(title='Sex', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig("clustering/sex_distribution_by_cluster.png", dpi=300, bbox_inches='tight')
    plt.show()
    return sex_dist

def _plot_injury_risk(summary_df):
    """
    Bar plot of average serious injury rate by cluster.
    """
    summary_sorted = summary_df.sort_values('Avg_Serious_Injury', ascending=False)
    plt.figure(figsize=(6, 4))
    summary_sorted['Avg_Serious_Injury'].plot(kind='bar', color='tomato')
    plt.title("Average Serious Injury Rate by Cluster")
    plt.xlabel("Cluster")
    plt.ylabel("Avg Serious Injury Rate")
    plt.xticks(rotation=0)
    plt.grid(axis='y')
    plt.tight_layout()
    plt.savefig("clustering/injury_risk_by_cluster.png", dpi=300)
    plt.show()
    return summary_sorted

def generate_cluster_summary(dataframe, label_encoders):
    """
    Generate profile summary and visualisations for each cluster based on unscaled data.
    Outputs both .csv summary and key charts.
    """
    # Use already readable values in unscaled data
    if 'AGE_GROUP_LABEL' not in dataframe.columns:
        dataframe['AGE_GROUP_LABEL'] = dataframe['AGE_GROUP']
    if 'SEX_LABEL' not in dataframe.columns:
        dataframe['SEX_LABEL'] = dataframe['SEX']

    summary = dataframe.groupby('CLUSTER').agg({
        'SEATBELT_USED': 'mean',
        'SEAT_CATEGORY': 'mean',
        'TOTAL_NO_OCCUPANTS': 'mean',
        'SPEED_ZONE': 'mean',
        'VEHICLE_AGE': 'mean',
        'SERIOUS_INJURY': 'mean'
    }).rename(columns={
        'SEATBELT_USED': 'Avg_Belt_Use',
        'SEAT_CATEGORY': 'Avg_Seat_Position',
        'TOTAL_NO_OCCUPANTS': 'Avg_Occupants',
        'SPEED_ZONE': 'Avg_Speed_Zone',
        'VEHICLE_AGE': 'Avg_Vehicle_Age',
        'SERIOUS_INJURY': 'Avg_Serious_Injury'
    })

    mode_summary = dataframe.groupby('CLUSTER').agg({
        'AGE_GROUP_LABEL': lambda x: x.mode().iloc[0],
        'SEX_LABEL': lambda x: x.mode().iloc[0]
    })

    full_summary = pd.concat([summary, mode_summary], axis=1)

    _plot_age_distribution(dataframe)
    _plot_sex_distribution(dataframe)
    _plot_injury_risk(full_summary)

    dataframe.to_csv("clustering/clustered_occupant_profiles.csv", index=False)
    full_summary.to_csv("clustering/cluster_summary_profiles.csv")

    return full_summary

# === Main pipeline ===
def run_clustering_pipeline(csv_file="combined_person_vehicle.csv", finding_elbow=False, selected_k=3):
    """
    Orchestrates clustering workflow: preprocessing, scaling, encoding, clustering, and summarisation.
    """
    print("📥 Loading dataset...")
    data = pd.read_csv(csv_file)
    data = preprocess_data(data)
    data['AGE_GROUP'] = data['AGE_GROUP'].map(bucket_age_group)

    # Select relevant columns for clustering
    features = ['SEATBELT_USED', 'SEAT_CATEGORY', 'AGE_GROUP', 'SEX',
                'TOTAL_NO_OCCUPANTS', 'SPEED_ZONE', 'VEHICLE_AGE']
    clustering_data = data[features].dropna().copy()
    clustering_data_unscaled = clustering_data.copy()

    # Encode categorical variables
    print("🔢 Encoding categorical features...")
    clustering_data, encoders = encode_categorical_columns(clustering_data, ['AGE_GROUP', 'SEX'])

    # Scale numerical columns
    print("📐 Scaling numerical features...")
    numerical_cols = ['TOTAL_NO_OCCUPANTS', 'SPEED_ZONE', 'VEHICLE_AGE']
    clustering_data, scaler = scale_numerical_features(clustering_data, numerical_cols)

    # Prepare data for K-Prototypes
    X = clustering_data.to_numpy()
    categorical_indices = [0, 1, 2, 3]  # Indices of categorical features

    # Optional: Generate elbow plot
    if finding_elbow:
        print("📊 Generating elbow plot on 30% sample...!")
        sample_data = clustering_data.sample(frac=0.3, random_state=8)
        X_sample = sample_data.to_numpy()
        plot_elbow_curve(X_sample, categorical_indices, k_values=range(2, 6))
        return

    print(f"🤖 Clustering with k = {selected_k}...")
    clusters = apply_kprototypes_clustering(X, categorical_indices, selected_k)

    # Attach cluster labels to unscaled original data
    clustering_data_unscaled['CLUSTER'] = clusters
    clustering_data_unscaled['SERIOUS_INJURY'] = data.loc[clustering_data_unscaled.index, 'SERIOUS_INJURY'].values

    # Visualize and summarize results
    print("📊 Generating summary and visualizations on original (unscaled) data...")
    summary = generate_cluster_summary(clustering_data_unscaled, encoders)
    print("✅ Clustering complete.")
    return clustering_data_unscaled, summary

# === Entry point ===
if __name__ == "__main__":
    # Uncomment below to run elbow method first
    # run_clustering_pipeline(finding_elbow=True)

    # Final run with chosen number of clusters
    clustered_data, cluster_summary = run_clustering_pipeline(finding_elbow=False, selected_k=4)
