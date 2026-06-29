"""
Preprocess raw ground truth CSV to fill missing coordination values and save filtered CSV.
"""
import time
from datetime import datetime

import pandas as pd

def dedup_or_keep(group):
    """
    For rows with the same ID, check if all columns have conflicting values.
    - If all columns are consistent -> keep only one row (first)
    - If any column differs -> keep all rows
    """
    inconsistent = False
    for col in group.columns:
        print(col)
        if group[col].nunique() > 1:
            inconsistent = True
            break

    if not inconsistent:
        print(f"{group.name} has duplicate event_id with consistent data, keeping one...")
        return group.head(1)  # save the first row only
    else:
        # Identify columns with inconsistent values
        diff_cols = [col for col in group.columns if group[col].nunique() > 1]
        print(f"{group.name} has duplicate event_id with differences in {diff_cols}, keeping all rows...")
        for col in diff_cols:
            print(f"  Column '{col}' has conflicting values: {group[col].unique()}")
        return group  # keep all rows

def preprocess_ground_truth(id_col: str, raw_path: str, key_cols: list, out_path: str) -> None:
    df = pd.read_csv(raw_path)

    # Sort by event_id
    df.sort_values(by=[id_col], inplace=True)

    # Check duplicate event_id
    if df[id_col].duplicated().any():
        print("duplicate event_id found, checking...")
        df = df.groupby(id_col, as_index=False).apply(dedup_or_keep)

    # Convert columns to appropriate types and format dates
    df['LATITUDE'] = df['LATITUDE'].astype(float)
    df['LONGITUDE'] = df['LONGITUDE'].astype(float)
    df['SAMPLE_DATE'] = pd.to_datetime(df['SAMPLE_DATE'])

    # Filter for event period
    df = df[(df['SAMPLE_DATE'] >= datetime(2016, 10, 18))] # & (df['SAMPLE_DATE'] <= datetime(2018, 12, 31))]

    # Check for unique genera and species
    # GENUS_set = set(df['GENUS'].unique())
    # print(f"All genera: {GENUS_set}")
    # species_set = set(df['SPECIES'].unique())
    # print(f"All species: {species_set}")
    # Filter for Karenia brevis
    # df = df[df['SPECIES'] == 'brevis'] # only this species from HABSOS, so skip

    # Check coordination columns and drop missing values
    cols_to_check = ['LATITUDE', 'LONGITUDE']
    missing_values = df[df[cols_to_check].isna().any(axis=1)]
    print(f"{len(missing_values)} rows with missing coordination columns")
    df = df.dropna(subset=key_cols)  # here drop rows with missing key columns <---------------------------------------
    print(f"{len(df)} rows after dropping missing values")

    # Filter for the selected region
    df = df[(df['LATITUDE'] >= 24) & (df['LATITUDE'] <= 30.5) & (df['LONGITUDE'] >= -88) & (df['LONGITUDE'] <= -80)]
    # df = df[(df['LATITUDE'] >= 25.85) & (df['LATITUDE'] <= 29.14) & (df['LONGITUDE'] >= -84.71) & (df['LONGITUDE'] <= -81)]
    print(f"{len(df)} rows after filtering by region")

    # Add label column
    df['LABEL'] = 0  # default label is 0 (not an event)
    df.loc[df['CELLCOUNT'] > 50000, 'LABEL'] = 1  # > 50k, label 1 for HAB events
    # Filter for negative events: only cellcount = 0 ->> Missing ambiguous events
    df = df[(df['LABEL'] == 1) | ((df['LABEL'] == 0) & (df['CELLCOUNT'] == 0))]
    print(f"{len(df)} rows after filtering by label")

    # Sort by date and coordinates
    df.sort_values(by=['LATITUDE', 'LONGITUDE', 'SAMPLE_DATE', 'CELLCOUNT'], inplace=True)

    # Remove duplicates but keep the first occurrence --- ignore different water sampling DEPTH
    # df.drop_duplicates(subset=['SAMPLE_DATE', 'LATITUDE', 'LONGITUDE'], keep='first', inplace=True)

    # Save filtered CS
    output_df = df[key_cols+['LABEL', 'SALINITY', 'WATER_TEMP']]
    output_df.to_csv(out_path, index=False)

    # Check duplicate and save into csv
    # dup_mask = output_df.duplicated(subset=['SAMPLE_DATE', 'LATITUDE', 'LONGITUDE'], keep=False)
    # duplicates = output_df[dup_mask].sort_values(by=['SAMPLE_DATE', 'LATITUDE', 'LONGITUDE'])
    # duplicates.to_csv('duplicates.csv', index=False)

    print(f"Total HAB events: {len(df):,}")
    print(f"Positive: {len(df[df['LABEL'] == 1]):,}")
    print(f"Negative: {len(df[df['LABEL'] == 0]):,}")
    print(f"Dates range: {df['SAMPLE_DATE'].min()} to {df['SAMPLE_DATE'].max()}")
    print(f"Cell counts range: {df['CELLCOUNT'].min():,} to {df['CELLCOUNT'].max()}")

if __name__ == '__main__':
    key_columns = ['LATITUDE', 'LONGITUDE', 'CELLCOUNT', 'SAMPLE_DATE', 'SAMPLE_TIME', 'SAMPLE_DEPTH']

    # gt_cols: STATE_ID,DESCRIPTION,
    # LATITUDE,LONGITUDE,SAMPLE_DATE,SAMPLE_TIME,SAMPLE_DEPTH,
    # GENUS,SPECIES,CATEGORY,CELLCOUNT,CELLCOUNT_UNIT,CELLCOUNT_QA,
    # SALINITY,SALINITY_UNIT,SALINITY_QA,WATER_TEMP,WATER_TEMP_UNIT,WATER_TEMP_QA,
    # WIND_DIR,WIND_DIR_UNIT,WIND_DIR_QA,WIND_SPEED,WIND_SPEED_UNIT,WIND_SPEED_QA

    preprocess_ground_truth('OBJECTID', "habsos_20240430.csv", key_columns, "processed_habsos_2016_2024_insituNan.csv")
