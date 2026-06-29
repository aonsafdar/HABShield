# Construct spatiotemporal datacubes for HABNet

import os
import xarray as xr
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pyproj import Transformer
from scipy.interpolate import griddata

import multiprocessing as mp
import tqdm

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Configuration
GROUND_TRUTH_CSV = "../../data/habsos/processed_habsos_2016_2024.csv"
OUTPUT_DIR = "../../data/datacubes_bands_day10_2016_2024"
MODIS_DATA_DIR = "../../data/modis"
BATHYMETRY_FILE = "../../data/gebco/gebco_2024_n32.0_s24.0_w-88.0_e-80.0.nc"
SPATIAL_RADIUS_KM = 50        # half-width of spatial window
TIME_WINDOW_DAYS = 9          # days before the HAB event date
GRID_RESOLUTION_KM = 1        # grid cell size
TARGET_BANDS = ['chlor_a',             # example bands to extract (keys depend on file)
                'Rrs_412', 'Rrs_443', 'Rrs_488',
                'Rrs_531', 'Rrs_555', 'par', 'sst',
                'chlor_a_terra']

os.makedirs(OUTPUT_DIR, exist_ok=True)

# 1. Load ground truth
def load_ground_truth(path):
    """Load ground truth CSV with columns: lat, lon, date (YYYY-MM-DD), label.
       Only includes records from 2016 onwards."""

    gr_data = pd.read_csv(path)
    # gr_data = gr_data[gr_data['SAMPLE_DATE'] >= '2005-01-01']
    # Remove duplicates but keep the first occurrence
    gr_data.sort_values(['SAMPLE_DATE', 'LATITUDE', 'LONGITUDE', 'SAMPLE_DEPTH'], inplace=True)
    gr_data.drop_duplicates(subset=['SAMPLE_DATE', 'LATITUDE', 'LONGITUDE'], keep='first', inplace=True) # remaining: #47240

    return gr_data


# 2. Sample HAB events balanced by label to remove affect of sample location and time
def sample_hab_events(gr_data):
    
    # Filter positive and negative samples
    positive_samples = gr_data[gr_data['LABEL'] == 1] # 4424
    negative_samples = gr_data[gr_data['LABEL'] == 0] # 42816
    
    # Calculate sample sizes
    total_samples = min(len(positive_samples), len(negative_samples)) * 2
    n_positive = min(len(positive_samples), total_samples // 2)
    n_negative = min(len(negative_samples), total_samples // 2)
    
    # Sample balanced dataset
    df_positive = positive_samples.sample(n=n_positive, random_state=42)
    df_negative = negative_samples.sample(n=n_negative, random_state=42)
    
    # Combine and sort
    sample_events = pd.concat([df_positive, df_negative], ignore_index=True)
    sample_events.sort_values('SAMPLE_DATE', inplace=True)
    # Reset index
    sample_events.reset_index(drop=True, inplace=True)
    # Save sample events to CSV
    sample_events.to_csv(os.path.join(OUTPUT_DIR, "hab_sample.csv"), index=False)

    # # Identify unselected samples using merge
    # # Add a temporary identifier column
    # gr_data_temp = gr_data.copy()
    # sample_events_temp = sample_events.copy()
    # gr_data_temp['_merge_id'] = range(len(gr_data_temp))
    # sample_events_temp['_merge_id'] = range(len(sample_events_temp))
    #
    # # Perform merge to identify which records were selected
    # merged = pd.merge(gr_data, sample_events,
    #                   on=['SAMPLE_DATE', 'LATITUDE', 'LONGITUDE', 'LABEL'],
    #                   how='left', indicator=True)
    #
    # # Unselected samples are those that weren't matched
    # unselected_samples = merged[merged['_merge'] == 'left_only'].drop('_merge', axis=1)
    # unselected_samples.to_csv(os.path.join(OUTPUT_DIR, "hab_unselected.csv"), index=False)


    print(f"HAB sample created: {len(sample_events)} events")
    print(f"  Positive (HAB): {len(df_positive)} set by {n_positive}")
    print(f"  Negative (No HAB): {len(df_negative)} set by {n_negative}")
    print(f"  Date range: {sample_events['SAMPLE_DATE'].min()} to {sample_events['SAMPLE_DATE'].max()}")

    records = []
    for _, row in sample_events.iterrows():
        rec = {
            'lat': float(row['LATITUDE']),
            'lon': float(row['LONGITUDE']),
            'date': datetime.strptime(row['SAMPLE_DATE'], '%Y-%m-%d'),
            'label': int(row['LABEL'])
        }
        records.append(rec)

    return records

# 3. Extract channels and build datacube

# Project and grid data, adjust EPSG to UTM zone covering selected area
# transform: lon, lat (degrees) -> x, y (meters)
# e.g., EPSG:4326 for WGS84, lat/lon coordinates
# e.g., EPSG:32633 for UTM zone 33N, Germany
# e.g., EPSG:32617 for UTM zone 17N, Florida
transformer = Transformer.from_crs('epsg:4326', 'epsg:32617', always_xy=True)

def project_points(lons, lats):
    """Convert lon/lat to UTM or metric coordinates."""
    xs, ys = transformer.transform(lons, lats)
    return xs, ys

def build_datacube_for_record(rec):
    """Construct datacube for a single ground truth record."""
    center_lat = rec['lat']
    center_lon = rec['lon']
    center_date = rec['date']

    # Determine spatial grid
    # Project center to metric coords
    cx, cy = project_points([center_lon], [center_lat])
    half_width = SPATIAL_RADIUS_KM * 1000
    x_grid = np.arange(cx[0] - half_width, cx[0] + half_width, GRID_RESOLUTION_KM * 1000)
    y_grid = np.arange(cy[0] - half_width, cy[0] + half_width, GRID_RESOLUTION_KM * 1000)
    # y_grid = np.arange(cy[0] + half_width, cy[0] - half_width, -GRID_RESOLUTION_KM * 1000)
    # altitude may be needed conversely
    Xg, Yg = np.meshgrid(x_grid, y_grid) # Create grid

    # Time window prior to 10 days before the HAB event
    dates = [center_date + timedelta(days=dt) for dt in range(-TIME_WINDOW_DAYS, 1)]
    date_strings = [date.strftime('%Y%m%d') for date in dates]
    # hab event: 18Oct, ['20161009', '20161010', '20161011', '20161012', '20161013', '20161014', '20161015', '20161016', '20161017', '20161018']
    # Initialize datacube: (Time=10days, Lat=100km, Lon=100km, Modality=12)
    datacube = np.zeros((len(dates), len(y_grid), len(x_grid), len(TARGET_BANDS)+1), dtype=np.float32)

    # Load bathymetry data (500m resolution)
    bathymetry_nc = xr.open_dataset(BATHYMETRY_FILE)
    lons = bathymetry_nc.variables['lon']
    lats = bathymetry_nc.variables['lat']
    xs, ys = project_points(lons, lats)

    # Crop bathymetry to target grid range, no buffer region
    x_min, x_max = Xg[0].min(), Xg[0].max()
    y_min, y_max = Yg.min(), Yg.max()
    xs_valid_indices = np.where((xs >= x_min) & (xs <= x_max))[0]
    ys_valid_indices = np.where((ys >= y_min) & (ys <= y_max))[0]
    point_x, point_y = np.meshgrid(xs[xs_valid_indices], ys[ys_valid_indices])
    points = np.column_stack((point_x.ravel(), point_y.ravel())) # (x,y) coordinate pairs
    bathymetry = griddata(points,
                          bathymetry_nc['elevation'].isel(lat=ys_valid_indices, lon=xs_valid_indices).values.flatten().tolist(),
                          (Xg, Yg), method='nearest')
    # print(f'Fill DATACUBE with bathymetry')
    bathymetry_nc.close()

    # Replace NaN values with 0
    # print(f"# NaN: {np.isnan(bathymetry).sum()}")
    # print('--- All NaNs ---') if np.isnan(bathymetry).sum() == Xg.size else None
    # print()
    bathymetry[np.isnan(bathymetry)] = 0 # necessary for linear interpolation
    assert not np.isnan(bathymetry).any(), "Input contains NaN"


    # Add bathymetry to datacube
    datacube[:, :, :, 0] = bathymetry

    # Preload all necessary MODIS files for each modality across the entire time window
    modis_files_by_modality = {}
    for modality in TARGET_BANDS:
        modality_dir = os.path.join(MODIS_DATA_DIR, f"{modality}_NA_mapped")
        if not os.path.exists(modality_dir):
            print(f"Directory does not exist: {modality_dir}")
            continue
        
        all_files = [f for f in os.listdir(modality_dir) if f.endswith('.nc')]
        modis_files_by_modality[modality] = []
        for date_str in date_strings:
            matched_file = [os.path.join(modality_dir, f) for f in all_files if date_str in f]
            if matched_file:
                modis_files_by_modality[modality].extend(matched_file)

        # print(f"Files for modality {modality}: {modis_files_by_modality[modality]}")
    # Fill the datacube, repeat for each day in the time window → final shape (T, 100, 100, M)
    for t_idx, date in enumerate(dates):
        # print(f"Processing time step {t_idx+1}/{len(dates)}: {date}")

        # Process each modality separately
        for modality_idx, modality in enumerate(TARGET_BANDS):

            # match nc file and extract data
            matching_file = [f for f in modis_files_by_modality[modality] if date.strftime('%Y%m%d') in f]
            if not matching_file:
                print(f"No matching files found for {modality}")
                continue
            else:
                # print(f"Matching files found for {modality}: {matching_file}")
                nc = xr.open_dataset(matching_file[0])
                lons = nc.variables['lon']
                lats = nc.variables['lat']
                xs, ys = project_points(lons, lats)

                # Crop raw data to target grid range + buffer region; if no buffer, skip
                # buffer = GRID_RESOLUTION_KM * 1000  # +1km
                # x_min, x_max = Xg[0].min() -  buffer*4, Xg[0].max()
                # y_min, y_max = Yg.min() - buffer*10, Yg.max() + buffer*10

                xs_valid_indices = np.where((xs >= x_min) & (xs <= x_max))[0]
                ys_valid_indices = np.where((ys >= y_min) & (ys <= y_max))[0]

                modality = 'chlor_a' if modality == 'chlor_a_terra' else modality

                modal_valid = nc[modality].isel(lat=ys_valid_indices, lon=xs_valid_indices).values.flatten()
                points_x, points_y = np.meshgrid(xs[xs_valid_indices], ys[ys_valid_indices])
                points = np.column_stack((points_x.ravel(), points_y.ravel())) # (x,y) coordinate pairs

                nc.close()

                # Interpolate this band to the 1km grid
                try:
                    # print(f'Fill DATACUBE with band: {TARGET_BANDS[modality_idx]}')
                    # 0: nondata
                    Z = griddata(points, modal_valid.flatten().tolist(), (Xg, Yg), method='nearest', fill_value=0)
                except Exception:
                    Z = np.zeros_like(Xg)

                # Replace NaN values with -999 / 0
                # print(f"# NaN: {np.isnan(Z).sum()}")
                # print('--- All NaNs ---') if np.isnan(Z).sum() == Xg.size else None
                # print()
                Z[np.isnan(Z)] = 0
                assert not np.isnan(Z).any(), "Input contains NaN"
                datacube[t_idx, :, :, modality_idx+1] = Z # modality_id = 0 for bathymetry

    # Check CHL data availability to discard datacubes with missing data
    # Threshold: > half of datapoints
    chl_index = TARGET_BANDS.index('chlor_a')
    # Calculate average over the entire temporal range for CHL band
    chl_data = datacube[:, :, :, chl_index+1] # modality_id = 0 for bathymetry
    # print(f"Count NaNs per day: {np.sum(chl_data == 0, axis=(1, 2))}")
    chl_avg = np.mean(chl_data, axis=0)  # Average across time dimension
    # Count valid data points (excluding fill value -999)
    total_points = chl_avg.size
    valid_points = np.sum(chl_avg != 0)
    # Check if missing data exceeds 50%
    # print(f"CHL data availability: {valid_points}/{total_points} points available")

    if valid_points / total_points < 0.5:
        print(f"Discarding datacube due to excessive missing data: {total_points - valid_points}/{total_points} points missing")
        return None
    else:
        # Save
        assert not np.isnan(Z).any(), "Input contains NaN"

        generate_preview_image(datacube, center_lat, center_lon, center_date, OUTPUT_DIR)

        out_path = os.path.join(
            OUTPUT_DIR,
            f"cube_lat{center_lat:.4f}_lon{center_lon:.4f}_date{center_date.strftime('%Y%m%d')}.npy"
        )

        # print(""
        #       "-------------------- Completed -------------------")
        # print(f"Saving datacube to {out_path}")
        # print()
        np.save(out_path, datacube)
        return out_path


def generate_preview_image(datacube, center_lat, center_lon, center_date, output_dir):
    """
    Generate a preview image for the datacube showing 2D spatial distributions.

    Parameters:
    - datacube: The generated datacube array with shape (Time, Lat, Lon, Modality)
    - center_lat, center_lon: Location coordinates
    - center_date: Date of the sample
    - output_dir: Directory to save preview images
    """

    # Create preview directory if it doesn't exist
    preview_dir = os.path.join(output_dir, "preview")
    os.makedirs(preview_dir, exist_ok=True)

    # Define band names including bathymetry as the first band
    band_names = ['bathymetry'] + TARGET_BANDS

    # Number of time steps and modalities
    n_time_steps = datacube.shape[0]
    n_modalities = len(band_names)

    # Precompute fixed vmin/vmax for each modality across all time steps
    modality_ranges = []
    for i in range(n_modalities):
        # Get all data for this modality across all time steps
        modality_data = datacube[:, :, :, i]
        vmin = np.nanmin(modality_data)
        vmax = np.nanmax(modality_data)
        # Handle case where all values might be the same
        if vmin == vmax:
            vmax = vmin + 1
        modality_ranges.append((vmin, vmax))

    # Create subplots - rows for modalities, columns for time steps
    # Extra column for shared colorbars
    fig, axes = plt.subplots(nrows=n_modalities, ncols=n_time_steps + 1,
                            figsize=(3*(n_time_steps + 1), 3*n_modalities),
                            gridspec_kw={'width_ratios': [1]*n_time_steps + [0.1]*1})

    # Handle case when there's only one row
    if n_modalities == 1:
        axes = [axes]

    # Format time labels
    time_labels = [(center_date + timedelta(days=dt)).strftime('%m-%d')
                   for dt in range(-TIME_WINDOW_DAYS, 1)]

    # Plot each modality for each time step
    for i in range(n_modalities):  # Iterate through modalities (rows)
        vmin, vmax = modality_ranges[i]
        for j in range(n_time_steps):  # Iterate through time steps (columns)
            ax = axes[i][j]

            # Get data for this modality and time step
            modality_data = datacube[j, :, :, i]  # (Lat, Lon)

            # Create heatmap with fixed color range for this modality
            im = ax.imshow(modality_data, cmap='viridis', aspect='equal',
                           vmin=vmin, vmax=vmax)

            # Set labels only on edge subplots to save space
            if i == 0:  # Top row
                ax.set_title(f'{time_labels[j]}', fontsize=8)

            if j == 0:  # Left column
                ax.set_ylabel(f'{band_names[i]}', rotation=90, fontsize=8, va='center')

            # Remove tick labels to save space
            ax.tick_params(labelsize=6)

        # Add shared colorbar for this modality
        cbar_ax = axes[i][-1]  # Last column for colorbar
        cbar = plt.colorbar(im, cax=cbar_ax)
        cbar.ax.tick_params(labelsize=6)
        cbar.set_label(f'{vmin:.2f}\nto\n{vmax:.2f}', fontsize=7, rotation=0)

    # Overall title
    fig.suptitle(f'Datacube Preview - Lat: {center_lat:.4f}, Lon: {center_lon:.4f}, Date: {center_date.strftime("%Y-%m-%d")}',
                 fontsize=12, y=0.98)

    # Adjust layout
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    # Save the plot
    preview_path = os.path.join(
        preview_dir,
        f"preview_lat{center_lat:.4f}_lon{center_lon:.4f}_date{center_date.strftime('%Y%m%d')}.png"
    )
    plt.savefig(preview_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

    print(f"Preview image saved to {preview_path}")


def process_single_record(rec):
    try:
        print(f">>> Building datacube for {rec['lat']}, {rec['lon']} on {rec['date'].date()}")
        path = build_datacube_for_record(rec)
        return (True, rec, path) if path is not None else (False, rec, None)
    except Exception as e:
        print(f"Error processing record {rec['lat']}, {rec['lon']} on {rec['date'].date()}: {e}")
        return (False, rec, None)


if __name__ == '__main__':
    # gt_records = load_ground_truth(GROUND_TRUTH_CSV)
    # balanced_records = sample_hab_events(gt_records)

    gt_records = load_ground_truth(GROUND_TRUTH_CSV)
    balanced_records = []
    for _, row in gt_records.iloc[15000:30000].iterrows():
        rec = {
            'lat': float(row['LATITUDE']),
            'lon': float(row['LONGITUDE']),
            'date': datetime.strptime(row['SAMPLE_DATE'], '%Y-%m-%d'),
            'label': int(row['LABEL'])
        }
        balanced_records.append(rec)

    successful_records = []
    count_hab_1 = 0
    count_hab_0 = 0

    # multiprocessing
    num_processes = min(mp.cpu_count(), 20)
    print(f"Using {num_processes} processes for parallel processing")
    with mp.Pool(processes=num_processes) as pool:
        results = list(tqdm.tqdm(
            pool.imap(process_single_record, balanced_records),
            total=len(balanced_records),
            desc="Processing datacubes"
        ))

    for success, rec, path in results:
        if success:
            count_hab_1 += 1 if rec['label'] == 1 else 0
            count_hab_0 += 1 if rec['label'] == 0 else 0
            successful_records.append(rec)

    # single-thread
    # discard_mask = [False for _ in balanced_records]
    # pre_rec = {'lat': None, 'lon': None, 'date': None, 'label': None}
    # for rec in balanced_records:
    #     print(f">>> Building datacube for {rec['lat']}, {rec['lon']} on {rec['date'].date()}")
        # Skip duplicate records on {date, lat, lon} from multiple samples with different cellcount
        # but will rewrite the same datacubes
        # if pre_rec['lat'] == rec['lat'] and pre_rec['lon'] == rec['lon'] and pre_rec['date'] == rec['date']:
        #     print(">>> Skipping...")
        #     discard_mask[balanced_records.index(rec)] = True
        #     continue
        # else:
        # path = build_datacube_for_record(rec)
        # if path is not None:
        #     count_hab_1 += 1 if rec['label'] == 1 else 0
        #     count_hab_0 += 1 if rec['label'] == 0 else 0
        #     pre_rec = rec
        # else:
        #     discard_mask[balanced_records.index(rec)] = True
    # final_records = [rec for rec, discard in zip(balanced_records, discard_mask) if not discard]

    print("---------- Summary -------------------")
    # save records with datacube generated to a CSV file

    final_records_df = pd.DataFrame(successful_records)
    final_records_df.to_csv(os.path.join(OUTPUT_DIR, "hab_sample_with_datacube.csv"), index=False)

    print(f"Discarded {len(balanced_records) - count_hab_1 - count_hab_0} events due to missing data")
    print(f"Total HAB events: {count_hab_1} (HAB) and {count_hab_0} (No HAB)")

