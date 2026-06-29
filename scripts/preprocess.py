import copernicusmarine
import xarray as xr
import pandas as pd
import os
import warnings
from src.utils import ensure_dir

warnings.filterwarnings('ignore')

# list the dataset and the corresponding features
dataset_list = [
    {
        'dataset_id': 'cmems_obs-oc_atl_bgc-reflectance_my_l3-multi-1km_P1D',
        'feature': ['RRS412', 'RRS443', 'RRS490', 'RRS555', 'RRS670']
    },
    {
        'dataset_id': 'cmems_obs-oc_atl_bgc-plankton_my_l3-olci-1km_P1D',
        'feature': ['CHL'],
    },
    {
        'dataset_id': 'cmems_obs-oc_atl_bgc-transp_my_l3-multi-1km_P1D',
        'feature': ['SPM'],
    }
]

# selected region: IE04
port_lon = slice(-11.36, -8.5)  # longitude
port_lat = slice(50.31, 52.11)  # latitude

# run for each year
years = [2020]

for year in years:
    print(f"\n>>> For {year}:")
    start_date = f"{year}-01-01"
    end_date = f"{year}-12-31"
    time_index = pd.date_range(start=start_date, end=end_date, freq='D')

    # loop into each dataset
    ds_list = []

    for item in dataset_list:
        ds_id = item['dataset_id']
        feat_list = item['feature']
        print(f">>> Processing dataset: {ds_id} to extract features: {feat_list}.")

        # open CopernicusMarine dataset
        DS = copernicusmarine.open_dataset(dataset_id=ds_id)
        # get the subset for the defined period and area (one or multiple features together)
        ds_sub = DS[feat_list].sel(
            longitude=port_lon,
            latitude=port_lat,
            time=time_index
        )  # xarray.Dataset, shape=(time, lat, lon) for features

        # statistics for NaN
        nan_counts = {}
        for feat in feat_list:
            total_nan = ds_sub[feat].isnull().sum(dim=['time', 'latitude', 'longitude']).values.item()
            nan_counts[feat] = int(total_nan)
        print("#NaN:", nan_counts)
        # >> #NaN: {'RRS412': 13588922, 'RRS443': 13588922, 'RRS490': 13588922, 'RRS555': 13591785, 'RRS670': 13588922}
        # >> #NaN: {'CHL': 13922078}
        # >> #NaN: {'SPM': 12869988}

        # drop all NaN line, except for time/lat/lon >>> **time-consuming**
        # ds_sub = ds_sub.dropna(dim='time', how='all', subset=feat_list) \
        #     .dropna(dim='latitude', how='all', subset=feat_list) \
        #     .dropna(dim='longitude', how='all', subset=feat_list)

        # to_array 会把多个 feature 变成一个额外的 'variable' 维
        mask = (
            ds_sub[feat_list]
            .to_array(dim='variable')  # dims: (variable, time, latitude, longitude)
            .any(dim='variable')  # dims: (time, latitude, longitude), True if any feature non-NaN
        )
        ds_sub = ds_sub.where(mask, drop=True)

        # add into the final DataFrame
        ds_list.append(ds_sub)

    # Outer Join the above xarray
    ds_merged = xr.merge(ds_list)
    # convert into DataFrame
    df_merged = ds_merged.to_dataframe().reset_index()

    df_merged = pd.read_csv("data/copernicus/processed/IE04_combined/IE04_2020_daily_EO_features.csv")

    ##
    sampling_events = [
        {  # Tahilla
            'latitude': 51.82,
            'longitude': -9.82,
            'start': '2020-05-26',
            'end': '2020-09-07',
            'toxin': 'DSP'  # Diarrhetic Shellfish Poison
        },
        {  # Kilmakilloge
            'latitude': 51.77,
            'longitude': -9.81,
            'start': '2020-05-18',
            'end': '2020-09-28',
            'toxin': 'DSP'  # e.g. Paralytic Shellfish Poison
        },
        {  # Ardgroom
            'latitude': 51.76,
            'longitude': -9.88,
            'start': '2020-05-19',
            'end': '2020-09-15',
            'toxin': 'DSP'
        },
        {  # Gouleenacoush
            'latitude': 51.75,
            'longitude': -9.92,
            'start': '2020-06-09',
            'end': '2020-08-31',
            'toxin': 'DSP'
        },
        {  # Cleandra
            'latitude': 51.74,
            'longitude': -9.93,
            'start': '2020-05-25',
            'end': '2020-05-25',
            'toxin': 'DSP'
        },
        {  # Dunmanus Bay
            'latitude': 51.61,
            'longitude': -9.55,
            'start': '2020-08-09',
            'end': '2020-08-30',
            'toxin': 'DSP'
        }
    ]

    # initialize HAB label
    df_merged['HAB'] = 0
    df_merged['toxin_type'] = None

    # update with Marine Institute sampling results
    for ev in sampling_events:
        lat0, lon0 = ev['latitude'], ev['longitude']
        t0, t1 = pd.to_datetime(ev['start']), pd.to_datetime(ev['end'])
        toxin = ev['toxin']

        # align with exact coordinates
        # mask = (
        #         (df_merged['latitude'] == lat0) &
        #         (df_merged['longitude'] == lon0) &
        #         (df_merged['time'] >= t0) &
        #         (df_merged['time'] <= t1)
        # )

        # align with surrounding area, like 11km (Lon) × 7km (Lat)
        radius = 0.1
        mask = (
            (df_merged['time'] >= t0) &
            (df_merged['time'] <= t1) &
            (df_merged['latitude'].sub(lat0).abs() <= radius) &
            (df_merged['longitude'].sub(lon0).abs() <= radius)
        )

        df_merged.loc[mask, 'HAB'] = 1
        df_merged.loc[mask, 'toxin_type'] = toxin

    outdir = "/Users/gjy/HABShield/data/copernicus/processed/IE04_combined"
    ensure_dir(outdir)

    # drop: true
    # L: has HAB label
    csv_path = os.path.join(outdir, f"IE04_{year}_daily_EO_features_dropL.csv")
    df_merged.to_csv(csv_path, index=False, float_format="%.4f")
    print("Done: created and saved at:", csv_path)