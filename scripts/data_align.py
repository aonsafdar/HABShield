import copernicusmarine
import xarray as xr
import pandas as pd
import os, warnings
from src.utils import ensure_dir

warnings.filterwarnings('ignore')

year = '2020'

df = pd.read_csv("../data/copernicus/processed/IE04_combined/IE04_2020_daily_EO_features.csv")
df['time'] = pd.to_datetime(df['time'])

feat_list = ['RRS412', 'RRS443', 'RRS490', 'RRS555', 'RRS670', 'CHL', 'SPM']

df = df[df[feat_list].notna().any(axis=1)]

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
df['HAB'] = 0
df['toxin_type'] = ''

print(df.info())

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
        (df['time'] >= t0) &
        (df['time'] <= t1) &
        (df['latitude'].sub(lat0).abs() <= radius) &
        (df['longitude'].sub(lon0).abs() <= radius)
    )

    df.loc[mask, 'HAB'] = 1
    df.loc[mask, 'toxin_type'] = toxin

outdir = "/Users/gjy/HABShield/data/copernicus/processed/IE04_combined"
ensure_dir(outdir)

# drop: true
# L: has HAB label
csv_path = os.path.join(outdir, f"IE04_{year}_daily_EO_features_dropL.csv")
df.to_csv(csv_path, index=False, float_format="%.4f")
print("Done: created and saved at:", csv_path)
