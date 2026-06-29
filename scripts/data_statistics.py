import copernicusmarine
import xarray as xr
import pandas as pd
import os
import warnings

warnings.filterwarnings('ignore')

datasetID = 'cmems_obs-oc_atl_bgc-plankton_my_l3-olci-1km_P1D'
# 'cmems_obs-oc_atl_bgc-reflectance_my_l3-multi-1km_P1D'
# 'cmems_obs_oc_nws_bgc_tur-spm-chl_nrt_l3-hr-mosaic_P1D-m'

feature = 'CHL'

# IE04
port_lon = slice(-11.36, -8.5)  # longitude
port_lat = slice(50.31, 52.11)  # latitude

DS = copernicusmarine.open_dataset(dataset_id=datasetID)
port_T = DS.CHL.sel(longitude=port_lon, latitude=port_lat)  # Specify feature here

for year in range(2020, 2021):
    fetch_date = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
    subset_T = port_T.sel(time=fetch_date).isel()

    # same for each day
    total_count = subset_T.isel(time=0).size  # 不准确，因为只有海边20km区域，不是整个划定区域！

    nonnull_count = subset_T.count(dim=['latitude', 'longitude'])
    nonnull_ratio = nonnull_count / total_count

    max_value = subset_T.max(dim=['latitude', 'longitude'])
    avg_value = subset_T.mean(dim=['latitude', 'longitude'])
    # threshold
    count_gt_1 = (subset_T > 1).sum(dim=['latitude', 'longitude'])
    ratio_gt_1 = (subset_T > 1).sum(dim=['latitude', 'longitude']) / nonnull_count
    # exceed_12 = max_chl > 12
    # count_gt_12 = (subset_T > 12).sum(dim=['latitude', 'longitude'])
    # ratio_gt_12 = (subset_T > 12).sum(dim=['latitude', 'longitude']) / nonnull_count

    ds_stats = xr.Dataset({
        'total_count':    (['time'], [total_count] * subset_T.time.size),
        'nonnull_count':  nonnull_count,
        'nonnull_ratio':  nonnull_ratio,
        'max_value':        max_value,
        'avg_value':        avg_value,
        # 'exceed_12':      exceed_12,
        'count_gt_1':     count_gt_1,
        'ratio_gt_1':     ratio_gt_1,
        # 'count_gt_12':    count_gt_12,
        # 'ratio_gt_12':    ratio_gt_12
    }, coords={'time': subset_T.time})

    df = ds_stats.to_dataframe().reset_index()
    df = df.round(4)
    # save
    outdir = f"IE04_{feature}"
    os.makedirs(outdir, exist_ok=True)
    csv_path = os.path.join(outdir, f"IE04_{year}_daily_{feature}_stats.csv")
    df.to_csv(csv_path, index=False)
    print("向量化统计完成，结果保存在：", csv_path)
