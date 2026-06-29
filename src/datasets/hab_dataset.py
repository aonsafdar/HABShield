# PyTorch Dataset for HABNet datacubes

import os
import shutil

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from src.utils.normalization_utils import load_fold_normalization_stats

# Expected datacube shape (T, H, W, M)
EXPECTED_T, EXPECTED_H, EXPECTED_W, EXPECTED_M = 10, 100, 100, 10


def _normalize_cube_to_shape(cube: np.ndarray, target: tuple) -> np.ndarray:
    """Crop or pad cube to (target_t, target_m, target_h, target_w). Input is (T, M, H, W)."""
    tt, tm, th, tw = target
    t, m, h, w = cube.shape
    out = np.zeros((tt, tm, th, tw), dtype=cube.dtype)
    ct, cm, ch, cw = min(t, tt), min(m, tm), min(h, th), min(w, tw)
    out[:ct, :cm, :ch, :cw] = cube[:ct, :cm, :ch, :cw]
    return out


def extract_fold_name_simple(model_name: str) -> str:
    """
    find 'outer_fold'
    """
    parts = model_name.split('_')
    for i, part in enumerate(parts):
        if part == 'outer':
            return '_'.join(parts[i:])

    raise ValueError(f"Cannot find {model_name}")


class HABDataset(Dataset):
    """
    PyTorch Dataset for loading spatiotemporal datacubes for HAB classification.

    Expects an index CSV or dataframe with columns:
      - cube_path: relative path to the .npy datacube file
      - label: integer label (0 = no HAB, 1 = HAB)

    Each datacube .npy file should have shape (T, H, W, M) where:
      T = number of time steps
      H = spatial height (pixels)
      W = spatial width (pixels)
      M = number of spectral/tidal channels

    The dataset will transpose each cube to (T, M, H, W) before converting to Tensor.
    """

    def __init__(self, index_rec: str or pd.DataFrame, cubes_dir: str, label_col='label', transform=None,
                 fold_index: int = None, fold_model_name = ''):
        """
        fold_index: for naming normalization stats file
        """
        self.cubes_dir = cubes_dir
        self.label_col = label_col
        self.transform = transform

        # Load index file
        if isinstance(index_rec, str):
            index_rec = pd.read_csv(index_rec)

        # filter out rows with missing labels
        index_rec = index_rec[index_rec[label_col].notna()]

        # load normalization configuration
        self.modal_list = ['bathymetry',
                      'chlor_a', 'Rrs_412', 'Rrs_443', 'Rrs_488', 'Rrs_531', 'Rrs_555', 'par', 'sst', 'chlor_a_terra']
        # from other data sources not in HABNet
                      # ['TMP', 'GUST', 'SNOWC', 'HGT', 'CRAIN', 'UGRD', 'VGRD', 'DSWRF', 'APCP', 'PRATE', 'TCDC', 'LCDC',
                      # 'SPFH', 'PRES', 'PWAT']
        self.selected_modal = [i for i in range(10)]
                               # + [self.modal_list.index('TMP')] + [self.modal_list.index('UGRD')]
                               # + [self.modal_list.index('VGRD')] + [self.modal_list.index('DSWRF')]
                               # + [self.modal_list.index('APCP')] + [self.modal_list.index('GUST')])

        stats_path = 'data/splits/custom_nested_cv_20251130_223623_date/modality_log_statistics.json'
        fold_name = extract_fold_name_simple(fold_model_name)
        means, stds = load_fold_normalization_stats(
            stats_path=stats_path,
            fold_name=fold_name,
            selected_modal=self.selected_modal,
            modal_list=self.modal_list,
        )
        self.mod_means = means.reshape(1, -1, 1, 1) # (T, M, H, W)
        self.mod_stds = stds.reshape(1, -1, 1, 1)
        # print(self.mod_means)

        if self.label_col not in index_rec.columns and self.label_col.upper() not in index_rec.columns:
            raise ValueError(f"Index CSV must contain {self.label_col} or {self.label_col.upper()} column")

        # Keep only rows whose .npy file exists and loads with expected shape (no invented data)
        existing_files = set(os.listdir(self.cubes_dir))

        def row_to_cube_file(row):
            lat = row['lat'] if 'lat' in index_rec.columns else row['LATITUDE']
            lon = row['lon'] if 'lon' in index_rec.columns else row['LONGITUDE']
            if 'date' in index_rec.columns:
                d = pd.to_datetime(row['date'])
            elif 'SAMPLE_DATE' in index_rec.columns:
                d = pd.to_datetime(row['SAMPLE_DATE'])
            else:
                return None
            return f"cube_lat{float(lat):.4f}_lon{float(lon):.4f}_date{d.strftime('%Y%m%d')}.npy"

        mask = index_rec.apply(lambda row: row_to_cube_file(row) in existing_files, axis=1)
        index_rec = index_rec.loc[mask].reset_index(drop=True)
        n_missing = mask.shape[0] - index_rec.shape[0]

        # Exclude rows whose file fails to load or has wrong shape (truncated/corrupt)
        def row_loads_ok(row):
            fname = row_to_cube_file(row)
            if fname not in existing_files:
                return False
            path = os.path.join(self.cubes_dir, fname)
            try:
                arr = np.load(path)
                if arr.ndim != 4 or arr.shape[0] != EXPECTED_T or arr.shape[3] != EXPECTED_M:
                    return False
                return True
            except (ValueError, OSError):
                return False

        mask = index_rec.apply(row_loads_ok, axis=1)
        n_bad_shape = index_rec.shape[0] - mask.sum()
        index_rec = index_rec.loc[mask].reset_index(drop=True)
        if n_missing > 0 or n_bad_shape > 0:
            import warnings
            warnings.warn(
                f"HABDataset: using only samples with existing, well-formed .npy files in {self.cubes_dir}. "
                f"Dropped {n_missing} rows (missing file), {n_bad_shape} rows (wrong/corrupt shape). "
                f"Using {len(index_rec)} samples.",
                UserWarning,
                stacklevel=2,
            )
        self.index = index_rec

    def __len__(self):
        # Total number of samples
        return len(self.index)

    def get_time_features(self, event_date):
        year_idx = event_date.year - 2016  # Start from 2016
        season_idx = (event_date.month % 12) // 3  # 0: Winter, 1: Spring, 2: Summer, 3: Autumn
        day_idx = event_date.timetuple().tm_yday - 1  # 0-365, start from 0 for ML

        time_features = torch.tensor([year_idx, season_idx, day_idx], dtype=torch.long) # (3,)
        return time_features

    def __getitem__(self, idx):
        # Read the row
        row = self.index.iloc[idx]
        event_lat = row['lat'] if 'lat' in self.index.columns else row['LATITUDE']
        event_lon = row['lon'] if 'lon' in self.index.columns else row['LONGITUDE']
        if 'date' in self.index.columns:
            event_date = pd.to_datetime(row['date'])
        elif 'SAMPLE_DATE' in self.index.columns:
            event_date = pd.to_datetime(row['SAMPLE_DATE'])
        elif 'uid' in self.index.columns:
            event_date = pd.to_datetime(row['uid'].split('_')[0])

        time_features = self.get_time_features(event_date)

        cube_file = f"cube_lat{event_lat:.4f}_lon{event_lon:.4f}_date{event_date.strftime('%Y%m%d')}.npy"
        # cube_file = f"stacked_lat{event_lat:.4f}_lon{event_lon:.4f}_date{event_date.strftime('%Y%m%d')}.npy"

        all_files = os.listdir(self.cubes_dir)
        if cube_file not in all_files:
            raise ValueError(f"Datacube file {cube_file} not found in {self.cubes_dir}")

        path = os.path.join(self.cubes_dir, cube_file)
        # Load datacube; only use files that load with expected shape (no zero-padding of corrupt/truncated data)
        cube = np.load(path)
        if cube.ndim != 4:
            raise ValueError(f"Unexpected datacube shape {cube.shape}, expected 4D array")

        # Reorder to (T, M, H, W)
        t, h, w, m = cube.shape
        cube = cube.transpose(0, 3, 1, 2)  # to align with (batch, channels, height, width)

        # Crop or pad only spatial dims (100x101 -> 100x100 is valid); reject wrong total size
        target_t, target_m, target_h, target_w = 10, len(self.selected_modal), 100, 100
        if t != target_t or m != target_m:
            raise ValueError(
                f"Datacube {cube_file} has (T,M)=({t},{m}), expected ({target_t},{target_m}); "
                "exclude this file or use a consistent dataset."
            )
        if h != target_h or w != target_w:
            cube = _normalize_cube_to_shape(cube, (target_t, target_m, target_h, target_w))

        cube = cube[:, self.selected_modal, :, :]  # (T, M, H, W)

        # Preprocess the cube
        # 1. HRRR having -999 values for missing url of certain days, not impact normalization than replace with 0
        cube = cube.astype(np.float32)
        cube[cube == -999] = np.nan
        # 2. Transformations
        ## a) log1p transform
        chl_idx = [self.modal_list.index('chlor_a'), self.modal_list.index('chlor_a_terra')]
        cube[:, chl_idx, :, :] = np.log1p(np.where(np.isnan(cube[:, chl_idx]), 0, cube[:, chl_idx]) + 1e-6)
        # from other data sources not in HABNet
        # apcp_idx = self.selected_modal.index(self.modal_list.index('APCP'))
        # cube[:, apcp_idx, :, :] = np.log1p(np.where(np.isnan(cube[:, apcp_idx]), 0, cube[:, apcp_idx]))
        # dswrf_idx = self.selected_modal.index(self.modal_list.index('DSWRF'))
        # cube[:, dswrf_idx, :, :] = np.log1p(np.where(np.isnan(cube[:, dswrf_idx]), 0, cube[:, dswrf_idx]))
        ## b) clip
        rrs_indices = [self.modal_list.index(f'Rrs_{i}') for i in [412, 443, 488, 531, 555]]
        cube[:, rrs_indices, :, :] = np.clip(np.where(np.isnan(cube[:, rrs_indices]), 0, cube[:, rrs_indices]), 0, 0.05)
        # 3. Replace any -999 values with 0
        cube = np.nan_to_num(cube, nan=0.0)
        # 4. Standardize
        cube = (cube - self.mod_means) / self.mod_stds

        # Convert to torch.Tensor
        tensor_cube = torch.from_numpy(cube).float()
        row_label = row[self.label_col]
        label = torch.tensor(int(row_label), dtype=torch.long)

        sample = {
            'cube': tensor_cube,
            'label': label,
            'filename': cube_file,
            'lat': event_lat,
            'lon': event_lon,
            'date': event_date.strftime('%Y-%m-%d'),
            'time_features': time_features,
        }

        if self.transform is not None:
            sample = self.transform(sample)

        return sample

# Example of using the dataset:
# from src.dataset import HABDataset
# train_ds = HABDataset(index_rec='data/processed/train_index.csv', cubes_dir='output/datacubes')
# train_loader = torch.utils.data.DataLoader(train_ds, batch_size=16, shuffle=True)

if __name__ == '__main__':
    # testing
    model_name = "CNNLSTM_vit_pwee_Temporal+6Norm_None_outer_fold_1_inner_fold_1"
    fold_name = extract_fold_name_simple(model_name)
    print(fold_name)  # outer_fold_1_inner_fold_1
    model_name = "CNNLSTM_vit_pwee_Temporal+6Norm_None_outer_fold_1_outer_train"
    fold_name = extract_fold_name_simple(model_name)
    print(fold_name)  # outer_fold_1_outer_train

    datacube_dir = '../../data/datacubes_bands_day1_2005onwards/'
    loader = HABDataset(index_rec=datacube_dir + 'hab_sample_with_datacube.csv', cubes_dir=datacube_dir)
    # sample = loader[0]
    # print("Keys:", sample.keys())
    # print("Cube shape:", sample['cube'].shape)
    # print("Label:", sample['label'].item())
    # print("Filename:", sample['filename'])
    # print("Location: Lat {}, Lon {}".format(sample['lat'], sample['lon']))
    # print("Date:", sample['date'])

    shapes = []
    count_wrong = 0
    correct_indices = []
    #todo Check  torch.Size([10, M, 100, 101])
    source_dir = datacube_dir
    target_dir = datacube_dir + 'wrongShape/'
    os.makedirs(target_dir, exist_ok=True)
    for i in range(len(loader)):
        if loader[i] is not None:
            shapes.append(loader[i]['cube'].shape)
            if loader[i]['cube'].shape != (1, 10, 100, 100):
                # print(loader[i])
                count_wrong += 1
                cube_file = loader[i]['filename']
                source_path = os.path.join(source_dir, cube_file)
                target_path = os.path.join(target_dir, cube_file)
                shutil.move(source_path, target_path)
            else:
                # to save new csv for the corrected cubes
                correct_indices.append(i)

    new_index_df = loader.index.iloc[correct_indices].reset_index(drop=True)
    new_index_path = datacube_dir + 'hab_sample_with_datacube_corrected.csv'
    new_index_df.to_csv(new_index_path, index=False)

    print("Total wrong shapes:", count_wrong)
    print(set(shapes))

