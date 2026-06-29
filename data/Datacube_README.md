# Dataset Overview

Refer to _HABNet_

## 1. Label Definition

Ground truth is based on historical *K. brevis* cell counts: https://habsos.noaa.gov/

**Preprocessing**: `habsos/preprocess_habsos_event.py`
* Region of Interest (ROI): Florida Coastal Waters (Gulf of Mexico)，**[-88.0°W, 24.0°N] to [-80.0°E, 30.5°N]**
* Time Period: **2016-10-18 to 2024-03-25** (2716 days)
* Path: `habsos/processed_habsos_2016_2024.csv`
* Total Samples: 8,848 events (Positive: 4,424 | Negative: 4,424)
  * **Positive (Class 1): >50,000 cells/L** (Bloom level).
  * **Negative (Class 0): = 0 cells/L** (Absence).
  * Excluded: Samples with counts between and are dropped for distinct class separation.

## 2. The "Datacube"

**Construction**: `src/habnet/build_datacube.py`

**Example**: `datacubes_habnet_day10_2016_2024/preview/preview_lat24.4677_lon-81.7820_date20171107.png`

![datacube example preview](datacubes_habnet_day10_2016_2024/preview/preview_lat24.4677_lon-81.7820_date20171107.png)

Each sample is a spatiotemporal datacube representing a 10-day historical window over a 100x100km area.

* **Image Center:** `(lat, lon) = (_24.4677_, _-81.7820_)`
* **Shape:** `(T, H, W, C) = (10, 100, 100, 10)`
* **T (Time):** 10 days (from 29 Oct 2017 to sample date **(07 Nov 2017)**).
* **H, W (Spatial):** 100 x 100 pixels (1km/pixel resolution).
* **C (Channels):** 10 input features (see Dictionary below).
  * Without `MODISA bimonthly Chl-a`, `MODISA background anomaly`, not available now
  
### Channel Dictionary
The last dimension (Channels) follows this order.

| Index | Feature Name                                          | Source        | Unit/Description | Missing Value            |
| --- |-------------------------------------------------------|---------------| --- |--------------------------|
| **0** | `Bathymetry`                                          | [GEBCO](https://www.gebco.net/data-products/gridded-bathymetry-data#global)         | Depth (meters), static map | (No missing value)       |
| **1** | `Chl-a`                                               | [MODISA](https://oceandata.sci.gsfc.nasa.gov/l3/) (Aqua) | Chlorophyll-a concentration | **0.0 ('Sparse' issue)** |
| **2-6** | `Rrs_412`, `Rrs_443`, `Rrs_488`, `Rrs_531`, `Rrs_555` | MODISA        | Remote Sensing Reflectance (5 bands) | 0.0                      |
| **7** | `PAR`                                                 | MODISA        | Photosynthetically Active Radiation | 0.0                      |
| **8** | `SST`                                                 | MODISA        | Sea Surface Temperature (°C) | 0.0                      |
| **9** | `Chl-a_terra`                                         | [MODIST](https://oceandata.sci.gsfc.nasa.gov/l3/) (Terra) | Chlorophyll-a concentration | 0.0                      |

### Dealing with Sparse Data - Satellite Image
* **Indicate unacceptable sparsity:** `Chl-a`, the channel _1_, is the most important modality within the chosen set.
* **Discard Threshold:** if more than half of the datapoints within the Chl-a modality (averaged over the entire temporal range) are missing
* **Total samples used:** **6,681 events (Positive: 3,850 | Negative: 2,831)** `habsos/hab_sample_with_datacube.csv`

### Temporal Splitting: 
`data/splits/custom_nested_cv_20251130_223623_date`

* Data must be split by **Date**. Random shuffling will cause data leakage because satellite images from consecutive days overlap significantly.




