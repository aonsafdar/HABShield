# Sample code from CMEMS team

import copernicusmarine
import matplotlib.pyplot as plt

ds = copernicusmarine.open_dataset(dataset_id="cmems_obs-oc_glo_bgc-reflectance_nrt_l3-multi-4km_P1D",
                                   variables=["RRS412"],
                                   minimum_longitude=-11.36,
                                   maximum_longitude=-8.5,
                                   minimum_latitude=50.31,
                                   maximum_latitude=52.11, )
ds

# Plot
num_plots = len(ds.time)
nrows, ncols = 6, 4
fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(20, 30))
axes = axes.flatten()

for i in range(num_plots):
    rrs_data = ds.RRS412.isel(time=i)
    mesh = axes[i].pcolormesh(
        rrs_data.longitude,
        rrs_data.latitude,
        rrs_data.values,
        shading='auto',
        cmap='viridis')

axes[i].set_title(f"RRS412 - {str(ds.time.values[i])[:10]}")
axes[i].set_xlabel("Longitude")
axes[i].set_ylabel("Latitude")

fig.colorbar(mesh, ax=axes, orientation='vertical', fraction=0.02, pad=0.01, label='RRS412 Reflectance')
plt.tight_layout()
plt.show()
