"""Our copy of Google's TL63 ERA5 stores, which the demo atmosphere config trains and is scored on.

Google's stores (gs://neuralgcm/datasets/, multi-region US) are copied unchanged to us-central1, next to the GPUs.
`STORES` names them by the keyword arguments of the demo config's `get_config`
(`neuralgcm.training.ngcm_2_0.demo_hybrid_atmosphere_config`), which our training runs pass them as
(ai2cm/neuralgcm_ocean_temp's `scripts/atmosphere/run_demo_config.py`) and scoring reads them by (`ngcm_tools.scoring`).
"""

import xarray

_DATASETS = 'gs://ngcm-intermediate/datasets'
# 37 pressure levels; 2 m temperature, SST and sea ice among the surface fields; precipitation accumulated over the
# 6 h ending at each time (m)
STORES = {
    'pressure_era5_path': (
        f'{_DATASETS}/era5_pressure/1979-to-20260303_128x64_gauss_37-level_stride6h.zarr'
    ),
    'surface_era5_path': (
        f'{_DATASETS}/era5_surface/1979-to-20260303_128x64_gauss_surface_stride6h.zarr'
    ),
    'precip_era5_path': (
        f'{_DATASETS}/era5_surface/1979-to-20260303_128x64_gauss_total-precip-6h_stride6h.zarr'
    ),
}


def open_stores(
    stores: dict[str, str] | None = None,
) -> dict[str, xarray.Dataset]:
  """The stores, opened lazily, keyed as `STORES` (or `stores`, keyed the same way) keys them."""
  stores = STORES if stores is None else stores
  if set(stores) != set(STORES):
    raise ValueError(
        f'stores must be keyed as STORES, by {sorted(STORES)}; got'
        f' {sorted(stores)}'
    )
  return {
      key: xarray.open_zarr(path, chunks=None) for key, path in stores.items()
  }
