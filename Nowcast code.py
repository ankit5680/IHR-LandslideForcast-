# -*- coding: utf-8 -*-
"""
IHR Nowcasting — Full Pipeline
(GFS / GEFS forecast + GFS gridded fallback for missing IMERG days)
Author: GIS-Lab

Fallback behaviour for a HISTORY day when IMERG (via GEE) is missing:
    (a) IMERG Late from NASA GES DISC   -> real satellite obs, 0.1° grid
                                            (only if Earthdata creds are set)
    (b) GFS / GEFS gridded              -> same machinery as the forecast:
                                            that day's 00Z cycle, f006..f024
                                            summed to a 24h total, 0.25° grid
    (c) single-value constant           -> absolute last resort only

So every missing day is filled with a REAL GRID (never a smeared constant),
using GFS instead of the old Open-Meteo point fallback.

Notes:
  * For a PAST day, GFS is a short-range model forecast, not an observation.
    IMERG Late (option a) is the more faithful choice for antecedent-rainfall
    indicators; GFS (b) is the credential-free, consistent gap-filler.
  * NOMADS keeps ~10 days of GFS, so GFS history-fill works for recent gaps;
    older gaps fall through to the constant.
  * T+0 (today) can never come from IMERG (~14 h latency) — it always uses
    the GFS forecast.

Pipeline Steps:
  1. IMERG (15-day history) + GFS/GEFS forecast -> stacked indicators TIFF
  2. Load ML models -> predict landslide probability raster
  3. Multiply probability raster with LSM
  4. Compute percentile raster (top-10% only, ranked 90-100)
"""

# ──────────────────────────────────────────────
# USER SETTINGS  ← only section you need to edit
# ──────────────────────────────────────────────
FORECAST_DATE   = "2026-07-29"       # Target date (T+0), interpreted in UTC

SHAPEFILE_PATH  = r"Z:\IHR_nowcasting\New_IHR.shp"
MASK_SHP        = r"Z:\IHR_nowcasting\IHR.shp"
LSM_PATH        = r"Z:\IHR_nowcasting\LSM_new.tif"
MODELS_FOLDER   = r"Z:\IHR_nowcasting\Model"
OUTPUT_FOLDER   = r"Z:\IHR_nowcasting\Forecast_percentile_new"
TEMP_FOLDER     = r"Z:\IHR_nowcasting\_temp_pipeline_new"   # scratch, deleted at end

# Hydrological parameters
HIST_DAYS       = 15
K               = 0.9       # API decay factor
WET_THRESHOLD   = 1.0       # mm — threshold for a "wet day"

# ── Forecast source ───────────────────────────
FORECAST_MODEL  = "gfs"     # "gfs" (deterministic) or "gefs" (ensemble mean)
AUTO_CYCLE      = True      # auto-pick the latest available model cycle
CYCLE_HOUR      = "00"      # used only if AUTO_CYCLE = False (00/06/12/18 UTC)
AOI_BUFFER_DEG  = 1.0       # padding (deg) around AOI when subsetting GFS

# ── Missing-IMERG fallback ────────────────────
USE_IMERG_LATE  = True      # try IMERG Late (GES DISC) before GFS
EARTHDATA_USER  = ""        # <-- your NASA Earthdata Login username (optional)
EARTHDATA_PASS  = ""        # <-- your NASA Earthdata Login password (optional)
# If EARTHDATA_USER is blank, IMERG Late is skipped and GFS fills the gaps.
# ──────────────────────────────────────────────

import ee
import geemap
import os
import glob
import time
import shutil
import requests
import xarray as xr
import geopandas as gpd
import rioxarray
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from datetime import datetime, timedelta
from math import floor, ceil
from osgeo import gdal
import joblib

# ══════════════════════════════════════════════
# STEP 0 — Setup
# ══════════════════════════════════════════════
forecast_dt = datetime.strptime(FORECAST_DATE, "%Y-%m-%d")

os.makedirs(TEMP_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

stacked_tif   = os.path.join(TEMP_FOLDER, f"stacked_{FORECAST_DATE}.tif")
prob_tif      = os.path.join(TEMP_FOLDER, f"prob_{FORECAST_DATE}.tif")
combined_tif  = os.path.join(TEMP_FOLDER, f"combined_{FORECAST_DATE}.tif")
final_output  = os.path.join(OUTPUT_FOLDER, f"{FORECAST_DATE}.tif")


# ══════════════════════════════════════════════
# GFS / GEFS HELPERS  (used for BOTH forecast and history-gap fill)
# ══════════════════════════════════════════════
_GFS_FILTER  = "https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p25.pl"
_GEFS_FILTER = "https://nomads.ncep.noaa.gov/cgi-bin/filter_gefs_atmos_0p25s.pl"


def _grib_url(model, cycle_dt, fff, bbox):
    ymd = cycle_dt.strftime("%Y%m%d"); hh = cycle_dt.strftime("%H")
    W, S, E, N = bbox
    box = f"&leftlon={W}&rightlon={E}&toplat={N}&bottomlat={S}"
    if model == "gefs":
        return (f"{_GEFS_FILTER}?file=geavg.t{hh}z.pgrb2s.0p25.f{fff:03d}"
                f"&lev_surface=on&var_APCP=on{box}"
                f"&dir=%2Fgefs.{ymd}%2F{hh}%2Fatmos%2Fpgrb2sp25")
    return (f"{_GFS_FILTER}?file=gfs.t{hh}z.pgrb2.0p25.f{fff:03d}"
            f"&lev_surface=on&var_APCP=on{box}"
            f"&dir=%2Fgfs.{ymd}%2F{hh}%2Fatmos")


def _download_grib(url, out_path, tries=3, pause=3):
    for _ in range(tries):
        try:
            r = requests.get(url, timeout=180)
            if r.status_code == 200 and r.content[:4] == b"GRIB":
                with open(out_path, "wb") as fh:
                    fh.write(r.content)
                return True
        except Exception:
            pass
        time.sleep(pause)
    return False


def _fetch_bucket(model, cycle_dt, fff, bbox, workdir):
    p = os.path.join(workdir, f"{model}_{cycle_dt:%Y%m%d%H}_f{fff:03d}.grib2")
    if not os.path.exists(p):
        if not _download_grib(_grib_url(model, cycle_dt, fff, bbox), p):
            raise RuntimeError(f"{model.upper()} download failed for f{fff:03d}")
    da = rioxarray.open_rasterio(p)
    if da.rio.crs is None:
        da = da.rio.write_crs("EPSG:4326")
    da = da.isel(band=-1) if da.sizes.get("band", 1) > 1 else da.isel(band=0)
    return da.astype("float32")


def _fetch_daily_precip(model, cycle_dt, base_h, day_index, bbox, workdir):
    """Daily total (mm) = sum of the four 6-h buckets covering that 24-h window."""
    start_h = base_h + day_index * 24
    total = None
    for fff in (start_h + 6, start_h + 12, start_h + 18, start_h + 24):
        b = _fetch_bucket(model, cycle_dt, fff, bbox, workdir)
        total = b if total is None else total + b
    return total


def pick_cycle(model, forecast_dt, bbox, workdir):
    """(cycle_datetime, base_hours) for the forecast: latest ready cycle."""
    day0 = forecast_dt.replace(hour=0, minute=0, second=0, microsecond=0)
    if not AUTO_CYCLE:
        cyc = day0.replace(hour=int(CYCLE_HOUR))
        return cyc, int((day0 - cyc).total_seconds() // 3600) % 24
    for back in (0, 6, 12, 18, 24):
        cyc = day0 - timedelta(hours=back)
        try:
            _fetch_bucket(model, cyc, back + 6, bbox, workdir)
            print(f"  Using {model.upper()} cycle {cyc:%Y-%m-%d %HZ} (base offset {back} h)")
            return cyc, back
        except Exception:
            print(f"  {model.upper()} cycle {cyc:%Y-%m-%d %HZ} not ready, stepping back…")
    raise RuntimeError("No available GFS/GEFS cycle found for this date.")


def _to_template(daily2d, ref_tif):
    """Reproject a 2D lat/lon DataArray onto ref_tif's grid."""
    with rioxarray.open_rasterio(ref_tif) as t:
        tmpl2d = t.isel(band=0, drop=True).load()
    return daily2d.rio.write_crs("EPSG:4326").rio.reproject_match(
        tmpl2d, resampling=Resampling.bilinear)


def make_forecast_layer(model, cycle_dt, base_h, day_index, bbox, workdir, template):
    daily = _fetch_daily_precip(model, cycle_dt, base_h, day_index, bbox, workdir)
    tmpl2d = template.isel(band=0, drop=True)
    grid = daily.rio.write_crs("EPSG:4326").rio.reproject_match(
        tmpl2d, resampling=Resampling.bilinear)
    F = xr.full_like(template, 0.0, dtype="float32")
    F.values[0] = np.nan_to_num(grid.values).astype("float32")
    return F


def gfs_daily_grid_for_date(model, date_dt, bbox, workdir):
    """24h GFS/GEFS total (mm) for a past/current UTC day, as a 2D DataArray.
    Uses that day's 00Z cycle, stepping back through earlier cycles if needed."""
    day0 = date_dt.replace(hour=0, minute=0, second=0, microsecond=0)
    for back in (0, 6, 12, 18, 24):
        cyc = day0 - timedelta(hours=back)
        try:
            return _fetch_daily_precip(model, cyc, back, 0, bbox, workdir)
        except Exception:
            continue
    raise RuntimeError(f"No GFS/GEFS cycle covering {date_dt:%Y-%m-%d}")


def gfs_fill(model, ref_tif, date_dt, bbox, workdir):
    """Fill ref_tif band-1 with the GFS/GEFS 24h total for date_dt (gridded)."""
    daily = gfs_daily_grid_for_date(model, date_dt, bbox, workdir)
    grid  = _to_template(daily, ref_tif)
    with rasterio.open(ref_tif, "r+") as ds:
        ds.write(np.nan_to_num(grid.values).astype("float32"), 1)
    return True


# ══════════════════════════════════════════════
# IMERG LATE (NASA GES DISC) — optional gap fill
# ══════════════════════════════════════════════
_IMERGL_BASE = "https://gpm1.gesdisc.eosdis.nasa.gov/data/GPM_L3/GPM_3IMERGDL.07"


def earthdata_session(user, pw):
    class _S(requests.Session):
        AUTH_HOST = "urs.earthdata.nasa.gov"
        def rebuild_auth(self, prepared, response):
            h = prepared.headers
            if "Authorization" in h:
                o = requests.utils.urlparse(response.request.url)
                r = requests.utils.urlparse(prepared.url)
                if (o.hostname != r.hostname
                        and r.hostname != self.AUTH_HOST
                        and o.hostname != self.AUTH_HOST):
                    del h["Authorization"]
    s = _S(); s.auth = (user, pw)
    return s


def imerg_late_fill(ref_tif, date_dt, session, workdir):
    ymd  = date_dt.strftime("%Y%m%d")
    ddir = f"{_IMERGL_BASE}/{date_dt:%Y}/{date_dt:%m}"
    local = None
    for ver in ("V07B", "V07A", "V07C", "V07D"):
        fname = f"3B-DAY-L.MS.MRG.3IMERG.{ymd}-S000000-E235959.{ver}.nc4"
        r = session.get(f"{ddir}/{fname}", timeout=180, stream=True)
        if r.status_code == 200:
            local = os.path.join(workdir, fname)
            with open(local, "wb") as fh:
                for chunk in r.iter_content(1 << 20):
                    fh.write(chunk)
            break
        r.close()
    if local is None:
        return False

    dsx = xr.open_dataset(local)
    pr  = dsx["precipitation"]
    if "time" in pr.dims:
        pr = pr.isel(time=0)
    if "lat" in pr.dims and pr.dims[-1] == "lat":
        pr = pr.transpose("lat", "lon")
    pr = pr.rename({"lon": "x", "lat": "y"})
    pr = pr.where(pr >= 0).sortby("y").rio.write_crs("EPSG:4326")
    grid = _to_template(pr, ref_tif)
    dsx.close()

    with rasterio.open(ref_tif, "r+") as ds:
        ds.write(np.nan_to_num(grid.values, nan=0.0).astype("float32"), 1)
    return True


# ══════════════════════════════════════════════
# STEP 1 — IMERG + GFS/GEFS → Stacked Indicators
# ══════════════════════════════════════════════
print("=" * 55)
print("STEP 1: Building stacked rainfall indicators")
print("=" * 55)

# --- Earth Engine ---
try:
    ee.Initialize(project="ee-tryankitaa")
except Exception:
    ee.Authenticate()
    ee.Initialize(project="ee-tryankitaa")

# --- Load AOI ---
gdf = gpd.read_file(SHAPEFILE_PATH)
centroid_geom = gdf.to_crs(epsg=3857).geometry.centroid.to_crs(epsg=4326).iloc[0]
lon, lat = centroid_geom.x, centroid_geom.y
if gdf.crs != "EPSG:4326":
    gdf = gdf.to_crs("EPSG:4326")
aoi_geom = ee.FeatureCollection(gdf.__geo_interface__).geometry()

minx, miny, maxx, maxy = gdf.total_bounds
GFS_BBOX = (floor(minx) - AOI_BUFFER_DEG, floor(miny) - AOI_BUFFER_DEG,
            ceil(maxx)  + AOI_BUFFER_DEG, ceil(maxy)  + AOI_BUFFER_DEG)

# --- Earthdata session for IMERG Late (optional) ---
eds_session = None
if USE_IMERG_LATE and EARTHDATA_USER:
    eds_session = earthdata_session(EARTHDATA_USER, EARTHDATA_PASS)
    print("Missing-IMERG fill order: IMERG Late (GES DISC) -> GFS -> constant")
else:
    print("Missing-IMERG fill order: GFS -> constant  (IMERG Late disabled)")

# --- Open-Meteo point value (used ONLY for the constant last resort) ---
start_hist = (forecast_dt - timedelta(days=HIST_DAYS)).strftime('%Y-%m-%d')
end_fore   = (forecast_dt + timedelta(days=2)).strftime('%Y-%m-%d')
om_url = (
    f"https://api.open-meteo.com/v1/forecast?"
    f"latitude={lat}&longitude={lon}&daily=precipitation_sum&timezone=auto&"
    f"start_date={start_hist}&end_date={end_fore}"
)
om_precip = requests.get(om_url).json()['daily']['precipitation_sum']

# --- IMERG 15-day history ---
temp_files = []
print("\nDownloading 15-day IMERG history ...")
for i in range(1, HIST_DAYS + 1):
    current_dt = forecast_dt - timedelta(days=i)
    d_str  = current_dt.strftime('%Y-%m-%d')
    t_path = os.path.join(TEMP_FOLDER, f"hist_{i-1}.tif")

    ee_start = ee.Date(d_str)
    ee_end   = ee_start.advance(1, 'day')

    try:
        coll = ee.ImageCollection("NASA/GPM_L3/IMERG_V07").filterDate(ee_start, ee_end)
        if coll.size().getInfo() > 0:
            img = coll.select("precipitation").sum().multiply(0.5).clip(aoi_geom)
            geemap.ee_export_image(
                img.float(), filename=t_path,
                scale=11132, region=aoi_geom.bounds(), verbose=False
            )
            print(f"  [OK] {d_str}: IMERG (GEE)")
            temp_files.append(t_path)
            continue
        raise Exception("Empty collection")
    except Exception:
        pass

    # ── IMERG missing → gridded placeholder, then fill with a REAL grid ──
    val = om_precip[HIST_DAYS - i]
    placeholder = ee.Image.constant(val).clip(aoi_geom).rename("precipitation")
    geemap.ee_export_image(
        placeholder.float(), filename=t_path,
        scale=11132, region=aoi_geom.bounds(), verbose=False
    )

    filled = False
    # (a) IMERG Late — real satellite obs (if credentials set)
    if eds_session is not None:
        try:
            if imerg_late_fill(t_path, current_dt, eds_session, TEMP_FOLDER):
                filled = True
                print(f"  [~] {d_str}: filled from IMERG Late (GES DISC, gridded)")
        except Exception as ex:
            print(f"      IMERG Late failed ({ex}); trying GFS")
    # (b) GFS / GEFS gridded — model gap-fill
    if not filled:
        try:
            if gfs_fill(FORECAST_MODEL, t_path, current_dt, GFS_BBOX, TEMP_FOLDER):
                filled = True
                print(f"  [~] {d_str}: filled from {FORECAST_MODEL.upper()} (gridded)")
        except Exception as ex:
            print(f"      {FORECAST_MODEL.upper()} fill failed ({ex})")
    # (c) constant — absolute last resort
    if not filled:
        print(f"  [!] {d_str}: constant fallback used ({val} mm)")

    temp_files.append(t_path)

# --- Load history layers, establish template grid ---
print("\nComputing 7 indicators ...")
hist_layers = []
for f in temp_files:
    with rioxarray.open_rasterio(f) as src:
        hist_layers.append(src.load().astype("float32"))

template = hist_layers[0]
if template.rio.crs is None:
    template = template.rio.write_crs("EPSG:4326")

# --- Forecast layers from GFS/GEFS ---
print(f"\nFetching {FORECAST_MODEL.upper()} forecast grids (T+0, T+1, T+2) ...")
gfs_cycle, base_h = pick_cycle(FORECAST_MODEL, forecast_dt, GFS_BBOX, TEMP_FOLDER)

F_T0 = make_forecast_layer(FORECAST_MODEL, gfs_cycle, base_h, 0, GFS_BBOX, TEMP_FOLDER, template)
F_T1 = make_forecast_layer(FORECAST_MODEL, gfs_cycle, base_h, 1, GFS_BBOX, TEMP_FOLDER, template)
F_T2 = make_forecast_layer(FORECAST_MODEL, gfs_cycle, base_h, 2, GFS_BBOX, TEMP_FOLDER, template)
print(f"  T+0 mean={float(F_T0.mean()):.2f} mm | "
      f"T+1 mean={float(F_T1.mean()):.2f} mm | "
      f"T+2 mean={float(F_T2.mean()):.2f} mm")

# Concat order preserved: [T+2, T+1, T+0, hist0 … hist14]
full_stack = xr.concat([F_T2, F_T1, F_T0] + hist_layers, dim="band")

R1        = full_stack.isel(band=2)
R3        = full_stack.isel(band=slice(0, 3)).sum(dim="band")
R7        = full_stack.isel(band=slice(0, 7)).sum(dim="band")
R15       = full_stack.isel(band=slice(2, 17)).sum(dim="band")

weights   = np.array([K**i for i in range(HIST_DAYS)], dtype="float32")
api_data  = full_stack.isel(band=slice(2, 17))
API       = (api_data * weights.reshape(-1, 1, 1)).sum(dim="band")

Max_72h   = full_stack.rolling(band=3).sum().max(dim="band")
wet_mask  = full_stack.isel(band=slice(2, 12)) > WET_THRESHOLD
WetDays_10 = wet_mask.sum(dim="band").astype("float32")

final_ds = xr.Dataset({
    "R1": R1,
    "R3": R3,
    "R7": R7,
    "R15": R15,
    "Max_72h": Max_72h,
    "WetDays_10": WetDays_10,
    "API_0.9": API,
})
final_ds.rio.write_crs("EPSG:4326", inplace=True)
for var in final_ds.data_vars:
    final_ds[var].rio.write_nodata(-9999, inplace=True)

print(f"Saving stacked TIFF → {stacked_tif}")
final_ds.rio.clip(gdf.geometry, gdf.crs).rio.to_raster(stacked_tif)
del hist_layers, full_stack, final_ds

# ══════════════════════════════════════════════
# STEP 2 — ML Prediction → Probability Raster
# ══════════════════════════════════════════════
print("\n" + "=" * 55)
print("STEP 2: ML model prediction")
print("=" * 55)

ds = gdal.Open(stacked_tif)
cols, rows = ds.RasterXSize, ds.RasterYSize
DATA = ds.ReadAsArray().reshape(ds.RasterCount, -1).T.astype(np.float32)

nodata_in = ds.GetRasterBand(1).GetNoDataValue()
if nodata_in is not None:
    DATA[DATA == nodata_in] = 0

model_files = sorted(glob.glob(os.path.join(MODELS_FOLDER, "*.pkl")))
print(f"Found {len(model_files)} model(s). Predicting ...")

running_sum = np.zeros(DATA.shape[0], dtype=np.float32)
for f in model_files:
    model = joblib.load(f)
    running_sum += model.predict_proba(DATA)[:, 1]
    del model

avg_prob = (running_sum / len(model_files)).reshape(rows, cols)
del DATA, running_sum

vsi_temp = "/vsimem/prob_unmasked.tif"
driver   = gdal.GetDriverByName("GTiff")
tmp_ds   = driver.Create(vsi_temp, cols, rows, 1, gdal.GDT_Float32)
tmp_ds.SetGeoTransform(ds.GetGeoTransform())
tmp_ds.SetProjection(ds.GetProjection())
tmp_ds.GetRasterBand(1).WriteArray(avg_prob)
tmp_ds.GetRasterBand(1).SetNoDataValue(-9999)
tmp_ds = None

print("Warping + clipping to mask shapefile ...")
gdal.Warp(
    prob_tif, vsi_temp,
    dstSRS="EPSG:32644",
    xRes=100, yRes=100,
    resampleAlg="nearest",
    cutlineDSName=MASK_SHP,
    cropToCutline=True,
    dstNodata=-9999,
    warpOptions=["CUTLINE_ALL_TOUCHED=TRUE"],
    creationOptions=["COMPRESS=LZW", "TILED=YES"],
    multithread=True,
)
gdal.Unlink(vsi_temp)
print(f"Probability raster → {prob_tif}")

# ══════════════════════════════════════════════
# STEP 3 — Multiply Probability × LSM
# ══════════════════════════════════════════════
print("\n" + "=" * 55)
print("STEP 3: Multiplying probability × LSM")
print("=" * 55)

with rasterio.open(prob_tif) as src1:
    master_meta      = src1.meta.copy()
    master_data      = src1.read(1)
    master_transform = src1.transform
    master_crs       = src1.crs
    master_width     = src1.width
    master_height    = src1.height
    master_nodata    = src1.nodata

with rasterio.open(LSM_PATH) as src2:
    resampled_lsm = np.zeros((master_height, master_width), dtype=np.float32)
    reproject(
        source=rasterio.band(src2, 1),
        destination=resampled_lsm,
        src_transform=src2.transform,
        src_crs=src2.crs,
        dst_transform=master_transform,
        dst_crs=master_crs,
        resampling=Resampling.bilinear,
    )
    lsm_nodata = src2.nodata

mask = (master_data == master_nodata)
if lsm_nodata is not None:
    mask |= (resampled_lsm == lsm_nodata)

result = master_data.astype(np.float64) * resampled_lsm.astype(np.float64)
if master_nodata is not None:
    result[mask] = master_nodata

master_meta.update(dtype=rasterio.float32, nodata=master_nodata)
with rasterio.open(combined_tif, 'w', **master_meta) as dst:
    dst.write(result.astype(np.float32), 1)

print(f"Combined raster → {combined_tif}")

# ══════════════════════════════════════════════
# STEP 4 — Percentile Raster (top-10% only)
# ══════════════════════════════════════════════
print("\n" + "=" * 55)
print("STEP 4: Computing percentile raster (top 10%)")
print("=" * 55)

with rasterio.open(combined_tif) as src:
    data    = src.read(1)
    nodata  = src.nodata
    meta    = src.meta.copy()

valid_mask  = (data != nodata) if nodata is not None else np.ones(data.shape, dtype=bool)
valid_data  = data[valid_mask]

p90_threshold = np.percentile(valid_data, 90)

out_nodata     = nodata if nodata is not None else -9999
output_raster  = np.full(data.shape, out_nodata, dtype=np.float32)

top_10_mask    = (data >= p90_threshold) & valid_mask
top_10_values  = data[top_10_mask]

sorted_all        = np.sort(valid_data)
percentile_ranks  = np.searchsorted(sorted_all, top_10_values) / len(valid_data) * 100

output_raster[top_10_mask] = percentile_ranks

meta.update(dtype=rasterio.float32, nodata=out_nodata)
with rasterio.open(final_output, 'w', **meta) as dst:
    dst.write(output_raster, 1)

print(f"\n[DONE] Final percentile raster saved → {final_output}")
print(f"   Rank range of retained pixels: "
      f"{percentile_ranks.min():.2f} – 100.00")

# ══════════════════════════════════════════════
# CLEANUP
# ══════════════════════════════════════════════
print("\nCleaning up temporary files ...")
try:
    shutil.rmtree(TEMP_FOLDER)
    print(f"Removed temp folder: {TEMP_FOLDER}")
except Exception as e:
    print(f"Warning during cleanup: {e}")

print("\nPipeline complete for", FORECAST_DATE)