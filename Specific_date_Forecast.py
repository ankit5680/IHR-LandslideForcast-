# -*- coding: utf-8 -*-
"""
Created on Sun May 17 10:51:27 2026

@author: GIS-Lab
"""

# -*- coding: utf-8 -*-
"""
IHR Nowcasting — Full Pipeline (Batch Mode)
Author: GIS-Lab

Pipeline Steps (run for every date in DATE_START → DATE_END):
  1. Compute 7 IMERG indicators server-side on Earth Engine → download & stack locally
  2. Load ML models → predict landslide probability raster
  3. Multiply probability raster × LSM  (kept in temp, deleted after)
  4. Compute percentile raster (top-10% pixels as rank 90–100)  ← ONLY file saved

Usage:
  Set DATE_START / DATE_END in USER SETTINGS and run.
  SKIP_EXISTING = True lets you safely resume an interrupted batch run.
  All intermediate files are cleaned up after each date automatically.
"""

# ──────────────────────────────────────────────
# USER SETTINGS  ← only section you need to edit
# ──────────────────────────────────────────────
DATE_START  = "2022-06-01"   # First date to process
DATE_END    = "2024-10-01"   # Last  date to process (inclusive)

SHAPEFILE_PATH = r"Z:\IHR_nowcasting\New_IHR.shp"
MASK_SHP       = r"Z:\IHR_nowcasting\IHR.shp"
LSM_PATH       = r"Z:\IHR_nowcasting\Future_projections\LSM_1KM.TIF"
MODELS_FOLDER  = r"Z:\IHR_nowcasting\Model"
OUTPUT_FOLDER  = r"Z:\IHR_nowcasting\Future_projections\Baseline_forecast_2022-06-01 to 2024-10-01"  # ← only output kept

# Internal scratch folder (wiped per date, fully deleted at the end)
TEMP_FOLDER    = r"Z:\IHR_nowcasting\_temp_pipeline"

# Hydrological parameters
HIST_DAYS      = 15
K              = 0.9    # API decay factor
WET_THRESHOLD  = 1.0    # mm — threshold for a "wet day"

# Skip dates whose percentile output already exists (safe to resume a crashed run)
SKIP_EXISTING  = True
# ──────────────────────────────────────────────

import ee
import geemap
import os
import glob
import shutil
import xarray as xr
import geopandas as gpd
import rioxarray
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
from datetime import datetime, timedelta
from osgeo import gdal
import joblib

# ══════════════════════════════════════════════
# ONE-TIME SETUP
# ══════════════════════════════════════════════
os.makedirs(TEMP_FOLDER,   exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Earth Engine — initialise once for the whole batch
try:
    ee.Initialize(project="ee-tryankitaa")
except Exception:
    ee.Authenticate()
    ee.Initialize(project="ee-tryankitaa")

# Load AOI shapefile once
gdf = gpd.read_file(SHAPEFILE_PATH)
if gdf.crs != "EPSG:4326":
    gdf = gdf.to_crs("EPSG:4326")
aoi_geom      = ee.FeatureCollection(gdf.__geo_interface__).geometry()
export_region = aoi_geom.bounds()

# Pre-load model list once (same models used for every date)
model_files = sorted(glob.glob(os.path.join(MODELS_FOLDER, "*.pkl")))
if not model_files:
    raise FileNotFoundError(f"No .pkl models found in {MODELS_FOLDER}")
print(f"Found {len(model_files)} model(s).")

# Build full date list
start_dt  = datetime.strptime(DATE_START, "%Y-%m-%d")
end_dt    = datetime.strptime(DATE_END,   "%Y-%m-%d")
all_dates = []
cur = start_dt
while cur <= end_dt:
    all_dates.append(cur.strftime("%Y-%m-%d"))
    cur += timedelta(days=1)

print(f"Total dates to process: {len(all_dates)}  ({DATE_START} → {DATE_END})\n")
failed_dates = []

# ══════════════════════════════════════════════
# MAIN LOOP — one full pipeline run per date
# ══════════════════════════════════════════════
for FORECAST_DATE in all_dates:

    final_output = os.path.join(OUTPUT_FOLDER, f"{FORECAST_DATE}.tif")

    if SKIP_EXISTING and os.path.exists(final_output):
        print(f"[SKIP] {FORECAST_DATE} — output already exists.")
        continue

    print("\n" + "█" * 55)
    print(f"  Processing: {FORECAST_DATE}")
    print("█" * 55)

    # Per-date temp paths (all deleted in the finally block below)
    stacked_tif  = os.path.join(TEMP_FOLDER, f"stacked_{FORECAST_DATE}.tif")
    prob_tif     = os.path.join(TEMP_FOLDER, f"prob_{FORECAST_DATE}.tif")
    combined_tif = os.path.join(TEMP_FOLDER, f"combined_{FORECAST_DATE}.tif")

    try:
        # ──────────────────────────────────────
        # STEP 1 — IMERG Server-Side Indicators → Stack
        # ──────────────────────────────────────
        print("\n[STEP 1] Building stacked rainfall indicators ...")

        t_end   = ee.Date(FORECAST_DATE).advance(1, 'day')
        t_start = t_end.advance(-HIST_DAYS, 'day')

        imerg_coll = (
            ee.ImageCollection("NASA/GPM_L3/IMERG_V07")
            .select("precipitation")
            .filterDate(t_start, t_end)
            .filterBounds(aoi_geom)
        )

        def get_daily(date_obj):
            date = ee.Date(date_obj)
            return (imerg_coll
                    .filterDate(date, date.advance(1, 'day'))
                    .sum().multiply(0.5)
                    .set('system:time_start', date.millis()))

        date_list  = ee.List.sequence(0, HIST_DAYS - 1).map(
            lambda d: t_end.advance(ee.Number(d).add(1).multiply(-1), 'day')
        )
        daily_ic   = ee.ImageCollection(date_list.map(get_daily))
        daily_list = daily_ic.toList(HIST_DAYS)

        # Compute 7 indicators server-side
        R1         = ee.Image(daily_list.get(0)).rename("R1")
        R3         = ee.ImageCollection(daily_list.slice(0, 3)).sum().rename("R3")
        R7         = ee.ImageCollection(daily_list.slice(0, 7)).sum().rename("R7")
        R15        = ee.ImageCollection(daily_list).sum().rename("R15")
        WetDays_10 = (ee.ImageCollection(daily_list.slice(0, 10))
                      .map(lambda img: img.gt(WET_THRESHOLD))
                      .sum().rename("WetDays_10"))

        def calc_rolling_3d(i):
            return ee.ImageCollection(daily_list.slice(i, ee.Number(i).add(3))).sum()
        Max_72h = (ee.ImageCollection(
                       ee.List.sequence(0, HIST_DAYS - 3).map(calc_rolling_3d))
                   .max().rename("Max_72h"))

        weights       = ee.List.sequence(0, HIST_DAYS - 1).map(
            lambda i: ee.Number(K).pow(i))
        weighted_imgs = ee.List.sequence(0, HIST_DAYS - 1).map(
            lambda i: ee.Image(daily_list.get(i)).multiply(ee.Number(weights.get(i))))
        API = ee.ImageCollection(weighted_imgs).sum().rename("API_09")

        indicators = {
            "R1": R1, "R3": R3, "R7": R7, "R15": R15,
            "Max_72h": Max_72h, "WetDays_10": WetDays_10, "API_09": API
        }

        # Download each indicator
        ind_files = []
        for name, img in indicators.items():
            t_path = os.path.join(TEMP_FOLDER, f"temp_{name}.tif")
            try:
                geemap.ee_export_image(
                    img.clip(aoi_geom).float(),
                    filename=t_path,
                    scale=11132,
                    region=export_region,
                    file_per_band=False,
                )
                print(f"  [✔] {name}")
                ind_files.append(t_path)
            except Exception as e:
                print(f"  [✘] {name}: {e}")

        # Stack locally & clip to shapefile
        band_data = []
        for f in ind_files:
            with rioxarray.open_rasterio(f) as src:
                data   = src.load()
                b_name = os.path.basename(f).replace("temp_", "").replace(".tif", "")
                data   = data.assign_coords(band=[b_name])
                band_data.append(data)

        stacked = xr.concat(band_data, dim="band").rio.clip(gdf.geometry, gdf.crs)
        stacked.rio.to_raster(stacked_tif)
        del band_data, stacked

        for f in ind_files:        # remove per-indicator downloads immediately
            try: os.remove(f)
            except Exception: pass

        # ──────────────────────────────────────
        # STEP 2 — ML Prediction → Probability Raster
        # ──────────────────────────────────────
        print("\n[STEP 2] ML model prediction ...")

        ds         = gdal.Open(stacked_tif)
        cols, rows = ds.RasterXSize, ds.RasterYSize
        DATA       = ds.ReadAsArray().reshape(ds.RasterCount, -1).T.astype(np.float32)

        nodata_in = ds.GetRasterBand(1).GetNoDataValue()
        if nodata_in is not None:
            DATA[DATA == nodata_in] = 0

        running_sum = np.zeros(DATA.shape[0], dtype=np.float32)
        for mf in model_files:
            model = joblib.load(mf)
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

        gdal.Warp(
            prob_tif, vsi_temp,
            dstSRS="EPSG:32644",
            xRes=1000, yRes=1000,
            resampleAlg="nearest",
            cutlineDSName=MASK_SHP,
            cropToCutline=True,
            dstNodata=-9999,
            warpOptions=["CUTLINE_ALL_TOUCHED=TRUE"],
            creationOptions=["COMPRESS=LZW", "TILED=YES"],
            multithread=True,
        )
        gdal.Unlink(vsi_temp)

        # ──────────────────────────────────────
        # STEP 3 — Multiply Probability × LSM  (temp only, not saved)
        # ──────────────────────────────────────
        print("\n[STEP 3] Multiplying probability × LSM ...")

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

        nd_mask = (master_data == master_nodata)
        if lsm_nodata is not None:
            nd_mask |= (resampled_lsm == lsm_nodata)

        result = master_data.astype(np.float64) * resampled_lsm.astype(np.float64)
        if master_nodata is not None:
            result[nd_mask] = master_nodata

        master_meta.update(dtype=rasterio.float32, nodata=master_nodata)
        with rasterio.open(combined_tif, 'w', **master_meta) as dst:
            dst.write(result.astype(np.float32), 1)

        # ──────────────────────────────────────
        # STEP 4 — Percentile Raster  (ONLY FILE SAVED)
        # ──────────────────────────────────────
        print("\n[STEP 4] Computing percentile raster (top 10%) ...")

        with rasterio.open(combined_tif) as src:
            data   = src.read(1)
            nodata = src.nodata
            meta   = src.meta.copy()

        valid_mask = (data != nodata) if nodata is not None else np.ones(data.shape, dtype=bool)
        valid_data = data[valid_mask]

        p90_threshold    = np.percentile(valid_data, 90)
        out_nodata       = nodata if nodata is not None else -9999
        output_raster    = np.full(data.shape, out_nodata, dtype=np.float32)

        top_10_mask      = (data >= p90_threshold) & valid_mask
        top_10_values    = data[top_10_mask]
        sorted_all       = np.sort(valid_data)
        percentile_ranks = np.searchsorted(sorted_all, top_10_values) / len(valid_data) * 100

        output_raster[top_10_mask] = percentile_ranks

        meta.update(dtype=rasterio.float32, nodata=out_nodata)
        with rasterio.open(final_output, 'w', **meta) as dst:
            dst.write(output_raster, 1)

        print(f"  ✅ Saved → {final_output}")
        print(f"     Rank range: {percentile_ranks.min():.2f} – 100.00")

    except Exception as e:
        print(f"\n  ❌ FAILED for {FORECAST_DATE}: {e}")
        failed_dates.append(FORECAST_DATE)

    finally:
        # Always clean up this date's temp files before moving to the next date
        for f in [stacked_tif, prob_tif, combined_tif]:
            try:
                if os.path.exists(f): os.remove(f)
            except Exception: pass

# ══════════════════════════════════════════════
# FINAL CLEANUP & SUMMARY
# ══════════════════════════════════════════════
try:
    shutil.rmtree(TEMP_FOLDER)
except Exception:
    pass

print("\n" + "═" * 55)
print(f"🎉 Batch complete: {DATE_START} → {DATE_END}")
print(f"   Processed : {len(all_dates) - len(failed_dates)} dates")
if failed_dates:
    print(f"   Failed ({len(failed_dates)}): {', '.join(failed_dates)}")
print("═" * 55)