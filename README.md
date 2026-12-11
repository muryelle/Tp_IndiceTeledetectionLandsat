# Practical Lab – Computation and Analysis of Spectral Indices from Landsat 8/9 Data

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Landsat 8/9 C2 L2](https://img.shields.io/badge/Landsat%208%2F9-C2%20L2%20(STAC)-green.svg)](https://planetarycomputer.microsoft.com/)
[![CRS Auto](https://img.shields.io/badge/CRS-Auto%20(EPSG%3A2154%20%2F%20UTM)-orange.svg)](https://epsg.io/2154)

A complete, reproducible practical lab in **optical remote sensing, geomatics, and Python**.  
**Study area:** **Configurable (France, Benin, and worldwide)** — ready to run on any municipality in France, **Benin** (Cotonou, Parakou, Bohicon…), Africa, Europe, or anywhere in the world, as well as on a custom area of interest (vector file or WGS 84 bounding box).

---

## Table of Contents

1. [Learning Objectives](#learning-objectives)
2. [Project Structure](#project-structure)
3. [Theoretical Background](#theoretical-background)
   - [Principles of Passive Optical Remote Sensing](#1-principles-of-passive-optical-remote-sensing)
   - [The Landsat 8 & 9 Mission (USGS / NASA)](#2-the-landsat-8--9-mission-usgs--nasa)
   - [Complete Table of Landsat 8/9 (OLI / TIRS) Spectral Bands](#3-complete-table-of-landsat-89-oli--tirs-spectral-bands)
   - [Spatial Resolution, QA_PIXEL Masking, and Role of Spectral Indices](#4-spatial-resolution-qa_pixel-masking-and-role-of-spectral-indices)
4. [Jupyter Notebook Outline](#jupyter-notebook-outline)
5. [Installation and Execution](#installation-and-execution)
6. [Changing the Study Area](#changing-the-study-area)
7. [The 24 Spectral Indices Computed (18 Optical + 6 Thermal)](#the-24-spectral-indices-computed-18-optical--6-thermal)
8. [Generated Outputs](#generated-outputs)
9. [Open Data Sources and Teaching Notes](#open-data-sources-and-teaching-notes)

---

## Learning Objectives

By the end of this practical lab, you will be able to:

1. **Automatically acquire Landsat 8/9 Collection 2 Level-2** satellite imagery via the **STAC** standard (*Microsoft Planetary Computer*, `landsat-c2-l2`, no API key required) along with open administrative boundaries (**IGN Admin Express** in France, **OpenStreetMap Nominatim** internationally, or a custom vector file);
2. **Understand the physical and radiometric role** of spectral indices in optical remote sensing and the differences between **Landsat OLI** and other optical sensors (e.g., absence of a Red-Edge band on Landsat, uniform 30 m native resolution);
3. **Implement a rigorous Landsat Collection 2 Level-2 preprocessing workflow**: official USGS surface reflectance calibration ($\rho_{\text{SR}} = \text{DN} \times 0.0000275 - 0.2$), thermal surface temperature calibration ($\text{LST}_{^\circ\text{C}} = \text{DN}_{\text{ST\_B10}} \times 0.00341802 + 149.0 - 273.15$), **CFMask `QA_PIXEL`** bitmask filtering (fill, clouds, dilated clouds, cirrus, and cloud shadows, reprojected via nearest-neighbor), reprojection to an appropriate metric coordinate reference system (`EPSG:2154` in France, local WGS 84 UTM zone elsewhere) on a **30 m** grid, clipping to the study area, and RGB/CIR visual quality control;
4. **Compute and interpret 24 Landsat 8/9 spectral indices**: **18 optical OLI indices** (all 7 official USGS Landsat C2 indices `NDVI`, `SAVI`, `EVI`, `MSAVI`, `NDMI`, `NBR`, `NBR2`, plus `GNDVI`, `ARVI`, `NDWI`, `MNDWI`, `AWEI`, `NDBI`, `IBI`, `BSI`, `BAI`, `SATVI`, `ALBEDO`) and **6 Landsat-exclusive thermal / optico-thermal indices (`ST_B10`, impossible on Sentinel-2)**: `LST` (°C), `UTFVI`, `TVDI`, `VSWI`, `EBBI`, and `RSEI`;
5. **Compare indices spatially and quantitatively** (summary table, descriptive statistics, `3 × 4` core grid, `2 × 3` thermal grid, `4 × 6` complete 24-index grid, median spectral profiles across 4 representative land-cover types, and exploratory multi-index threshold classification);
6. **Produce and export results ready for a scientific report or GIS** (24 `Float32` GeoTIFFs, high-resolution PNG figures, and UTF-8 CSV tables).

---

## Project Structure

The directory tree below is created automatically when running **Section 1.2** of the notebook (or via `python -m scripts.run_all`) to ensure **full reproducibility** on any operating system (Windows, macOS, or Linux):

```text
Tp_IndiceTeledetectionLandsat/
├── Tp_IndiceTeledetectionLandsat.ipynb # Complete educational Jupyter notebook (61 cells: 33 Markdown + 28 Code)
├── README.md                           # Documentation, project structure, and theoretical background
├── Remote_Sensing_Indices_Landsat.pptx # 18-slide PowerPoint presentation (Landsat 8/9 OLI + TIRS, 24 indices + Sentinel-2 comparison)
├── config.yaml                         # Centralized configuration (area, paths, STAC, Landsat optical+thermal bands, thresholds, Dask)
├── requirements.txt                    # Explicit pip dependencies
├── environment.yml                     # Reproducible Conda environment (recommended)
├── scripts/
│   ├── __init__.py                     # PROJ/GDAL setup + public API (`download_data`, `preprocess_images`, ...)
│   ├── config.py                       # Configuration loading (`config.yaml`) and multi-zone path management (`get_zone_paths`)
│   ├── logging_utils.py                # Centralized structured logging
│   ├── download_data.py                # Municipality/AOI download (IGN/OSM/vector/BBOX) & Landsat 8/9 C2 L2 COG download (`SR_B2`–`SR_B7` + `ST_B10` + `QA_PIXEL`)
│   ├── preprocessing.py                # USGS C2 L2 SR & ST_B10 (°C) calibration, QA_PIXEL CFMask masking, metric CRS (30 m), clipping, QC
│   ├── indices.py                      # 24 Landsat indices (18 optical + 6 thermal `ST_B10`), stats, auto site detection & profiles
│   ├── visualization.py                # Matplotlib maps (RGB/CIR, 24 indices + histograms, 3×4, 2×3 thermal, 4×6 full grid, territorial, thresholding)
│   ├── export_outputs.py               # Float32 GeoTIFF and UTF-8 CSV exports
│   └── run_all.py                      # Modular CLI orchestrator (`download`, `preprocess`, `compute_indices`, `visualize`, `export`)
├── tests/
│   └── test_landsat_pipeline.py        # Automated pytest suite (calibration, QA, zero-den, empty mask, IBI/TVDI/RSEI, Dask parity, cache)
├── data/
│   ├── vector/                         # Projected vector boundaries (`<zone>_commune_<epsg>.gpkg`)
│   ├── raw/                            # Windowed raw Landsat 8/9 bands (`SR_B2`–`SR_B7` + `ST_B10` + `QA_PIXEL`, 30 m) + STAC JSON (per-zone subfolder)
│   └── processed/                      # Preprocessed 7-band stacks (`landsat_<zone>_stack_<epsg>.tif`, 6 optical SR + ST_B10 °C, 30 m, Float32)
└── outputs/
    ├── indices_geotiff/                # 24 GeoTIFF rasters per zone (`<zone>_<index>_<epsg>.tif`, Float32, 30 m, DEFLATE)
    ├── figures/                        # 30 high-resolution PNG figures per zone (29 via CLI + threshold map in the notebook)
    └── stats/                          # 2 UTF-8 CSV tables per zone: descriptive statistics and territorial profiles
```

> **💡 Key Takeaway — Scientific Reproducibility Best Practice**  
> Never hardcode machine-specific absolute paths (`C:\Users\...\`). Always use portable relative paths with `pathlib.Path` and strictly separate **raw data** (`data/raw/`), **preprocessed data** (`data/processed/`), and **exported results** (`outputs/`).

---

## Theoretical Background

### 1. Principles of Passive Optical Remote Sensing

**Passive optical remote sensing** measures solar radiation reflected by the Earth's surface across the **Visible (VIS: 400–700 nm)**, **Near-Infrared (NIR: 700–1300 nm)**, and **Short-Wave Infrared (SWIR: 1300–2500 nm)** spectral domains.

Each land-cover type (chlorophyll-rich vegetation, water, bare soil, mineral built-up surfaces, dry crop residues) exhibits a characteristic **spectral signature**, expressed as **surface reflectance** $\rho(\lambda) \in [0, 1]$, defined as the ratio of reflected radiant flux to incident radiant flux at wavelength $\lambda$.

```text
Reflectance ρ(λ)
 0.6 |                                 /‾‾‾‾‾\                     Bare soil / Dry built-up
 0.5 |                                /       \        /‾‾‾\       ..................
 0.4 |                               /   NIR   \      /SWIR1\      Healthy vegetation
 0.3 |                 Vegetation   / (plateau) \    /       \     ------------------
 0.2 |         Peak   /  Chl. abs. /  cell wall  \  /  Leaf   \    Water
 0.1 |   Blue  Green /            /               \/  water    \   ==================
 0.0 |____/\____/\_____/‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾\____ λ (nm)
     400  482  562  655            865             1609        2201
         SR_B2 SR_B3 SR_B4        SR_B5           SR_B6       SR_B7
         |<---- VIS ---->|       |<- NIR ->|     |<----- SWIR ----->|
```

* **Active vegetation**: strong absorption in the **Blue (`SR_B2`)** and especially **Red (`SR_B4`)** by chlorophyll pigments (*chlorophylls a and b*), a slight peak in the **Green (`SR_B3`)**, and very high reflectance in the narrow **NIR (`SR_B5`, 865 nm)** caused by multiple scattering within the spongy mesophyll. In the **SWIR (`SR_B6`–`SR_B7`)**, liquid water in leaves strongly absorbs radiation.
* **Clear water**: low reflectance in the visible range (relative maximum in the blue/green depending on turbidity) and **near-total absorption in the NIR and SWIR** ($\rho_{\text{NIR}} \approx 0$).
* **Bare soils and built-up (mineral) surfaces**: reflectance increases steadily from the visible toward **SWIR1 (`SR_B6`)** and remains elevated in **SWIR2 (`SR_B7`)** without a sharp jump between Red and NIR.

### 2. The Landsat 8 & 9 Mission (USGS / NASA)

The **Landsat** program (joint **USGS / NASA** mission) provides the longest continuous spaceborne Earth observation archive (since 1972). Modern optical acquisitions are delivered by **Landsat 8** (launched 2013) and **Landsat 9** (launched 2021), carrying twin **OLI / OLI-2** (*Operational Land Imager*) and **TIRS / TIRS-2** (*Thermal Infrared Sensor*) push-broom instruments:

* **Swath width**: 185 km × 180 km (indexed by the **WRS-2 Path / Row** grid);
* **Temporal resolution (revisit time)**: 16 days per satellite (**8 days combined** for Landsat 8 + Landsat 9);
* **Radiometric resolution**: 12-bit (Landsat 8 OLI) and 14-bit (Landsat 9 OLI-2), distributed as scaled 16-bit unsigned integers (`uint16`);
* **Collection 2 Product Levels & Tiers**:
  * **Level-1 (L1TP / L1GT)**: Top-of-Atmosphere (**TOA**) radiance/reflectance, orthorectified in UTM projection;
  * **Level-2 Science Products (L2SP)**: Bottom-of-Atmosphere (**BOA**) **Surface Reflectance (`SR_B1`–`SR_B7`)** corrected for atmospheric effects (Rayleigh scattering, aerosols, water vapor) via the **LaSRC** (*Land Surface Reflectance Code*) algorithm, plus Surface Temperature (`ST_B10`) and **CFMask** pixel quality assessment (`QA_PIXEL`). **Collection 2 Level-2 Tier 1 (`T1`, geometric RMSE < 12 m) is the reference standard for rigorous spectral index computation.**
* **Why exclude Landsat 7 here?** Landsat 7 ETM+ suffered a permanent Scan Line Corrector failure (**SLC-off**) in May 2003, leaving ~22% data gaps per scene. This lab filters specifically for `landsat-8` and `landsat-9`.

### 3. Complete Table of Landsat 8/9 (OLI / TIRS) Spectral Bands

| USGS C2 L2 Band | STAC Asset Key | Name | Central Wavelength (Range) | Native Resolution | Main Role |
| :---: | :---: | :--- | :---: | :---: | :--- |
| `SR_B1` | `coastal` | Coastal / Aerosol | 443 nm (435–451 nm) | 30 m | Coastal bathymetry, aerosol retrieval |
| **`SR_B2`** | **`blue`** | **Blue** | **482 nm (452–512 nm)** | **30 m** | Bathymetry, soil/vegetation, atmospheric correction (`EVI`, `ARVI`) |
| **`SR_B3`** | **`green`** | **Green** | **562 nm (533–590 nm)** | **30 m** | Chlorophyll peak reflectance, surface water (`GNDVI`, `NDWI`) |
| **`SR_B4`** | **`red`** | **Red** | **655 nm (636–673 nm)** | **30 m** | Maximum chlorophyll absorption (`NDVI`, `SAVI`, `EVI`, `MSAVI`, `BAI`, `SATVI`) |
| **`SR_B5`** | **`nir08`** | **NIR (Near-Infrared)** | **865 nm (851–879 nm)** | **30 m** | Leaf cellular structure, biomass, water/vegetation contrast (narrow NIR avoiding water vapor) |
| **`SR_B6`** | **`swir16`** | **SWIR 1** | **1609 nm (1566–1651 nm)** | **30 m** | Canopy/soil moisture, built-up surfaces, dry residues (`NDMI`, `NDBI`, `SATVI`) |
| **`SR_B7`** | **`swir22`** | **SWIR 2** | **2201 nm (2107–2294 nm)** | **30 m** | Burn severity (`NBR`), clay minerals, drought, senescent vegetation (`SATVI`) |
| `B8` *(L1 only)* | — | Panchromatic | 590 nm (503–676 nm) | 15 m | Pan-sharpening — not included in L2 Surface Reflectance products |
| `B9` *(L1 only)* | — | Cirrus | 1373 nm (1363–1384 nm) | 30 m | Thin cirrus cloud detection — used internally by LaSRC/CFMask |
| **`ST_B10`** | **`lwir11`** | **Thermal Infrared 1 (TIRS 1)** | **10895 nm (10600–11190 nm)** | **100 m → 30 m** | **Land Surface Temperature (`LST`), UHI (`UTFVI`), water stress (`TVDI`, `VSWI`), `EBBI`, `RSEI` *(exclusive to Landsat vs. Sentinel-2)*** |
| `B11` *(L1 only)* | — | Thermal Infrared 2 (TIRS 2) | 12005 nm (11500–12510 nm) | 100 m | Split-window thermal research — excluded from C2 L2 LST (Landsat 8 stray light) |
| **`QA_PIXEL`** | **`qa_pixel`** | **CFMask Quality Band** | — | **30 m** | Per-pixel bitmask for Fill, Cloud, Dilated Cloud, Cirrus, Cloud Shadow, Snow, Water |

*(In bold: the 6 optical SR bands `SR_B2`–`SR_B7`, thermal `ST_B10`, and `QA_PIXEL` used in this lab. Note that Landsat 8/9 OLI has **no Red-Edge band** around 705 nm, unlike Sentinel-2 MSI, **but uniquely carries TIRS `ST_B10`** for thermal/UHI/drought indices.)*

### 4. Spatial Resolution, `QA_PIXEL` Masking, and Role of Spectral Indices

Unlike Sentinel-2 (which mixes 10 m and 20 m bands), **all 6 Landsat 8/9 optical surface reflectance bands (`SR_B2`–`SR_B7`) and `QA_PIXEL` share an identical native 30 m spatial resolution**. Consequently:
* **No cross-band upsampling is needed**: keeping the output grid at **30 m** preserves true radiometric integrity without inventing artificial sub-pixel detail;
* **Mixed-pixel awareness**: each 30 m × 30 m pixel covers $900\text{ m}^2$ ($0.09\text{ ha}$), so narrow features (streets, individual houses, hedgerows, streams $< 30\text{ m}$ wide) combine multiple materials within a single pixel.

#### Official USGS Collection 2 Level-2 Radiometric Scaling & `QA_PIXEL` Filtering
1. **Linear scaling to Surface Reflectance**:
   $$\rho_{\text{SR}} = \text{DN} \times 0.0000275 - 0.2$$
   where `DN = 0` represents **Fill (NoData)**, and physically valid surface reflectances $[0, 1]$ correspond to $\text{DN} \in [7273, 43636]$ (slightly negative values over deep water are clipped to $0.0001$ to stabilize ratio indices).
2. **`QA_PIXEL` CFMask bitmask filtering**:
   Before computing indices, pixels flagged in `QA_PIXEL` as **Fill (bit 0)**, **Dilated Cloud (bit 1)**, **Cirrus (bit 2)**, **Cloud (bit 3)**, or **Cloud Shadow (bit 4)** are masked to `NaN`. When reprojecting `QA_PIXEL` to the target metric CRS, **nearest-neighbor resampling** (`Resampling.nearest`) is strictly mandatory so bit flags are never corrupted by interpolation.

#### Why compute spectral indices instead of using raw bands?
A **spectral index** mathematically combines two or more bands (often as a normalized ratio $\frac{A - B}{A + B}$) to maximize the contrast between an absorption band and a high-reflectance band:
* **Reduction of multiplicative effects**: variations in solar illumination (slope, aspect, partial shadows) partially cancel out in a ratio;
* **Normalized dynamic range**: normalized difference indices theoretically range from $-1$ to $+1$, facilitating multi-date and multi-sensor comparisons;
* **Targeted biophysical extraction**: each index isolates a specific surface property (chlorophyll activity, water, leaf moisture content, urbanization, dry residues, burned areas).

> **💡 Key Takeaway**  
> A spectral index is **never a direct measurement** of a physical parameter (such as biomass in t/ha), but a **radiometric proxy** sensitive to a combination of biophysical properties, viewing geometry, and background effects (soil, atmosphere).

> **⚠️ Common Pitfalls**  
> 1. **Level-1 (TOA) vs Level-2 (SR)**: computing indices on Level-1 TOA imagery instead of Collection 2 Level-2 Surface Reflectance biases NDVI, EVI, ARVI, and NDWI due to atmospheric scattering.  
> 2. **Landsat Collection 2 Scaling (`* 0.0000275 - 0.2`)**: applying Sentinel-2's `/ 10000` formula (or omitting the `-0.2` offset) to Landsat C2 L2 `uint16` Digital Numbers completely destroys every spectral index.  
> 3. **No Red-Edge band on Landsat**: attempting to compute `NDRE` on Landsat 8/9 is invalid; in this lab, `NDRE` is replaced by **`NBR`** (Normalized Burn Ratio, an official USGS Landsat index).  
> 4. **Resampling `QA_PIXEL` with bilinear interpolation**: interpolating integer bitmasks corrupts the bit flags — always use `Resampling.nearest` for `QA_PIXEL`.

---

## Jupyter Notebook Outline

The notebook [`Tp_IndiceTeledetectionLandsat.ipynb`](./Tp_IndiceTeledetectionLandsat.ipynb) is structured into **8 progressive sections**:

| Section | Main Content |
| :--- | :--- |
| **1. Environment Setup** | Automatic conditional installation of the 11 required libraries; **1.1** Library imports + `%autoreload 2` + version check; **1.2** File organization and directory creation |
| **2. Data Acquisition** | **2.1** Study area definition and loading (municipality/city, custom vector file, or BBOX; automatic metric projection `AUTO`); **2.2** Planetary Computer STAC query (`landsat-c2-l2`, Landsat 8/9 Tier 1, automatic climate-based season selection) and windowed COG download of `SR_B2`–`SR_B7` + `QA_PIXEL` |
| **3. Data Preprocessing** | **3.1** Loading and inspection of raw 30 m bands and `QA_PIXEL`; **3.2** USGS C2 L2 SR calibration (`DN * 0.0000275 - 0.2`), `QA_PIXEL` CFMask cloud/shadow masking, reprojection to the target CRS (30 m), and clipping; **3.3** Visual quality control with True-Color RGB (`SR_B4-SR_B3-SR_B2`) and Color-Infrared CIR (`SR_B5-SR_B4-SR_B3`) composites |
| **4. Computation & Mapping of the 12 Spectral Indices** | **4.1** `NDVI` → **4.12** `SATVI` (including **4.10** `NBR`): formula, Landsat bands used, literature-sourced indicative ranges (with methodological caveat), key statistics, and thematic map + histogram figure |
| **5. Comparative Analysis of the 12 Indices** | **5.1** Methodological summary table; **5.2** Comparative `3 columns × 4 rows` grid of all 12 indices |
| **6. Territorial Analysis** | Extraction and comparison of median profiles across 4 representative land-cover types (*Urban core*, *Agricultural areas*, *Forests*, *Water bodies*) + RGB site map and comparative bar chart |
| **7. GIS & CSV Exports** | Export of the 12 GeoTIFF rasters (`Float32`, 30 m, metric target CRS, `DEFLATE` compression), 2 UTF-8 CSV tables, and inventory of generated PNG figures |
| **8. Questions & Conclusion** | **5 analytical questions** (Landsat C2 L2 preprocessing & QA masking, spatial interpretation, index comparison including why `NDRE` is absent on Landsat, spectral confusions/limitations, threshold classification) + executable **exploratory multi-index threshold classification** with exported thematic map |

---

## Installation and Execution

### Option 1 — Via Conda / Mamba (recommended for GDAL / PROJ / Rasterio)

```bash
conda env create -f environment.yml
conda activate tp2-landsat-indices
jupyter lab Tp_IndiceTeledetectionLandsat.ipynb
```

### Option 2 — Via `pip` in a Virtual Environment

```bash
python -m venv .venv
# Windows (PowerShell): .venv\Scripts\Activate.ps1
# Linux / macOS       : source .venv/bin/activate
pip install -r requirements.txt
jupyter lab Tp_IndiceTeledetectionLandsat.ipynb
```

### Option 3 — Direct Execution Inside the Notebook

The first code cell of the notebook (**Section 1**) automatically checks for the 11 required libraries (`numpy`, `pandas`, `matplotlib`, `scipy`, `rasterio`, `geopandas`, `shapely`, `pyproj`, `pystac-client`, `planetary-computer`, `requests`) and installs only those that are missing.

### Full Command-Line Execution (Without Opening Jupyter)

```bash
# Default area (Rennes) configured in config.yaml
python -m scripts.run_all

# Another French municipality (by name or INSEE code)
python -m scripts.run_all --commune Nantes
python -m scripts.run_all --insee 29019

# International examples (e.g., Benin, Senegal — local UTM CRS and dry season auto-detected)
python -m scripts.run_all --commune Parakou --country Bénin
python -m scripts.run_all --commune Cotonou --country Bénin
python -m scripts.run_all --commune Dakar --country Sénégal

# Enable parallel block-wise Dask/xarray computation (recommended for large extents)
python -m scripts.run_all --commune Parakou --country Bénin --chunked

# Use a custom vector file (.gpkg, .geojson, .shp, .kml) or a WGS 84 BBOX
python -m scripts.run_all --aoi data/vector/my_area.geojson --label MyArea
python -m scripts.run_all --aoi data/vector/my_area.gpkg --aoi-layer my_layer --label MyArea
python -m scripts.run_all --bbox 2.35 6.34 2.48 6.41 --label Cotonou_Coast

# Customize seasonal window, cloud cover limit, target CRS, or bypass local cache
python -m scripts.run_all --commune Cotonou --country Bénin --season-start 11-01 --season-end 03-31 --max-clouds 15 --crs EPSG:32631 --force
```

### Centralized Configuration (`config.yaml`)

Default project parameters (default municipality/country, input/output paths, STAC search criteria, Landsat 8/9 bands, C2 L2 scaling & QA settings, index parameters, Dask chunk size, logging level, and reference territorial sites) are centralized in [`config.yaml`](./config.yaml) and loaded by [`scripts/config.py`](./scripts/config.py).

---

## Changing the Study Area

In **Section 2.1** of the notebook, modify the parameters at the top of the cell and re-run:

```python
# Option A (default): any municipality or city worldwide
COMMUNE_NAME = "Rennes"   # e.g., "Nantes", "Parakou", "Cotonou", "Bohicon", "Dakar"
COUNTRY = "France"        # e.g., "France", "Bénin", "Sénégal", "Maroc", "Canada"
CODE_INSEE = None         # France only (optional: e.g., "44109", "29019")

# Option B: local vector file (.gpkg, .geojson, .shp, .kml, .zip)
CUSTOM_AOI_PATH = None    # e.g., "data/vector/my_boundary.geojson"
CUSTOM_AOI_LAYER = None   # Optional (for multi-layer GeoPackages)

# Option C: WGS 84 bounding box [lon_min, lat_min, lon_max, lat_max]
CUSTOM_BBOX_WGS84 = None  # e.g., Cotonou: [2.35, 6.34, 2.48, 6.41]

# Custom label (Options B/C) and metric projection ("AUTO" recommended)
ZONE_LABEL = None
TARGET_CRS_MODE = "AUTO"  # "AUTO" -> EPSG:2154 (France) or local UTM (e.g., EPSG:32631 in Benin)
```

In **Section 2.2**, the seasonal window (`SEASON_START`, `SEASON_END`) and maximum cloud cover (`MAX_CLOUD_COVER`) can also be customized.

Everything adapts automatically worldwide:
* **Administrative boundaries**: **IGN Admin Express** in France, **OpenStreetMap Nominatim** elsewhere;
* **Automatic metric projection (`AUTO`)**: `EPSG:2154` (Lambert-93) in metropolitan France, **local WGS 84 UTM zone** anywhere else (e.g., `EPSG:32631` for Benin, `EPSG:32628` for Senegal, `EPSG:32738` for Madagascar);
* **Seasonal STAC window & progressive fallback**: summer (`06-01` → `08-31`) in the northern temperate zone, **dry season (`11-01` → `03-31`)** in the northern tropics (Benin / West Africa), southern dry season (`05-01` → `10-31`) in the Southern Hemisphere, with automatic multi-year, full-year, and progressive cloud-cover fallback (`max_cloud_cover`, 20%, 40%);
* **Automatic WRS-2 mosaicking** (Tier 1 `T1`, same date & same WRS-2 Path prioritized for zero radiometric seam), **zone-isolated caches and exports**, **automatic detection of the 4 land-cover types** scaled to 30 m resolution, and **map coordinate axes** adjusted automatically to the study area.

---

## The 24 Spectral Indices Computed (18 Optical + 6 Thermal)

All optical indices use the 6 Landsat 8/9 OLI optical bands in Collection 2 Level-2 surface reflectance $[0, 1]$ at native **30 m** resolution (`SR_B2`–`SR_B7`), while the 6 **★TIR** indices additionally leverage the calibrated TIRS 1 thermal band **`ST_B10`** (10895 nm, °C) — **exclusive to Landsat 8/9 vs. Sentinel-2**:

> **Note on Sensor Adaptation (`NBR` vs. `NDRE`):**  
> Because Landsat 8/9 OLI does **not** carry a Red-Edge band (unlike Sentinel-2 `B05` at 705 nm), the Red-Edge index `NDRE` cannot be computed on Landsat. It is replaced here by **`NBR`** (*Normalized Burn Ratio*, using `SR_B5` and `SR_B7`), one of the **official USGS Landsat Collection 2 Spectral Indices** alongside `NDVI`, `SAVI`, `EVI`, `MSAVI`, and `NDMI`.

### Summary Table of Formulas and References

| # | Index | Theme | Formula | Landsat 8/9 Bands | Theoretical Bounds ($\rho \in [0,1]$) | Reference |
| :-: | :--- | :--- | :--- | :--- | :---: | :--- |
| 1 | **NDVI** | Vegetation | `(SR_B5 - SR_B4) / (SR_B5 + SR_B4)` | `SR_B5`, `SR_B4` | `[-1, +1]` | Rouse et al. (1974); USGS Landsat |
| 2 | **SAVI** | Vegetation / Soil | `((SR_B5 - SR_B4) / (SR_B5 + SR_B4 + 0.5)) * 1.5` | `SR_B5`, `SR_B4` | `[-1, +1]` | Huete (1988); USGS Landsat |
| 3 | **EVI** | Dense vegetation | `2.5 * ((SR_B5 - SR_B4) / (SR_B5 + 6*SR_B4 - 7.5*SR_B2 + 1))` | `SR_B5`, `SR_B4`, `SR_B2` | Useful range `[-1, +1]` *(unbounded)* | Huete et al. (2002); NASA / USGS Landsat |
| 4 | **GNDVI** | Chlorophyll | `(SR_B5 - SR_B3) / (SR_B5 + SR_B3)` | `SR_B5`, `SR_B3` | `[-1, +1]` | Gitelson et al. (1996) |
| 5 | **ARVI** | Vegetation / Atmosphere | `(SR_B5 - (2*SR_B4 - SR_B2)) / (SR_B5 + (2*SR_B4 - SR_B2))` | `SR_B5`, `SR_B4`, `SR_B2` | Useful range `[-1, +1]` *(unbounded)* | Kaufman & Tanré (1992); NASA EOSDIS |
| 6 | **NDWI** | Water (McFeeters) | `(SR_B3 - SR_B5) / (SR_B3 + SR_B5)` | `SR_B3`, `SR_B5` | `[-1, +1]` | McFeeters (1996) |
| 7 | **NDMI** | Canopy moisture | `(SR_B5 - SR_B6) / (SR_B5 + SR_B6)` | `SR_B5`, `SR_B6` | `[-1, +1]` | Gao (1996); USGS Landsat |
| 8 | **MSAVI** | Self-adjusting vegetation / soil | `(2*SR_B5 + 1 - sqrt((2*SR_B5 + 1)^2 - 8*(SR_B5 - SR_B4))) / 2` | `SR_B5`, `SR_B4` | `[-1, +1]` | Qi et al. (1994); USGS Landsat |
| 9 | **NDBI** | Built-up / urbanization | `(SR_B6 - SR_B5) / (SR_B6 + SR_B5)` | `SR_B6`, `SR_B5` | `[-1, +1]` | Zha et al. (2003) *(Landsat TM)* |
| 10 | **NBR** | Burned areas / SWIR2 vegetation | `(SR_B5 - SR_B7) / (SR_B5 + SR_B7)` | `SR_B5`, `SR_B7` | `[-1, +1]` | Key & Benson (2006); USGS Landsat |
| 11 | **BAI** | Burned areas | `1 / ((0.1 - SR_B4)^2 + (0.06 - SR_B5)^2)` | `SR_B4`, `SR_B5` | `(0, +∞)` *(capped at 1000)* | Chuvieco et al. (2002) |
| 12 | **SATVI** | Total vegetation (green + dry) | `((SR_B6 - SR_B4) / (SR_B6 + SR_B4 + 0.5)) * 1.5 - (SR_B7 / 2)` | `SR_B6`, `SR_B4`, `SR_B7` | `[-1.5, +1.0]` | Marsett et al. (2006) *(Landsat TM)* |
| 13 | **MNDWI** | Urban water *(ident. to `NDSI`)* | `(SR_B3 - SR_B6) / (SR_B3 + SR_B6)` | `SR_B3`, `SR_B6` | `[-1, +1]` | Xu (2006) *(Landsat)* |
| 14 | **AWEI** | Automated water (`AWEInsh`) | `4*(SR_B3 - SR_B6) - (0.25*SR_B5 + 2.75*SR_B7)` | `SR_B3`, `SR_B5`, `SR_B6`, `SR_B7` | Unbounded *(water > 0)* | Feyisa et al. (2014) *(Landsat)* |
| 15 | **NBR2** | Post-fire / SWIR moisture | `(SR_B6 - SR_B7) / (SR_B6 + SR_B7)` | `SR_B6`, `SR_B7` | `[-1, +1]` | USGS Landsat C2 |
| 16 | **BSI** | Bare soil / erosion | `((SR_B6 + SR_B4) - (SR_B5 + SR_B2)) / ((SR_B6 + SR_B4) + (SR_B5 + SR_B2))` | `SR_B2`, `SR_B4`, `SR_B5`, `SR_B6` | `[-1, +1]` | Rikimaru et al. (2002) |
| 17 | **IBI** | Built-up vs. bare soil | `(NDBI+1 - 0.5*(SAVI+MNDWI+2)) / (NDBI+1 + 0.5*(SAVI+MNDWI+2))` | `SR_B3`–`SR_B6` | `[-1, +1]` | Xu (2008) *(Landsat)* |
| 18 | **ALBEDO** | Shortwave surface albedo | `0.356*B2 + 0.130*B4 + 0.373*B5 + 0.085*B6 + 0.072*B7 - 0.0018` | `SR_B2`, `SR_B4`–`SR_B7` | `[0, 1]` | Liang (2001) *(Landsat OLI)* |
| 19 | **LST** ★TIR | Surface temperature (°C) | `DN * 0.00341802 + 149.0 - 273.15` | `ST_B10` *(10.9 µm)* | °C *(scene-dep.)* | USGS Landsat C2 L2 |
| 20 | **UTFVI** ★TIR | Urban Heat Island intensity | `(LST_K - mean(LST_K)) / mean(LST_K)` | `ST_B10` *(Kelvin)* | `[-0.03, +0.03]` | Zhang (2006) |
| 21 | **TVDI** ★TIR | Soil moisture / drought | `(LST - LST_min(NDVI)) / (LST_max(NDVI) - LST_min(NDVI))` | `ST_B10`, `SR_B5`, `SR_B4` | `[0, 1]` | Sandholt et al. (2002) |
| 22 | **VSWI** ★TIR | Crop water stress | `NDVI / LST_C` *(for `LST_C > 1 °C`)* | `SR_B5`, `SR_B4`, `ST_B10` | °C⁻¹ | Carlson et al. (1990) |
| 23 | **EBBI** ★TIR | Thermal built-up / bareness | `(SR_B6 - SR_B5) / (10 * sqrt(SR_B6 + TIR_norm))` | `SR_B6`, `SR_B5`, `ST_B10` | `[-0.06, +0.04]` | As-syakur et al. (2012) |
| 24 | **RSEI** ★TIR | Ecological quality (PCA) | `Norm(PC1[NDVI, WET_TC, NDBSI, LST])` | `SR_B2`–`SR_B7`, `ST_B10` | `[0, 1]` | Xu (2013) |

*(★TIR = 6 thermal and optico-thermal indices **exclusive to Landsat 8/9 TIRS** — impossible to compute from Sentinel-2 MSI alone.)*

### Physical Principles and Methodological Limitations

> **⚠️ Indicative Nature of Thresholds**  
> The value ranges presented in [`Tp_IndiceTeledetectionLandsat.ipynb`](./Tp_IndiceTeledetectionLandsat.ipynb) are based on classic orders of magnitude from the literature (USGS Landsat, NASA, USDA-ARS) for **Collection 2 Level-2 surface reflectance** data. **These thresholds are indicative**: actual values depend on the season, soil brightness and moisture, atmospheric conditions, land-cover type, biome (temperate, tropical, arid), and 30 m pixel mixing. Some indices (`BAI`, `SATVI`) do not have universal fixed thresholds.

* **NDVI (Rouse et al., 1974; USGS Landsat)**: contrasts chlorophyll absorption in the Red (`SR_B4`) against leaf mesophyll scattering in the narrow NIR (`SR_B5`). Indicative single-date ranges: $< 0$ (water), $0\text{–}0.2$ (sand, bare soils, bare agricultural fields, built-up areas), $0.2\text{–}0.5$ (sparse to moderate vegetation: shrubs, grasslands, young or senescent crops), $> 0.5$ (peak-growth crops, forests; $0.6\text{–}0.9$ for very dense canopies). *Limitations*: saturates at high biomass ($\text{LAI} > 3$); sensitive to bare soil brightness, aerosols, and 30 m pixel mixing.
* **SAVI (Huete, 1988; USGS Landsat)**: introduces a soil-adjustment factor $L = 0.5$ to minimize bare soil influence over sparse canopies, with the $(1 + L) = 1.5$ factor keeping the theoretical range within $[-1, +1]$. *Limitations*: fixed $L$ is not optimal across all vegetation cover fractions.
* **EVI (Huete et al., 2002; USGS Landsat)**: corrects for aerosol scattering using the Blue band (`SR_B2`) and reduces saturation over dense forests via the $+1$ term. *Limitations*: strictly requires calibrated surface reflectances in $[0, 1]$; not strictly bounded (potential denominator instability over very bright/blue surfaces, clipped to `[-1.5, +1.5]` in code); sensitive to topography.
* **GNDVI (Gitelson et al., 1996)**: replaces Red with Green (`SR_B3`), which penetrates deeper into the canopy and is more sensitive to chlorophyll variations in closed canopies. *Limitations*: less discriminating over very sparse cover; algebraic identity $\text{GNDVI} = -\text{NDWI}_{\text{McFeeters}}$.
* **ARVI (Kaufman & Tanré, 1992)**: mitigates atmospheric scattering (urban aerosols, dry haze, dust) via the combination $2\cdot\text{Red} - \text{Blue}$. *Limitations*: not strictly bounded when $2\cdot\text{Red} - \text{Blue} < 0$ (clipped to `[-1.5, +1.5]` in code); sensitive to `SR_B2` LaSRC atmospheric correction quality and very bright soils.
* **NDWI — McFeeters (1996)**: exploits water's relative reflectance in the Green (`SR_B3`) versus near-total absorption in the NIR (`SR_B5`). *Limitations*: possible confusion with dark rooftops and urban shadows (in dense cities, Xu's 2006 `MNDWI = (SR_B3 - SR_B6) / (SR_B3 + SR_B6)` developed for Landsat separates water from built-up surfaces better); narrow rivers $< 30\text{ m}$ suffer from mixed pixels.
* **NDMI (Gao, 1996; USGS Landsat)**: measures canopy water content by contrasting `SR_B5` (leaf structure) against `SR_B6` (liquid water absorption in SWIR1); it detects water stress earlier than NDVI. *Limitations*: positive values also occur over water (cross-check with `NDWI`/`NDVI`); algebraic identity $\text{NDMI} = -\text{NDBI}$.
* **MSAVI / MSAVI2 (Qi et al., 1994; USGS Landsat)**: implicitly computes an adaptive soil factor $L$ per pixel (from $1$ over bare soil to $0$ over closed canopy). *Limitations*: non-linear formula requiring reflectances in $[0, 1]$; residual saturation at high biomass.
* **NDBI (Zha et al., 2003)**: originally developed on Landsat TM, exploits the high reflectance of mineral materials in SWIR1 (`SR_B6`) compared to NIR (`SR_B5`). *Major limitation*: strong spectral confusion between built-up surfaces and **dry bare soils** (plowed fields, laterite, dry savanna in the dry season). Always combine with `NDVI` or multi-date imagery.
* **NBR (Key & Benson, 2006; USGS Landsat)**: official USGS Landsat spectral index contrasting healthy vegetation reflectance in NIR (`SR_B5`) against dry soil, char, and moisture-depleted canopy reflectance in SWIR2 (`SR_B7`). High values ($> 0.4$) indicate healthy dense vegetation; low/negative values ($< -0.1$) highlight recent burn scars or very dry mineral/bare surfaces. *Limitations*: single-date `NBR` can confuse dry bare soils with burned areas — operational fire severity mapping uses multi-temporal differenced NBR ($\text{dNBR} = \text{NBR}_{\text{pre}} - \text{NBR}_{\text{post}}$).
* **BAI (Chuvieco et al., 2002)**: computes the inverse squared spectral distance to the charcoal convergence point $(0.10, 0.06)$ in the `(Red, NIR)` plane. *Major limitation*: mathematically unbounded in $(0, +\infty)$ with no universal fixed thresholds, and highly prone to **non-fire false positives** (water, shadows, slate roofs, dark asphalt), whereas bright bare soils remain low (`< 40`). **Lab numerical convention**: `compute_bai` caps values at `1000` by default to prevent numerical blow-up near `(0.10, 0.06)` and keep visualizations readable (this modifies the upper tail of the raw distribution — pass `cap=None` for unclipped values). Compare directly against `NBR` to see why USGS favors `NBR`/`dNBR` for fire mapping.
* **SATVI (Marsett et al., 2006)**: originally developed on Landsat TM, estimates **total** vegetation cover (green + dry: stubble, crop residues, senescent grass) via the `SWIR1`/`Red` contrast adjusted by `SWIR2/2` (theoretical bounds `[-1.5, +1.0]`, no universal fixed thresholds). *Limitations*: sensitive to surface moisture and clay minerals/rooftops.
* **Thermal & Optico-Thermal Caveats (`TVDI` & `RSEI`, `ST_B10`)**: `TVDI` relies on an **empirical scene-specific linear fit** of the dry/wet edges (`P98`/`P02` per NDVI bin), and `RSEI` uses a **local scene-specific PCA normalized by percentiles (`P01`–`P99`)**. Both are valid for intra-scene spatial analysis, but are **not directly comparable in absolute terms across dates or territories** without a shared multi-scene calibration.
* **Multi-date WRS-2 mosaic fallback**: same-date / same-Path WRS-2 mosaics are strictly prioritized; when the fallback must combine acquisitions from different dates within the search window, `stac_metadata["is_heterogeneous_dates"]` is set to `True` and a radiometric warning is logged.

---

## Generated Outputs

Outputs are automatically exported to `outputs/` (default study area `Rennes` at root; any other study area isolated in a `<zone>/` subfolder for GeoTIFFs and figures, and suffixed by `<zone>` for CSVs):

* **24 GeoTIFF rasters** (`outputs/indices_geotiff/` or `outputs/indices_geotiff/<zone>/`): `<zone>_<index>_<epsg>.tif` in `Float32`, 30 m resolution, metric CRS of the study area, `DEFLATE` compression, with embedded Landsat metadata (ready to open directly in QGIS);
* **30 high-resolution PNG figures** (`outputs/figures/` or `outputs/figures/<zone>/`, 29 via CLI + threshold map generated in Section 8 of the notebook):
  * RGB / CIR visualization figure (`controle_qualite_rgb_irc.png`);
  * 24 individual thematic map + annotated histogram figures (`indice_<NAME>.png`);
  * `3 × 4` core comparison grid (`comparaison_grille_3x4.png`), `2 × 3` Landsat-exclusive thermal grid (`comparaison_thermique_2x3.png`), and `4 × 6` complete 24-index grid (`comparaison_grille_24_indices.png`);
  * territorial analysis synthesis across 4 representative land-cover types (`analyse_territoriale_<zone>.png`);
  * exploratory multi-index threshold classification map (`classification_seuillage.png`);
* **2 UTF-8 CSV tables** (`outputs/stats/`):
  * complete descriptive statistics for all 12 indices (`statistiques_indices_<zone>.csv`);
  * median spectral profiles across the 4 representative land-cover types (`profils_territoriaux_<zone>.csv`).

---

## Open Data Sources and Teaching Notes

### Open Data Sources
* **Landsat 8/9 Collection 2 Level-2 imagery**: USGS / NASA via [Microsoft Planetary Computer STAC (`landsat-c2-l2`)](https://planetarycomputer.microsoft.com/dataset/landsat-c2-l2) (open Cloud-Optimized GeoTIFF access without authentication).
* **Administrative boundaries**: **IGN Admin Express** via the [API Géo (`geo.api.gouv.fr`)](https://geo.api.gouv.fr/decoupage-administratif/communes) with a fallback to IGN Géoplateforme WFS and **OpenStreetMap Nominatim**.

### Teaching Notes and Troubleshooting
* Files already downloaded in `data/vector/`, `data/raw/`, and `data/processed/` are automatically cached per study area (with strict geometric validation of CRS, resolution, and grid extent in `preprocessing.py`; pass `force=True` or `--force` to trigger a fresh download).
* **Automated tests**: run `pytest -v` from the project root to validate USGS calibration, `QA_PIXEL` bitmasking, zero denominators, empty-mask error handling, `IBI`/`TVDI`/`RSEI`/`BAI`, full 24-index Dask/NumPy parity, and geometric cache invalidation.
* **PROJ/GDAL conflicts on Windows (PostGIS / QGIS / Conda)**: [`scripts/__init__.py`](./scripts/__init__.py) automatically configures `PROJ_DATA`, `GDAL_DATA`, and `Library/bin` before importing `geopandas` and `rasterio`.
* **Editing scripts during a Jupyter session**: `%autoreload 2` is enabled in Section `1.1`; after major environment changes, simply restart the kernel (*Restart Kernel*).
* The **5 questions in Section 8** (including the exploratory multi-index threshold classification exercise) provide a ready-to-use analysis report framework.

## Authors

- **Murielle HOUNGAN**

## Contributing

Contributions are welcome! Feel free to open an issue or submit a pull request.

## License
