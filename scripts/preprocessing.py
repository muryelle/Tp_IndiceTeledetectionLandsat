# -*- coding: utf-8 -*-
"""Prétraitements radiométriques et géométriques des bandes Landsat 8/9 Collection 2 Level-2 sur toute zone d'étude.

Étapes méthodologiques :
1. Vérification des systèmes de coordonnées (CRS natif UTM Landsat vs cible métrique EPSG:2154 / UTM local).
2. Construction d'une grille de référence commune à 30 m alignée sur l'emprise de la zone d'étude.
3. Décodage du masque qualité `QA_PIXEL` (CFMask, rééchantillonné par plus proche voisin) pour éliminer
   les pixels de remplissage (Fill), nuages, nuages dilatés, cirrus et ombres de nuages.
4. Conversion des comptes numériques (DN uint16) en réflectance de surface (SR) [0, 1] via la calibration
   officielle USGS Collection 2 Level-2 : `SR = DN * 0.0000275 - 0.2`.
5. Reprojection bilinéaire, découpage (clip) exact sur le polygone de la zone d'étude et sauvegarde
   d'un stack GeoTIFF Float32 multi-bandes (`SR_B2` à `SR_B7`).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.crs import CRS as RasterioCRS
from rasterio.features import geometry_mask
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject

from scripts.config import (
    BAND_INFO,
    COMMUNE_NAME,
    LANDSAT_ADD_OFFSET,
    LANDSAT_APPLY_QA_MASK,
    LANDSAT_QA_BAND,
    LANDSAT_SCALE_FACTOR,
    LANDSAT_STACK_TIF,
    LANDSAT_THERMAL_ADD_OFFSET,
    LANDSAT_THERMAL_BAND,
    LANDSAT_THERMAL_SCALE_FACTOR,
    LOG_FILE,
    LOG_LEVEL,
    REQUIRED_BANDS,
    TARGET_CRS,
    TARGET_RESOLUTION,
    create_project_structure,
    get_zone_paths,
)
from scripts.logging_utils import get_logger

logger = get_logger(__name__, level=LOG_LEVEL, log_file=LOG_FILE)

# Bits officiels USGS Landsat Collection 2 Level-2 QA_PIXEL (CFMask)
QA_BIT_FILL = 1 << 0           # Bit 0 : Fill (NoData)
QA_BIT_DILATED_CLOUD = 1 << 1  # Bit 1 : Dilated Cloud
QA_BIT_CIRRUS = 1 << 2         # Bit 2 : Cirrus (haute confiance)
QA_BIT_CLOUD = 1 << 3          # Bit 3 : Cloud (haute confiance)
QA_BIT_CLOUD_SHADOW = 1 << 4   # Bit 4 : Cloud Shadow (haute confiance)
QA_BIT_SNOW = 1 << 5           # Bit 5 : Snow / Ice


def dn_to_surface_reflectance(
    dn_array: np.ndarray,
    scale_factor: float = LANDSAT_SCALE_FACTOR,
    add_offset: float = LANDSAT_ADD_OFFSET,
    nodata_value: float = 0.0,
) -> np.ndarray:
    """Convertit les comptes numériques (DN uint16) Landsat C2 L2 en réflectance de surface (SR).

    Formule officielle USGS Collection 2 Level-2 :
        SR = DN * 0.0000275 - 0.2
    Les pixels Fill (`DN == 0`) sont passés à `NaN` ; les valeurs valides légèrement négatives
    (sur-correction atmosphérique sur eau sombre) ou > 1 sont bornées dans `[0.0001, 1.0]`.
    """
    arr = dn_array.astype(np.float32)
    invalid = (dn_array == nodata_value) | ~np.isfinite(arr)

    refl = arr * np.float32(scale_factor) + np.float32(add_offset)
    refl = np.clip(refl, 0.0001, 1.0)
    refl[invalid] = np.nan
    return refl.astype(np.float32)


def dn_to_surface_temperature_c(
    dn_array: np.ndarray,
    scale_factor: float = LANDSAT_THERMAL_SCALE_FACTOR,
    add_offset: float = LANDSAT_THERMAL_ADD_OFFSET,
    nodata_value: float = 0.0,
) -> np.ndarray:
    """Convertit les comptes numériques (DN uint16) Landsat C2 L2 `ST_B10` en température de surface (°C).

    Formule officielle USGS Collection 2 Level-2 :
        LST_K = DN * 0.00341802 + 149.0
        LST_C = LST_K - 273.15
    Les pixels Fill (`DN == 0`) sont passés à `NaN`.
    """
    arr = dn_array.astype(np.float32)
    invalid = (dn_array == nodata_value) | ~np.isfinite(arr)
    temp_c = arr * np.float32(scale_factor) + np.float32(add_offset) - np.float32(273.15)
    temp_c = np.clip(temp_c, -60.0, 90.0)
    temp_c[invalid] = np.nan
    return temp_c.astype(np.float32)


def build_qa_pixel_clear_mask(
    qa_array: np.ndarray,
    mask_fill: bool = True,
    mask_dilated_cloud: bool = True,
    mask_cirrus: bool = True,
    mask_cloud: bool = True,
    mask_cloud_shadow: bool = True,
    mask_snow: bool = False,
) -> np.ndarray:
    """Construit un masque booléen (`True` = pixel clair exploitable) à partir de `QA_PIXEL` Landsat C2 L2."""
    qa = np.asarray(qa_array, dtype=np.uint16)
    bad_bits = 0
    if mask_fill:
        bad_bits |= QA_BIT_FILL
    if mask_dilated_cloud:
        bad_bits |= QA_BIT_DILATED_CLOUD
    if mask_cirrus:
        bad_bits |= QA_BIT_CIRRUS
    if mask_cloud:
        bad_bits |= QA_BIT_CLOUD
    if mask_cloud_shadow:
        bad_bits |= QA_BIT_CLOUD_SHADOW
    if mask_snow:
        bad_bits |= QA_BIT_SNOW
    return (qa & np.uint16(bad_bits)) == 0


def preprocess_landsat_stack(
    band_paths: Dict[str, Path],
    aoi_gdf: gpd.GeoDataFrame,
    metadata: Optional[Dict[str, Any]] = None,
    zone_name: Optional[str] = None,
    target_crs: Optional[str] = None,
    resolution: float = TARGET_RESOLUTION,
    apply_qa_mask: bool = LANDSAT_APPLY_QA_MASK,
    force: bool = False,
    verbose: bool = True,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any], pd.DataFrame]:
    """Calibre les 6 bandes SR [0, 1] + ST_B10 (°C), applique `QA_PIXEL`, reprojette à `resolution` m et découpe.

    Valide strictement le cache sur `product_id`, `qa_mask_applied`, `thermal_included`,
    le CRS cible, la résolution spatiale et l'emprise exacte de la grille afin d'éviter
    toute réutilisation d'un stack géométriquement incompatible.
    """
    create_project_structure(verbose=False)
    gdf = aoi_gdf
    metadata = metadata or {}

    resolved_crs = (
        str(gdf.crs or TARGET_CRS)
        if (target_crs is None or str(target_crs).upper() == "AUTO")
        else str(target_crs)
    )
    if str(gdf.crs) != resolved_crs:
        gdf = gdf.to_crs(resolved_crs)
    target_crs = resolved_crs

    label = zone_name or metadata.get("zone_name") or (
        str(gdf["nom_commune"].iloc[0]) if "nom_commune" in gdf.columns else COMMUNE_NAME
    )
    stack_path = get_zone_paths(label, target_crs=target_crs)["stack_tif"]

    has_thermal = (
        LANDSAT_THERMAL_BAND in band_paths
        and Path(band_paths[LANDSAT_THERMAL_BAND]).exists()
    )

    # 1. Construction de la grille de référence commune dans target_crs à la résolution cible
    minx, miny, maxx, maxy = gdf.total_bounds
    grid_minx = math.floor(minx / resolution) * resolution
    grid_miny = math.floor(miny / resolution) * resolution
    grid_maxx = math.ceil(maxx / resolution) * resolution
    grid_maxy = math.ceil(maxy / resolution) * resolution

    width = int(round((grid_maxx - grid_minx) / resolution))
    height = int(round((grid_maxy - grid_miny) / resolution))
    dst_transform = from_origin(grid_minx, grid_maxy, resolution, resolution)

    if stack_path.exists() and not force:
        expected_pid = str(metadata.get("product_id", ""))
        expected_crs_obj = RasterioCRS.from_user_input(target_crs)
        cache_valid = False
        try:
            with rasterio.open(stack_path) as src:
                tags = src.tags()
                cached_pid = str(tags.get("product_id", ""))
                cached_qa = str(tags.get("qa_mask_applied", ""))
                cached_thermal = str(tags.get("thermal_included", "False"))
                crs_ok = src.crs is not None and (src.crs == expected_crs_obj)
                res_ok = (
                    math.isclose(abs(src.transform.a), resolution, rel_tol=1e-4, abs_tol=1e-4)
                    and math.isclose(abs(src.transform.e), resolution, rel_tol=1e-4, abs_tol=1e-4)
                )
                grid_ok = (
                    src.width == width
                    and src.height == height
                    and math.isclose(src.transform.c, grid_minx, abs_tol=1e-2)
                    and math.isclose(src.transform.f, grid_maxy, abs_tol=1e-2)
                )
                cache_valid = (
                    (not expected_pid or cached_pid == expected_pid)
                    and cached_qa == str(bool(apply_qa_mask))
                    and cached_thermal == str(bool(has_thermal))
                    and crs_ok
                    and res_ok
                    and grid_ok
                )
                if not cache_valid:
                    logger.info(
                        "Cache raster invalidé pour %s (crs_ok=%s, res_ok=%s, grid_ok=%s, pid=%s/%s).",
                        stack_path.name, crs_ok, res_ok, grid_ok, cached_pid, expected_pid,
                    )
        except Exception:
            cache_valid = False
        if cache_valid:
            bands_dict, profile = load_preprocessed_stack(stack_path)
            qc_df = compute_bands_qc_table(bands_dict)
            return bands_dict, profile, qc_df

    # Masque booléen de la zone d'étude (True = hors zone -> NaN)
    outside_mask = geometry_mask(
        geometries=gdf.geometry,
        out_shape=(height, width),
        transform=dst_transform,
        invert=False,
    )

    # 2. Reprojection (plus proche voisin) et décodage du masque qualité QA_PIXEL (CFMask)
    qa_invalid_mask = np.zeros((height, width), dtype=bool)
    qa_applied = False
    if apply_qa_mask and LANDSAT_QA_BAND in band_paths and Path(band_paths[LANDSAT_QA_BAND]).exists():
        qa_path = Path(band_paths[LANDSAT_QA_BAND])
        with rasterio.open(qa_path) as qa_src:
            qa_raw = qa_src.read(1).astype(np.uint16)
            qa_dst = np.ones((height, width), dtype=np.uint16)  # 1 = Fill (bit 0)
            reproject(
                source=qa_raw,
                destination=qa_dst,
                src_transform=qa_src.transform,
                src_crs=qa_src.crs,
                src_nodata=1,
                dst_transform=dst_transform,
                dst_crs=target_crs,
                dst_nodata=1,
                resampling=Resampling.nearest,
            )
        qa_invalid_mask = ~build_qa_pixel_clear_mask(qa_dst)
        qa_applied = True

    scale_factor = float(metadata.get("scale_factor", LANDSAT_SCALE_FACTOR))
    add_offset = float(metadata.get("add_offset", LANDSAT_ADD_OFFSET))

    inside_count = int((~outside_mask).sum())
    qa_masked_inside = int((qa_invalid_mask & (~outside_mask)).sum())
    qa_masked_pct = (qa_masked_inside / max(inside_count, 1)) * 100.0

    if verbose:
        print("=" * 72)
        print(f"PRÉTRAITEMENT LANDSAT C2 L2 — {label.upper()} ({target_crs}, {resolution:.0f} m)")
        print("=" * 72)
        print(f"  Grille de sortie    : {width} colonnes x {height} lignes (résolution {resolution:.0f} m)")
        print(f"  Calibration SR      : SR = DN * {scale_factor} + ({add_offset})")
        print(
            f"  Masque QA_PIXEL     : {'activé' if qa_applied else 'désactivé'} "
            f"({qa_masked_inside:,} px masqués dans la zone, soit {qa_masked_pct:.2f} %)"
        )
        print(f"  Pixels dans la zone : {inside_count:,} / {width * height:,} ({(~outside_mask).mean() * 100:.1f} %)")

    combined_invalid = outside_mask | qa_invalid_mask
    valid_inside_count = int((~combined_invalid).sum())
    if valid_inside_count == 0:
        raise ValueError(
            f"Aucun pixel valide exploitable dans la zone '{label}' après masquage QA_PIXEL et découpage "
            f"(pixels dans la zone : {inside_count:,}, masqués QA : {qa_masked_inside:,}). "
            "Vérifiez la couverture nuageuse ou choisissez une autre date/fenêtre STAC."
        )
    bands_dict: Dict[str, np.ndarray] = {}

    for band in REQUIRED_BANDS:
        src_path = band_paths[band]
        try:
            with rasterio.open(src_path) as src:
                src_crs = src.crs
                src_res = src.res[0]
                raw_dn = src.read(1)

                src_refl = dn_to_surface_reflectance(
                    raw_dn,
                    scale_factor=scale_factor,
                    add_offset=add_offset,
                    nodata_value=src.nodata if src.nodata is not None else 0.0,
                )

                dst_arr = np.full((height, width), np.nan, dtype=np.float32)
                reproject(
                    source=src_refl,
                    destination=dst_arr,
                    src_transform=src.transform,
                    src_crs=src_crs,
                    src_nodata=np.nan,
                    dst_transform=dst_transform,
                    dst_crs=target_crs,
                    dst_nodata=np.nan,
                    resampling=Resampling.bilinear,
                )

                dst_arr[combined_invalid] = np.nan
                dst_arr = np.where(np.isfinite(dst_arr), np.clip(dst_arr, 0.0001, 1.0), np.nan).astype(np.float32)
                valid = dst_arr[np.isfinite(dst_arr)]
                if valid.size == 0:
                    raise ValueError(
                        f"Aucun pixel valide pour la bande {band} sur la zone '{label}' après masquage/reprojection "
                        "(zone entièrement masquée, couverte de nuages ou hors emprise raster)."
                    )
                bands_dict[band] = dst_arr

                if verbose:
                    print(
                        f"  - {band:<6} ({src_res:.0f} m {src_crs} -> {resolution:.0f} m {target_crs}) | "
                        f"médiane={np.median(valid):.4f}, P02={np.percentile(valid, 2):.4f}, P98={np.percentile(valid, 98):.4f}"
                    )
        except Exception as exc:
            logger.error("Erreur de prétraitement sur la bande %s (%s) : %s", band, src_path, exc)
            raise RuntimeError(f"Échec du prétraitement pour la bande {band} : {exc}") from exc

    # Calibration et reprojection de la bande thermique ST_B10 (Température de surface en °C)
    thermal_scale = float(metadata.get("thermal_scale_factor", LANDSAT_THERMAL_SCALE_FACTOR))
    thermal_offset = float(metadata.get("thermal_add_offset", LANDSAT_THERMAL_ADD_OFFSET))
    ordered_bands = list(REQUIRED_BANDS)
    if has_thermal:
        th_path = Path(band_paths[LANDSAT_THERMAL_BAND])
        try:
            with rasterio.open(th_path) as src:
                src_crs = src.crs
                src_res = src.res[0]
                raw_dn = src.read(1)
                src_temp_c = dn_to_surface_temperature_c(
                    raw_dn,
                    scale_factor=thermal_scale,
                    add_offset=thermal_offset,
                    nodata_value=src.nodata if src.nodata is not None else 0.0,
                )
                dst_th = np.full((height, width), np.nan, dtype=np.float32)
                reproject(
                    source=src_temp_c,
                    destination=dst_th,
                    src_transform=src.transform,
                    src_crs=src_crs,
                    src_nodata=np.nan,
                    dst_transform=dst_transform,
                    dst_crs=target_crs,
                    dst_nodata=np.nan,
                    resampling=Resampling.bilinear,
                )
                dst_th[combined_invalid] = np.nan
                bands_dict[LANDSAT_THERMAL_BAND] = dst_th.astype(np.float32)
                ordered_bands.append(LANDSAT_THERMAL_BAND)
                valid_t = dst_th[np.isfinite(dst_th)]
                if valid_t.size == 0:
                    logger.warning("Bande thermique %s entièrement NaN après masquage sur '%s'.", LANDSAT_THERMAL_BAND, label)
                elif verbose:
                    print(
                        f"  - {LANDSAT_THERMAL_BAND:<6} ({src_res:.0f} m {src_crs} -> {resolution:.0f} m {target_crs}) | "
                        f"médiane={np.median(valid_t):.2f} °C, P02={np.percentile(valid_t, 2):.2f} °C, P98={np.percentile(valid_t, 98):.2f} °C"
                    )
        except Exception as exc:
            logger.error("Erreur de prétraitement sur la bande thermique %s : %s", LANDSAT_THERMAL_BAND, exc)
            raise RuntimeError(f"Échec du prétraitement pour {LANDSAT_THERMAL_BAND} : {exc}") from exc

    profile: Dict[str, Any] = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": len(ordered_bands),
        "dtype": "float32",
        "crs": target_crs,
        "transform": dst_transform,
        "nodata": float("nan"),
        "compress": "deflate",
        "tiled": True,
    }

    with rasterio.open(stack_path, "w", **profile) as dst:
        for idx, band in enumerate(ordered_bands, start=1):
            dst.write(bands_dict[band], idx)
            dst.set_band_description(idx, band)
        dst.update_tags(
            zone_name=label,
            product_id=str(metadata.get("product_id", "")),
            platform=str(metadata.get("platform", "")),
            wrs_path_row=str(metadata.get("wrs_path_row", "")),
            collection_category=str(metadata.get("collection_category", "")),
            acquisition_date=str(metadata.get("date", "")),
            target_crs=str(target_crs),
            resolution_m=str(resolution),
            scale_factor=str(scale_factor),
            add_offset=str(add_offset),
            thermal_scale_factor=str(thermal_scale),
            thermal_add_offset=str(thermal_offset),
            thermal_included=str(bool(has_thermal)),
            qa_mask_applied=str(bool(qa_applied)),
            units="SR_B2_B7_0_1_and_ST_B10_Celsius",
        )

    if verbose:
        print(f"Stack multi-bandes sauvegardé : {stack_path.name}")

    qc_df = compute_bands_qc_table(bands_dict)
    return bands_dict, profile, qc_df


def load_preprocessed_stack(stack_path: Path = LANDSAT_STACK_TIF) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Charge le stack multi-bandes Landsat prétraité depuis un fichier GeoTIFF."""
    bands_dict: Dict[str, np.ndarray] = {}
    fallback_names = list(REQUIRED_BANDS) + [LANDSAT_THERMAL_BAND]
    try:
        with rasterio.open(stack_path) as src:
            profile = src.profile.copy()
            descriptions = src.descriptions
            for idx in range(1, src.count + 1):
                bname = (
                    descriptions[idx - 1]
                    if descriptions and descriptions[idx - 1]
                    else fallback_names[idx - 1]
                )
                bands_dict[bname] = src.read(idx).astype(np.float32)
    except Exception as exc:
        logger.error("Impossible de lire le stack prétraité %s : %s", stack_path, exc)
        raise RuntimeError(f"Erreur de lecture du raster {stack_path} : {exc}") from exc
    return bands_dict, profile


# Alias public explicite pour appels externes et tests
preprocess_images = preprocess_landsat_stack


def compute_bands_qc_table(bands_dict: Dict[str, np.ndarray]) -> pd.DataFrame:
    """Calcule un tableau synthétique de contrôle qualité radiométrique pour toutes les bandes Landsat.

    Gère explicitement les matrices entièrement masquées (`valid.size == 0`) sans lever d'erreur NumPy.
    """
    rows = []
    ordered = [b for b in list(REQUIRED_BANDS) + [LANDSAT_THERMAL_BAND] if b in bands_dict]
    for band in ordered:
        arr = bands_dict[band]
        valid = arr[np.isfinite(arr)]
        info = BAND_INFO.get(band, {"name": band, "wavelength_nm": None, "resolution_m": 30, "unit": ""})
        if valid.size == 0:
            logger.warning("Bande %s sans aucun pixel valide dans compute_bands_qc_table.", band)
            stats_vals = dict(Min=np.nan, P02=np.nan, Mediane=np.nan, Moyenne=np.nan, Ecart_type=np.nan, P98=np.nan, Max=np.nan)
        else:
            stats_vals = dict(
                Min=round(float(np.min(valid)), 4),
                P02=round(float(np.percentile(valid, 2)), 4),
                Mediane=round(float(np.median(valid)), 4),
                Moyenne=round(float(np.mean(valid)), 4),
                Ecart_type=round(float(np.std(valid)), 4),
                P98=round(float(np.percentile(valid, 98)), 4),
                Max=round(float(np.max(valid)), 4),
            )
        rows.append(
            {
                "Bande": band,
                "Nom": info["name"],
                "Longueur_onde_nm": info["wavelength_nm"],
                "Resolution_grille_m": info["resolution_m"],
                "Unite": info.get("unit", "SR"),
                **stats_vals,
                "Pixels_valides": int(valid.size),
            }
        )
    return pd.DataFrame(rows)
