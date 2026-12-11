# -*- coding: utf-8 -*-
"""Suite de tests automatisés pour le pipeline Landsat 8/9 C2 L2 (24 indices : 18 optiques + 6 thermiques)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import scripts  # noqa: F401 — configure PROJ_DATA / GDAL_DATA avant geopandas/rasterio

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from scripts.config import get_zone_paths
from scripts.indices import (
    INDICES_ORDER,
    OPTICAL_INDICES_ORDER,
    compute_all_indices,
    compute_all_indices_chunked,
    compute_bai,
    compute_ebbi,
    compute_ibi,
    compute_indices_statistics,
    compute_mndwi,
    compute_ndvi,
    compute_rsei,
    compute_tvdi,
    compute_utfvi,
    compute_vswi,
)
from scripts.preprocessing import (
    QA_BIT_CIRRUS,
    QA_BIT_CLOUD,
    QA_BIT_CLOUD_SHADOW,
    QA_BIT_DILATED_CLOUD,
    QA_BIT_FILL,
    build_qa_pixel_clear_mask,
    compute_bands_qc_table,
    dn_to_surface_reflectance,
    dn_to_surface_temperature_c,
    preprocess_landsat_stack,
)


def _make_synthetic_landsat_scene(height: int = 40, width: int = 40) -> Dict[str, np.ndarray]:
    """Construit une scène synthétique réaliste (4 quadrants : forêt, agricole, urbain chaud, eau fraîche)."""
    rng = np.random.default_rng(42)
    bands = {k: np.zeros((height, width), dtype=np.float32) for k in ("SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7", "ST_B10")}
    mid_r, mid_c = height // 2, width // 2

    # Signatures spectrales + thermiques réalistes (avec léger bruit pour éviter les covariances dégénérées)
    profiles = {
        "forest": (slice(0, mid_r), slice(0, mid_c),       dict(SR_B2=0.03, SR_B3=0.06, SR_B4=0.03, SR_B5=0.45, SR_B6=0.16, SR_B7=0.07, ST_B10=28.0)),
        "agri":   (slice(0, mid_r), slice(mid_c, width),   dict(SR_B2=0.06, SR_B3=0.09, SR_B4=0.09, SR_B5=0.30, SR_B6=0.22, SR_B7=0.14, ST_B10=35.0)),
        "urban":  (slice(mid_r, height), slice(0, mid_c),  dict(SR_B2=0.12, SR_B3=0.14, SR_B4=0.18, SR_B5=0.20, SR_B6=0.28, SR_B7=0.23, ST_B10=44.0)),
        "water":  (slice(mid_r, height), slice(mid_c, width), dict(SR_B2=0.05, SR_B3=0.06, SR_B4=0.03, SR_B5=0.01, SR_B6=0.008, SR_B7=0.005, ST_B10=24.0)),
    }
    for _, (rs, cs, vals) in profiles.items():
        h_q = rs.stop - rs.start
        w_q = cs.stop - cs.start
        for b, mean_v in vals.items():
            noise_scale = 0.8 if b == "ST_B10" else 0.008
            arr = mean_v + rng.normal(0.0, noise_scale, size=(h_q, w_q))
            if b != "ST_B10":
                arr = np.clip(arr, 0.001, 0.99)
            bands[b][rs, cs] = arr.astype(np.float32)

    return bands


# ---------------------------------------------------------------------------
# 1. Calibration radiométrique USGS C2 L2 (Optique SR & Thermique ST_B10) + QA
# ---------------------------------------------------------------------------

def test_dn_to_surface_reflectance_calibration_and_fill():
    dn = np.array([[0, 7273, 25455, 43636, 65000]], dtype=np.uint16)
    sr = dn_to_surface_reflectance(dn)
    assert np.isnan(sr[0, 0]), "DN=0 (Fill) doit produire NaN"
    assert sr[0, 1] == pytest.approx(0.0001, abs=1e-4)  # 7273*2.75e-5 - 0.2 = 0.0000075 -> clipped 0.0001
    assert sr[0, 2] == pytest.approx(25455 * 0.0000275 - 0.2, abs=1e-4)
    assert sr[0, 3] == pytest.approx(1.0, abs=1e-4)
    assert sr[0, 4] == pytest.approx(1.0, abs=1e-4)  # clipped upper bound 1.0


def test_dn_to_surface_temperature_c_calibration_and_fill():
    # 300 K = 26.85 °C -> DN ≈ (300 - 149) / 0.00341802 ≈ 44178
    dn = np.array([[0, 44178]], dtype=np.uint16)
    lst_c = dn_to_surface_temperature_c(dn)
    assert np.isnan(lst_c[0, 0]), "DN=0 (Fill) doit produire NaN"
    expected_c = 44178 * 0.00341802 + 149.0 - 273.15
    assert lst_c[0, 1] == pytest.approx(expected_c, abs=1e-3)


def test_qa_pixel_cfmask_bitmask_decoding():
    qa = np.array(
        [
            [
                1 << 6,                  # Clear land (bit 6) -> valide
                QA_BIT_FILL,             # Fill -> masqué
                QA_BIT_DILATED_CLOUD,    # Dilated cloud -> masqué
                QA_BIT_CIRRUS,           # Cirrus -> masqué
                QA_BIT_CLOUD,            # Cloud -> masqué
                QA_BIT_CLOUD_SHADOW,     # Cloud shadow -> masqué
            ]
        ],
        dtype=np.uint16,
    )
    clear = build_qa_pixel_clear_mask(qa)
    assert clear.tolist() == [[True, False, False, False, False, False]]


# ---------------------------------------------------------------------------
# 2. Dénominateurs nuls, masques entièrement invalides et convention BAI
# ---------------------------------------------------------------------------

def test_zero_denominators_produce_nan_without_error():
    zeros = np.zeros((4, 4), dtype=np.float32)
    bands = {b: zeros.copy() for b in ("SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7")}
    for name in ("NDVI", "GNDVI", "NDWI", "NDMI", "NDBI", "NBR", "MNDWI", "NBR2", "BSI"):
        arr = compute_all_indices(bands, verbose=False)[name]
        assert np.all(np.isnan(arr)), f"{name} devrait être NaN sur dénominateur nul"
    assert np.all(np.isnan(compute_ndvi(bands)))
    assert np.all(np.isnan(compute_mndwi(bands)))


def test_ibi_exact_analytical_value_on_simple_matrix():
    # Vérification analytique exacte sur une matrice 1x1 simple
    b = {
        "SR_B3": np.array([[0.10]], dtype=np.float32),
        "SR_B4": np.array([[0.20]], dtype=np.float32),
        "SR_B5": np.array([[0.20]], dtype=np.float32),
        "SR_B6": np.array([[0.40]], dtype=np.float32),
    }
    ndbi = (0.40 - 0.20) / (0.40 + 0.20)               # 1/3
    savi = ((0.20 - 0.20) / (0.20 + 0.20 + 0.5)) * 1.5  # 0.0
    mndwi = (0.10 - 0.40) / (0.10 + 0.40)               # -0.6
    half_sm = 0.5 * ((savi + 1.0) + (mndwi + 1.0))      # 0.7
    expected = ((ndbi + 1.0) - half_sm) / ((ndbi + 1.0) + half_sm)
    ibi = compute_ibi(b)
    assert ibi[0, 0] == pytest.approx(expected, abs=1e-5)


def test_tvdi_and_rsei_return_nan_on_too_few_valid_pixels():
    # Moins de 20 pixels valides -> repli propre en NaN sans erreur numérique
    tiny = {
        k: np.full((3, 3), 0.25 if k != "ST_B10" else 35.0, dtype=np.float32)
        for k in ("SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7", "ST_B10")
    }
    assert np.all(np.isnan(compute_tvdi(tiny)))
    assert np.all(np.isnan(compute_rsei(tiny)))


def test_all_nan_masks_handled_gracefully_in_qc_and_statistics():
    empty = np.full((6, 6), np.nan, dtype=np.float32)
    bands = {b: empty.copy() for b in ("SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7", "ST_B10")}

    qc_df = compute_bands_qc_table(bands)
    assert (qc_df["Pixels_valides"] == 0).all()
    assert qc_df["Min"].isna().all()

    indices = compute_all_indices(bands, verbose=False)
    assert len(indices) == 24
    stats_df = compute_indices_statistics(indices)
    assert (stats_df["Pixels_valides"] == 0).all()
    assert stats_df["Mediane"].isna().all()

    with pytest.raises(ValueError, match="sans aucun pixel valide"):
        compute_indices_statistics(indices, raise_on_empty=True)


def test_bai_cap_convention_vs_unclipped():
    # Pixel proche du point de convergence charbon (Red=0.10, NIR=0.06) : BAI brut = 1 / (0.005^2 + 0.005^2) = 20 000
    bands = {
        "SR_B4": np.array([[0.105, 0.25]], dtype=np.float32),
        "SR_B5": np.array([[0.065, 0.40]], dtype=np.float32),
    }
    bai_capped = compute_bai(bands, cap=1000.0)
    bai_raw = compute_bai(bands, cap=None)
    assert bai_capped[0, 0] == pytest.approx(1000.0)
    assert bai_raw[0, 0] == pytest.approx(20000.0, rel=1e-3)
    assert bai_capped[0, 1] == pytest.approx(bai_raw[0, 1], rel=1e-5)


# ---------------------------------------------------------------------------
# 3. Cohérence physique d'IBI, UTFVI, TVDI, VSWI, EBBI et RSEI
# ---------------------------------------------------------------------------

def test_ibi_tvdi_rsei_and_thermal_physical_ordering():
    bands = _make_synthetic_landsat_scene(40, 40)
    mid = 20

    ibi = compute_ibi(bands)
    utfvi = compute_utfvi(bands)
    tvdi = compute_tvdi(bands)
    vswi = compute_vswi(bands)
    ebbi = compute_ebbi(bands)
    rsei = compute_rsei(bands)

    # IBI : urbain > agricole > forêt > eau
    assert np.nanmedian(ibi[mid:, :mid]) > np.nanmedian(ibi[:mid, :mid])
    assert np.nanmedian(ibi[mid:, :mid]) > np.nanmedian(ibi[mid:, mid:])

    # UTFVI : urbain chaud positif, forêt et eau négatifs
    assert np.nanmedian(utfvi[mid:, :mid]) > 0.0
    assert np.nanmedian(utfvi[:mid, :mid]) < 0.0
    assert np.nanmedian(utfvi[mid:, mid:]) < 0.0

    # TVDI dans [0, 1] : urbain sec > forêt humide
    assert np.nanmin(tvdi) >= 0.0 and np.nanmax(tvdi) <= 1.0
    assert np.nanmedian(tvdi[mid:, :mid]) > np.nanmedian(tvdi[:mid, :mid])

    # VSWI : forêt hydratée > urbain
    assert np.nanmedian(vswi[:mid, :mid]) > np.nanmedian(vswi[mid:, :mid])

    # EBBI : urbain chaud > forêt fraîche
    assert np.nanmedian(ebbi[mid:, :mid]) > np.nanmedian(ebbi[:mid, :mid])

    # RSEI dans [0, 1] : forêt fraîche > urbain chaud
    assert np.nanmin(rsei) >= 0.0 and np.nanmax(rsei) <= 1.0
    assert np.nanmedian(rsei[:mid, :mid]) > np.nanmedian(rsei[mid:, :mid])


# ---------------------------------------------------------------------------
# 4. Parité complète NumPy vs Dask/xarray sur les 24 indices
# ---------------------------------------------------------------------------

def test_dask_chunked_parity_all_24_indices():
    bands = _make_synthetic_landsat_scene(40, 40)
    idx_np = compute_all_indices(bands, verbose=False)
    idx_da = compute_all_indices_chunked(bands, chunk_size=16, verbose=False)

    assert list(idx_np.keys()) == INDICES_ORDER
    assert list(idx_da.keys()) == INDICES_ORDER
    for name in INDICES_ORDER:
        np.testing.assert_allclose(idx_da[name], idx_np[name], rtol=1e-3, atol=1e-3, equal_nan=True)


def test_optical_only_mode_without_thermal_band():
    bands = _make_synthetic_landsat_scene(20, 20)
    bands.pop("ST_B10")
    idx_np = compute_all_indices(bands, verbose=False)
    idx_da = compute_all_indices_chunked(bands, chunk_size=10, verbose=False)
    assert list(idx_np.keys()) == OPTICAL_INDICES_ORDER
    assert list(idx_da.keys()) == OPTICAL_INDICES_ORDER


# ---------------------------------------------------------------------------
# 5. Cache géométrique (CRS + résolution) et échec explicite si zone masquée
# ---------------------------------------------------------------------------

def test_rennes_paths_vary_with_crs():
    p_2154 = get_zone_paths("Rennes", target_crs="EPSG:2154")
    p_32630 = get_zone_paths("Rennes", target_crs="EPSG:32630")
    assert p_2154["stack_tif"].name == "landsat_rennes_stack_2154.tif"
    assert p_32630["stack_tif"].name == "landsat_rennes_stack_32630.tif"
    assert p_2154["stack_tif"] != p_32630["stack_tif"]


def _write_synthetic_raw_tifs(tmp_dir: Path, all_cloudy: bool = False) -> tuple[Dict[str, Path], gpd.GeoDataFrame]:
    """Écrit un mini jeu brut Landsat (SR_B2–B7 + ST_B10 + QA_PIXEL) en EPSG:2154 pour tester preprocessing."""
    transform = from_origin(350000.0, 6790000.0, 30.0, 30.0)
    h, w = 20, 20
    prof = {
        "driver": "GTiff",
        "height": h,
        "width": w,
        "count": 1,
        "dtype": "uint16",
        "crs": "EPSG:2154",
        "transform": transform,
        "nodata": 0,
    }
    dn_values = {
        "SR_B2": 9500, "SR_B3": 10500, "SR_B4": 10000,
        "SR_B5": 20000, "SR_B6": 15000, "SR_B7": 12000, "ST_B10": 45000,
    }
    band_paths: Dict[str, Path] = {}
    for b, val in dn_values.items():
        fp = tmp_dir / f"TEST_{b}.tif"
        with rasterio.open(fp, "w", **prof) as dst:
            dst.write(np.full((h, w), val, dtype=np.uint16), 1)
        band_paths[b] = fp

    qa_fp = tmp_dir / "TEST_QA_PIXEL.tif"
    qa_prof = {**prof, "nodata": 1}
    qa_val = QA_BIT_CLOUD if all_cloudy else (1 << 6)
    with rasterio.open(qa_fp, "w", **qa_prof) as dst:
        dst.write(np.full((h, w), qa_val, dtype=np.uint16), 1)
    band_paths["QA_PIXEL"] = qa_fp

    aoi = gpd.GeoDataFrame(
        {"nom_commune": ["TestZone"]},
        geometry=[box(350060.0, 6789460.0, 350540.0, 6789940.0)],
        crs="EPSG:2154",
    )
    return band_paths, aoi


def test_preprocess_cache_invalidates_on_resolution_change(tmp_path: Path, monkeypatch):
    band_paths, aoi = _write_synthetic_raw_tifs(tmp_path, all_cloudy=False)
    cached_stack = tmp_path / "stack_test.tif"
    monkeypatch.setattr(
        "scripts.preprocessing.get_zone_paths",
        lambda label, target_crs=None: {"stack_tif": cached_stack},
    )

    meta = {"product_id": "LC08_TEST_01", "zone_name": "TestZone"}
    bands_30, prof_30, _ = preprocess_landsat_stack(
        band_paths, aoi, metadata=meta, zone_name="TestZone", target_crs="EPSG:2154", resolution=30.0, verbose=False
    )
    assert prof_30["transform"].a == pytest.approx(30.0)
    assert cached_stack.exists()

    # Changer la résolution à 60 m doit invalider le cache et recalculer une grille 60 m
    bands_60, prof_60, _ = preprocess_landsat_stack(
        band_paths, aoi, metadata=meta, zone_name="TestZone", target_crs="EPSG:2154", resolution=60.0, verbose=False
    )
    assert prof_60["transform"].a == pytest.approx(60.0)
    assert bands_60["SR_B5"].shape != bands_30["SR_B5"].shape

    # Changer le CRS cible vers EPSG:32630 sur le même chemin de cache doit aussi l'invalider
    bands_utm, prof_utm, _ = preprocess_landsat_stack(
        band_paths, aoi, metadata=meta, zone_name="TestZone", target_crs="EPSG:32630", resolution=30.0, verbose=False
    )
    assert str(prof_utm["crs"]).endswith("32630") or prof_utm["crs"].to_epsg() == 32630
    assert np.isfinite(bands_utm["SR_B5"]).any()


def test_preprocess_raises_explicit_error_when_fully_masked(tmp_path: Path, monkeypatch):
    band_paths, aoi = _write_synthetic_raw_tifs(tmp_path, all_cloudy=True)
    cached_stack = tmp_path / "stack_cloudy.tif"
    monkeypatch.setattr(
        "scripts.preprocessing.get_zone_paths",
        lambda label, target_crs=None: {"stack_tif": cached_stack},
    )

    with pytest.raises(ValueError, match="Aucun pixel valide"):
        preprocess_landsat_stack(
            band_paths, aoi, metadata={"product_id": "LC08_CLOUDY"}, zone_name="TestZone", target_crs="EPSG:2154", verbose=False
        )
