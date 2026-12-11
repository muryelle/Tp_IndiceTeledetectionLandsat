# -*- coding: utf-8 -*-
"""Configuration centrale chargée depuis `config.yaml` et gestion dynamique des zones d'étude.

TP2 – Les indices de télédétection avec Landsat 8/9 (Collection 2 Level-2)
Zone d'étude par défaut : Commune de Rennes (INSEE 35238, France).
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

from scripts.logging_utils import get_logger

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_YAML_PATH = PROJECT_ROOT / "config.yaml"


def load_config(config_path: Optional[Path] = None) -> Dict[str, Any]:
    """Charge la configuration centralisée depuis `config.yaml`.

    Parameters
    ----------
    config_path : Path | None
        Chemin personnalisé vers un fichier YAML ; utilise `config.yaml` à la racine par défaut.

    Returns
    -------
    dict
        Dictionnaire complet de configuration du projet.
    """
    path = Path(config_path) if config_path is not None else CONFIG_YAML_PATH
    if yaml is not None and path.exists():
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
            if isinstance(data, dict):
                return data
    return {}


CONFIG: Dict[str, Any] = load_config()

# Logger par défaut configuré depuis config.yaml
_LOG_CFG = CONFIG.get("logging", {})
LOG_LEVEL: str = str(_LOG_CFG.get("level", "WARNING"))
LOG_FILE: Optional[Path] = (
    (PROJECT_ROOT / _LOG_CFG["log_file"]) if _LOG_CFG.get("log_file") else None
)
logger = get_logger("tp2.config", level=LOG_LEVEL, log_file=LOG_FILE)


def slugify_zone(name: str) -> str:
    """Convertit un nom de commune/zone en identifiant de fichier propre (ASCII minuscules).

    Parameters
    ----------
    name : str
        Nom lisible de la zone (ex. `"Saint-Malo"`, `"Île-de-France"`).

    Returns
    -------
    str
        Slug ASCII en minuscules (ex. `"saint_malo"`).
    """
    normalized = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", normalized.strip().lower()).strip("_")
    return slug or "zone_etude"


# ---------------------------------------------------------------------------
# Chemins racines du projet (chargés depuis config.yaml, portables via pathlib)
# ---------------------------------------------------------------------------
_PATHS = CONFIG.get("paths", {})
VECTOR_DIR = PROJECT_ROOT / _PATHS.get("vector_dir", "data/vector")
RAW_DIR = PROJECT_ROOT / _PATHS.get("raw_dir", "data/raw")
PROCESSED_DIR = PROJECT_ROOT / _PATHS.get("processed_dir", "data/processed")

GEOTIFF_DIR = PROJECT_ROOT / _PATHS.get("geotiff_dir", "outputs/indices_geotiff")
FIGURES_DIR = PROJECT_ROOT / _PATHS.get("figures_dir", "outputs/figures")
STATS_DIR = PROJECT_ROOT / _PATHS.get("stats_dir", "outputs/stats")

PROJECT_DIRS: List[Path] = [
    VECTOR_DIR,
    RAW_DIR,
    PROCESSED_DIR,
    GEOTIFF_DIR,
    FIGURES_DIR,
    STATS_DIR,
]

# Paramètres géographiques par défaut (chargés depuis config.yaml)
_STUDY = CONFIG.get("study_area", {})
COMMUNE_NAME: str = str(_STUDY.get("commune_name", "Rennes"))
COUNTRY_NAME: str = str(_STUDY.get("country", "France"))
COMMUNE_INSEE: Optional[str] = _STUDY.get("code_insee", "35238")
_RAW_TARGET_CRS: str = str(_STUDY.get("target_crs", "AUTO"))
TARGET_CRS: str = "EPSG:2154" if _RAW_TARGET_CRS.upper() == "AUTO" else _RAW_TARGET_CRS
DEFAULT_TARGET_CRS_MODE: str = _RAW_TARGET_CRS
WGS84_CRS: str = str(_STUDY.get("wgs84_crs", "EPSG:4326"))
TARGET_RESOLUTION: float = float(_STUDY.get("target_resolution_m", 30.0))
DOWNLOAD_BUFFER_M: float = float(_STUDY.get("download_buffer_m", 1500.0))

# Chemins par défaut (Rennes — rétrocompatibles)
RENNES_GPKG = VECTOR_DIR / "rennes_commune_2154.gpkg"
STAC_METADATA_JSON = RAW_DIR / "landsat_stac_metadata.json"
LANDSAT_STACK_TIF = PROCESSED_DIR / "landsat_rennes_stack_2154.tif"
STATS_CSV = STATS_DIR / "statistiques_indices_rennes.csv"
TERRITORIAL_CSV = STATS_DIR / "profils_territoriaux_rennes.csv"


def get_zone_paths(zone_name: str = COMMUNE_NAME, target_crs: str = TARGET_CRS) -> Dict[str, Path]:
    """Retourne tous les chemins de fichiers (cache + exports) propres à une zone d'étude donnée.

    Parameters
    ----------
    zone_name : str
        Nom de la commune ou libellé de la zone d'étude.
    target_crs : str
        Code EPSG de la projection cible (ex. `"EPSG:2154"`).

    Returns
    -------
    dict[str, Path]
        Chemins isolés par zone pour éviter toute collision de cache ou d'export.
    """
    slug = slugify_zone(zone_name)
    epsg_tag = str(target_crs).split(":")[-1] if ":" in str(target_crs) else "proj"

    if slug == "rennes":
        is_default_crs = epsg_tag == "2154"
        return {
            "slug": Path(slug),
            "vector_gpkg": RENNES_GPKG if is_default_crs else (VECTOR_DIR / f"rennes_commune_{epsg_tag}.gpkg"),
            "raw_dir": RAW_DIR,
            "stac_metadata": STAC_METADATA_JSON,
            "stack_tif": LANDSAT_STACK_TIF if is_default_crs else (PROCESSED_DIR / f"landsat_rennes_stack_{epsg_tag}.tif"),
            "geotiff_dir": GEOTIFF_DIR,
            "figures_dir": FIGURES_DIR,
            "stats_csv": STATS_CSV,
            "territorial_csv": TERRITORIAL_CSV,
        }

    zone_raw_dir = RAW_DIR / slug
    zone_geotiff_dir = GEOTIFF_DIR / slug
    zone_figures_dir = FIGURES_DIR / slug
    for directory in (zone_raw_dir, zone_geotiff_dir, zone_figures_dir):
        directory.mkdir(parents=True, exist_ok=True)

    return {
        "slug": Path(slug),
        "vector_gpkg": VECTOR_DIR / f"{slug}_commune_{epsg_tag}.gpkg",
        "raw_dir": zone_raw_dir,
        "stac_metadata": zone_raw_dir / f"landsat_stac_metadata_{slug}.json",
        "stack_tif": PROCESSED_DIR / f"landsat_{slug}_stack_{epsg_tag}.tif",
        "geotiff_dir": zone_geotiff_dir,
        "figures_dir": zone_figures_dir,
        "stats_csv": STATS_DIR / f"statistiques_indices_{slug}.csv",
        "territorial_csv": STATS_DIR / f"profils_territoriaux_{slug}.csv",
    }


# ---------------------------------------------------------------------------
# Paramètres STAC, bandes Landsat 8/9 C2 L2, calibration et performance
# ---------------------------------------------------------------------------
_STAC = CONFIG.get("stac", {})
STAC_URL: str = str(_STAC.get("url", "https://planetarycomputer.microsoft.com/api/stac/v1"))
STAC_COLLECTION: str = str(_STAC.get("collection", "landsat-c2-l2"))
MAX_CLOUD_COVER: float = float(_STAC.get("max_cloud_cover_pct", 10.0))
SUMMER_START_MM_DD: str = str(_STAC.get("summer_start_mm_dd", "06-01"))
SUMMER_END_MM_DD: str = str(_STAC.get("summer_end_mm_dd", "08-31"))
SUMMER_FALLBACK_END_MM_DD: str = str(_STAC.get("summer_fallback_end_mm_dd", "09-30"))
MIN_COVERAGE_RATIO: float = float(_STAC.get("min_coverage_ratio", 0.99))

_L = CONFIG.get("landsat", {})
LANDSAT_PLATFORMS: List[str] = list(_L.get("platforms", ["landsat-8", "landsat-9"]))
LANDSAT_COLLECTION_CATEGORY: str = str(_L.get("collection_category", "T1"))
LANDSAT_SCALE_FACTOR: float = float(_L.get("scale_factor", 0.0000275))
LANDSAT_ADD_OFFSET: float = float(_L.get("add_offset", -0.2))
LANDSAT_THERMAL_SCALE_FACTOR: float = float(_L.get("thermal_scale_factor", 0.00341802))
LANDSAT_THERMAL_ADD_OFFSET: float = float(_L.get("thermal_add_offset", 149.0))
LANDSAT_INCLUDE_THERMAL: bool = bool(_L.get("include_thermal", True))
LANDSAT_THERMAL_BAND: str = str(_L.get("thermal_band", "ST_B10"))
LANDSAT_THERMAL_ASSET: str = str(_L.get("thermal_asset", "lwir11"))
LANDSAT_APPLY_QA_MASK: bool = bool(_L.get("apply_qa_mask", True))
LANDSAT_QA_BAND: str = "QA_PIXEL"
LANDSAT_QA_ASSET: str = str(_L.get("qa_asset", "qa_pixel"))

REQUIRED_BANDS: List[str] = list(
    _L.get("required_bands", ["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"])
)
ALL_SCIENCE_BANDS: List[str] = list(REQUIRED_BANDS) + (
    [LANDSAT_THERMAL_BAND] if LANDSAT_INCLUDE_THERMAL and LANDSAT_THERMAL_BAND not in REQUIRED_BANDS else []
)
BAND_INFO: Dict[str, Dict[str, object]] = _L.get(
    "bands",
    {
        "SR_B2": {
            "stac_asset": "blue",
            "name": "Blue (Bleu)",
            "wavelength_nm": 482,
            "bandwidth_nm": 60,
            "resolution_m": 30,
            "unit": "SR",
        },
        "SR_B3": {
            "stac_asset": "green",
            "name": "Green (Vert)",
            "wavelength_nm": 562,
            "bandwidth_nm": 57,
            "resolution_m": 30,
            "unit": "SR",
        },
        "SR_B4": {
            "stac_asset": "red",
            "name": "Red (Rouge)",
            "wavelength_nm": 655,
            "bandwidth_nm": 37,
            "resolution_m": 30,
            "unit": "SR",
        },
        "SR_B5": {
            "stac_asset": "nir08",
            "name": "NIR (Proche Infrarouge)",
            "wavelength_nm": 865,
            "bandwidth_nm": 28,
            "resolution_m": 30,
            "unit": "SR",
        },
        "SR_B6": {
            "stac_asset": "swir16",
            "name": "SWIR 1 (Infrarouge Ondes Courtes 1)",
            "wavelength_nm": 1609,
            "bandwidth_nm": 85,
            "resolution_m": 30,
            "unit": "SR",
        },
        "SR_B7": {
            "stac_asset": "swir22",
            "name": "SWIR 2 (Infrarouge Ondes Courtes 2)",
            "wavelength_nm": 2201,
            "bandwidth_nm": 187,
            "resolution_m": 30,
            "unit": "SR",
        },
        "ST_B10": {
            "stac_asset": "lwir11",
            "name": "TIR 1 (Infrarouge Thermique TIRS 1)",
            "wavelength_nm": 10895,
            "bandwidth_nm": 590,
            "resolution_m": 30,
            "native_resolution_m": 100,
            "unit": "°C",
        },
    },
)

_PERF = CONFIG.get("performance", {})
USE_DASK_CHUNKING: bool = bool(_PERF.get("use_dask_chunking", False))
DASK_CHUNK_SIZE: int = int(_PERF.get("chunk_size_px", 512))

TERRITORIAL_SITES: Dict[str, Dict[str, object]] = CONFIG.get(
    "territorial_sites_rennes",
    {
        "Centre urbain (République / Historique)": {
            "short_label": "Centre urbain",
            "category": "Urbain dense",
            "lon": -1.6789,
            "lat": 48.1098,
            "buffer_m": 300,
            "color": "#d62728",
            "description": "Hypercentre minéral de Rennes (bâti dense, voirie, place de la République).",
        },
        "Zone agricole (Plaine de la Prévalaye)": {
            "short_label": "Zone agricole",
            "category": "Agricole",
            "lon": -1.7275,
            "lat": 48.0970,
            "buffer_m": 300,
            "color": "#ff7f0e",
            "description": "Espaces agricoles et prairies périurbaines à l'ouest de Rennes (secteur Prévalaye).",
        },
        "Zone forestière (Parc / Bois des Gayeulles)": {
            "short_label": "Zone forestière",
            "category": "Forêt / Boisement",
            "lon": -1.6465,
            "lat": 48.1338,
            "buffer_m": 250,
            "color": "#2ca02c",
            "description": "Grand massif arboré urbain de Rennes (bois feuillus et prairies boisées des Gayeulles).",
        },
        "Plans d'eau (Étangs d'Apigné / Vilaine)": {
            "short_label": "Plans d'eau",
            "category": "Eau",
            "lon": -1.7418,
            "lat": 48.0938,
            "buffer_m": 150,
            "color": "#1f77b4",
            "description": "Plans d'eau ouverts en bordure de la Vilaine à l'ouest de la commune.",
        },
    },
)


def create_project_structure(verbose: bool = True) -> Dict[str, Path]:
    """Crée automatiquement toute l'arborescence du projet de manière idempotente.

    Parameters
    ----------
    verbose : bool
        Affiche chaque répertoire vérifié/créé si True.

    Returns
    -------
    dict[str, Path]
        Dictionnaire des principaux dossiers du projet.
    """
    for directory in PROJECT_DIRS:
        directory.mkdir(parents=True, exist_ok=True)
        if verbose:
            rel = directory.relative_to(PROJECT_ROOT)
            print(f"Dossier prêt : {rel}")

    return {
        "root": PROJECT_ROOT,
        "vector": VECTOR_DIR,
        "raw": RAW_DIR,
        "processed": PROCESSED_DIR,
        "geotiff": GEOTIFF_DIR,
        "figures": FIGURES_DIR,
        "stats": STATS_DIR,
    }


if __name__ == "__main__":
    create_project_structure(verbose=True)
