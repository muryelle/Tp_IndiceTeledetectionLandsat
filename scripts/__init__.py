# -*- coding: utf-8 -*-
"""Package `scripts` pour le TP2 : Les indices de télédétection avec Landsat 8/9 (Collection 2 Level-2).

Configure automatiquement `PROJ_DATA`, `GDAL_DATA` et les chemins DLL Conda dès l'import,
et expose une API publique claire (`download_data`, `download_landsat_bands`, `preprocess_images`,
`preprocess_landsat_stack`, `compute_all_indices`, `compute_all_indices_chunked`, `export_all`,
`load_config`, `get_zone_paths`, `run_pipeline`).
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path


def _pkg_dir(module_name: str) -> Path | None:
    """Retourne le dossier d'un package installé sans l'importer prématurément."""
    try:
        spec = importlib.util.find_spec(module_name)
        if spec and spec.origin:
            return Path(spec.origin).resolve().parent
    except Exception:
        pass
    return None


def _bootstrap_geospatial_env() -> None:
    """Configure PROJ_DATA, PROJ_LIB, GDAL_DATA et DLLs Windows (Conda & pip) avant rasterio/pyproj.

    Évite les conflits avec des bases PROJ externes (ex. PostGIS / PostgreSQL / QGIS) aussi bien
    dans un environnement Conda (`Library/share/proj`) que dans un environnement pip/venv
    (`rasterio/proj_data`, `pyproj/proj_dir/share/proj`).
    """
    prefix = Path(sys.prefix)

    win_bin = prefix / "Library" / "bin"
    if win_bin.exists():
        win_bin_str = str(win_bin)
        if win_bin_str not in os.environ.get("PATH", ""):
            os.environ["PATH"] = win_bin_str + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(win_bin_str)
            except OSError:
                pass

    rasterio_dir = _pkg_dir("rasterio")
    pyproj_dir = _pkg_dir("pyproj")
    pyogrio_dir = _pkg_dir("pyogrio")

    proj_candidates = [
        # 1. Wheels pip (prioritaires si présents : schéma proj.db aligné sur les DLL embarquées)
        *( [rasterio_dir / "proj_data"] if rasterio_dir else [] ),
        *( [pyproj_dir / "proj_dir" / "share" / "proj"] if pyproj_dir else [] ),
        *( [pyogrio_dir / "proj_data"] if pyogrio_dir else [] ),
        # 2. Environnements Conda / Mamba
        prefix / "Library" / "share" / "proj",
        prefix / "share" / "proj",
    ]
    selected_proj: Path | None = None
    for candidate in proj_candidates:
        if (candidate / "proj.db").exists():
            selected_proj = candidate
            os.environ["PROJ_DATA"] = str(candidate)
            os.environ["PROJ_LIB"] = str(candidate)
            break

    # Si pyproj était déjà chargé (ex. plugin pytest), synchroniser aussi son répertoire interne
    if selected_proj is not None and "pyproj" in sys.modules:
        try:
            sys.modules["pyproj"].datadir.set_data_dir(str(selected_proj))
        except Exception:
            pass

    gdal_candidates = [
        *( [rasterio_dir / "gdal_data"] if rasterio_dir else [] ),
        *( [pyogrio_dir / "gdal_data"] if pyogrio_dir else [] ),
        prefix / "Library" / "share" / "gdal",
        prefix / "share" / "gdal",
    ]
    for candidate in gdal_candidates:
        if candidate.exists():
            os.environ["GDAL_DATA"] = str(candidate)
            break


_bootstrap_geospatial_env()


def __getattr__(name: str):
    """Import paresseux de l'API publique afin d'éviter les chargements lourds inutiles à l'import."""
    _exports = {
        "load_config": ("scripts.config", "load_config"),
        "get_zone_paths": ("scripts.config", "get_zone_paths"),
        "create_project_structure": ("scripts.config", "create_project_structure"),
        "download_data": ("scripts.download_data", "download_data"),
        "download_study_area_boundary": ("scripts.download_data", "download_study_area_boundary"),
        "download_landsat_bands": ("scripts.download_data", "download_landsat_bands"),
        "preprocess_images": ("scripts.preprocessing", "preprocess_images"),
        "preprocess_landsat_stack": ("scripts.preprocessing", "preprocess_landsat_stack"),
        "compute_all_indices": ("scripts.indices", "compute_all_indices"),
        "compute_all_indices_chunked": ("scripts.indices", "compute_all_indices_chunked"),
        "export_all": ("scripts.export_outputs", "export_all"),
        "run_pipeline": ("scripts.run_all", "run_pipeline"),
    }
    if name in _exports:
        mod_name, attr_name = _exports[name]
        module = __import__(mod_name, fromlist=[attr_name])
        return getattr(module, attr_name)
    raise AttributeError(f"module 'scripts' has no attribute {name!r}")


__all__ = [
    "load_config",
    "get_zone_paths",
    "create_project_structure",
    "download_data",
    "download_study_area_boundary",
    "download_landsat_bands",
    "preprocess_images",
    "preprocess_landsat_stack",
    "compute_all_indices",
    "compute_all_indices_chunked",
    "export_all",
    "run_pipeline",
]
