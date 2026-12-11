# -*- coding: utf-8 -*-
"""Téléchargement international automatisé de la zone d'étude et des bandes Landsat 8/9 Collection 2 Level-2 (STAC Planetary Computer).

Compatible France métropolitaine, Bénin, Afrique et monde entier (sans clé API) :
- France : IGN Admin Express (API Géo geo.api.gouv.fr, secours WFS IGN) + OpenStreetMap Nominatim.
- International (ex. Bénin, Sénégal, Maroc, Canada...) : OpenStreetMap Nominatim.
- Emprise personnalisée : fichier vecteur local (.gpkg, .geojson, .shp) ou boîte englobante WGS84.
- Projection métrique automatique (`target_crs="AUTO"`) :
  * `EPSG:2154` (RGF93 / Lambert-93) en France métropolitaine ;
  * Zone UTM locale WGS84 (`EPSG:326xx` / `EPSG:327xx`, ex. `EPSG:32631` pour le Bénin) partout ailleurs.
- Fenêtre saisonnière STAC adaptée au climat (été en zone tempérée, saison sèche sous les tropiques).
- Filtrage Landsat 8 & 9 (capteurs OLI / OLI-2, Tier 1 prioritaire) + téléchargement de la bande `QA_PIXEL` (CFMask).
"""

from __future__ import annotations

import json
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from scripts.config import (
    BAND_INFO,
    COMMUNE_INSEE,
    COMMUNE_NAME,
    COUNTRY_NAME,
    DEFAULT_TARGET_CRS_MODE,
    DOWNLOAD_BUFFER_M,
    LANDSAT_ADD_OFFSET,
    LANDSAT_INCLUDE_THERMAL,
    LANDSAT_PLATFORMS,
    LANDSAT_QA_ASSET,
    LANDSAT_QA_BAND,
    LANDSAT_SCALE_FACTOR,
    LANDSAT_THERMAL_ADD_OFFSET,
    LANDSAT_THERMAL_ASSET,
    LANDSAT_THERMAL_BAND,
    LANDSAT_THERMAL_SCALE_FACTOR,
    LOG_FILE,
    LOG_LEVEL,
    MAX_CLOUD_COVER,
    MIN_COVERAGE_RATIO,
    REQUIRED_BANDS,
    STAC_COLLECTION,
    STAC_URL,
    SUMMER_END_MM_DD,
    SUMMER_FALLBACK_END_MM_DD,
    SUMMER_START_MM_DD,
    TARGET_CRS,
    WGS84_CRS,
    create_project_structure,
    get_zone_paths,
    slugify_zone,
)
from scripts.logging_utils import get_logger

import geopandas as gpd
import numpy as np
import planetary_computer
import pystac_client
import rasterio
import requests
from rasterio.enums import Resampling
from rasterio.io import MemoryFile
from rasterio.merge import merge as rasterio_merge
from rasterio.vrt import WarpedVRT
from rasterio.windows import from_bounds
from shapely.geometry import box, shape
from shapely.ops import unary_union

logger = get_logger(__name__, level=LOG_LEVEL, log_file=LOG_FILE)


def _norm_text(s: str) -> str:
    """Normalise une chaîne (minuscules, sans accents ni tirets multiples)."""
    n = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode("ascii").lower()
    return " ".join(n.replace("-", " ").split())


def _is_france(country: Optional[str]) -> bool:
    """Retourne True si le pays spécifié correspond à la France."""
    if country is None:
        return True
    return _norm_text(country) in ("france", "fr", "france metropolitaine")


def _get_stac_asset_key(band: str) -> str:
    """Retourne la clé d'asset STAC Planetary Computer correspondant à une bande USGS Landsat."""
    if band == LANDSAT_QA_BAND:
        return LANDSAT_QA_ASSET
    if band == LANDSAT_THERMAL_BAND:
        return LANDSAT_THERMAL_ASSET
    info = BAND_INFO.get(band)
    if info and "stac_asset" in info:
        return str(info["stac_asset"])
    return band


def resolve_target_crs(
    gdf_wgs84: gpd.GeoDataFrame,
    target_crs: Optional[str] = "AUTO",
    country: Optional[str] = None,
) -> str:
    """Détermine automatiquement la projection métrique adaptée à la localisation de la zone d'étude.

    - Si `target_crs` est un code EPSG explicite (ex. `"EPSG:2154"`, `"EPSG:32631"`), le conserve tel quel.
    - Si `target_crs` vaut `"AUTO"` ou `None` :
      * Retourne `"EPSG:2154"` (RGF93 / Lambert-93) si la zone se situe en France métropolitaine ;
      * Calcule la zone UTM WGS84 locale (`EPSG:326xx` au nord, `EPSG:327xx` au sud) partout ailleurs
        (ex. `"EPSG:32631"` pour le Bénin, `"EPSG:32628"` pour le Sénégal, `"EPSG:32738"` pour Madagascar).
    """
    if target_crs is not None and str(target_crs).strip().upper() != "AUTO":
        return str(target_crs).strip()

    geom_union = (
        gdf_wgs84.geometry.union_all()
        if hasattr(gdf_wgs84.geometry, "union_all")
        else gdf_wgs84.geometry.unary_union
    )
    centroid = geom_union.centroid
    lon, lat = float(centroid.x), float(centroid.y)

    # France métropolitaine -> RGF93 / Lambert-93 (EPSG:2154)
    if _is_france(country) and (-5.5 <= lon <= 10.0) and (41.0 <= lat <= 51.5):
        return "EPSG:2154"

    # Reste du monde -> UTM WGS84 métrique local (ex. Bénin -> zone 31N -> EPSG:32631)
    utm_zone = max(1, min(60, int((lon + 180.0) // 6.0) + 1))
    epsg_code = (32600 + utm_zone) if lat >= 0.0 else (32700 + utm_zone)
    return f"EPSG:{epsg_code}"


def build_seasonal_windows(
    year: int,
    latitude: float,
    season_start: Optional[str] = None,
    season_end: Optional[str] = None,
) -> List[str]:
    """Construit la liste ordonnée des fenêtres temporelles STAC adaptées à la latitude/climat.

    - Si `season_start` et `season_end` (`MM-DD`) sont fournis explicitement, utilise cette fenêtre
      (y compris à cheval sur deux années civiles, ex. `"11-01"` à `"03-31"`), puis secours année complète.
    - En mode automatique :
      * Zone tempérée Nord (`lat >= 23.5°`) : été (`06-01` -> `08-31`), puis `06-01` -> `09-30`, puis année complète.
      * Zone tropicale Nord (`0° <= lat < 23.5°`, ex. Bénin) : saison sèche (`11-01` -> `03-31`), puis année complète.
      * Hémisphère Sud (`lat < 0°`) : saison sèche/hiver austral (`05-01` -> `10-31`), puis année complète.
    """
    full_year = f"{year}-01-01/{year}-12-31"
    if season_start and season_end:
        if season_start > season_end:
            primary = f"{year - 1}-{season_start}/{year}-{season_end}"
        else:
            primary = f"{year}-{season_start}/{year}-{season_end}"
        return [primary, full_year]

    if latitude >= 23.5:
        return [
            f"{year}-{SUMMER_START_MM_DD}/{year}-{SUMMER_END_MM_DD}",
            f"{year}-{SUMMER_START_MM_DD}/{year}-{SUMMER_FALLBACK_END_MM_DD}",
            full_year,
        ]
    if latitude >= 0.0:
        # Tropiques Nord (ex. Bénin / Afrique de l'Ouest) : saison sèche peu nuageuse nov. -> mars
        return [
            f"{year - 1}-11-01/{year}-03-31",
            full_year,
        ]
    # Hémisphère Sud : saison sèche australe mai -> octobre
    return [
        f"{year}-05-01/{year}-10-31",
        full_year,
    ]


def _fetch_commune_from_api_geo(
    commune_name: Optional[str] = None,
    code_insee: Optional[str] = None,
) -> Tuple[gpd.GeoDataFrame, str, str]:
    """Télécharge le contour officiel IGN Admin Express d'une commune française via l'API Géo."""
    if code_insee:
        url = (
            f"https://geo.api.gouv.fr/communes/{str(code_insee).strip()}"
            "?fields=nom,code,codeDepartement,codeRegion,population,surface,contour"
            "&format=geojson&geometry=contour"
        )
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        geojson_data = resp.json()
        features = [geojson_data] if geojson_data.get("type") == "Feature" else geojson_data.get("features", [])
        if not features:
            raise ValueError(f"Aucune commune trouvée sur geo.api.gouv.fr pour le code INSEE '{code_insee}'.")
        chosen = features[0]
    else:
        if not commune_name:
            raise ValueError("Fournissez au moins commune_name ou code_insee.")
        url = "https://geo.api.gouv.fr/communes"
        params = {
            "nom": commune_name,
            "fields": "nom,code,codeDepartement,codeRegion,population,surface,contour",
            "format": "geojson",
            "geometry": "contour",
            "boost": "population",
            "limit": 10,
        }
        resp = requests.get(url, params=params, timeout=30)
        resp.raise_for_status()
        features = resp.json().get("features", [])
        if not features:
            raise ValueError(f"Aucune commune française trouvée sur geo.api.gouv.fr pour '{commune_name}'.")

        target_norm = _norm_text(commune_name)
        exact = [f for f in features if _norm_text(f.get("properties", {}).get("nom", "")) == target_norm]
        pool = exact if exact else features
        pool.sort(key=lambda f: float(f.get("properties", {}).get("population") or 0), reverse=True)
        chosen = pool[0]

    props = chosen.get("properties", {})
    resolved_name = str(props.get("nom") or commune_name or code_insee)
    resolved_insee = str(props.get("code") or code_insee or "N/A")

    gdf = gpd.GeoDataFrame.from_features([chosen], crs=WGS84_CRS)
    gdf["source"] = "IGN Admin Express (API Géo - geo.api.gouv.fr)"
    return gdf, resolved_name, resolved_insee


def _fetch_commune_from_ign_wfs(
    commune_name: Optional[str] = None,
    code_insee: Optional[str] = None,
) -> Tuple[gpd.GeoDataFrame, str, str]:
    """Source de secours France : WFS IGN Géoplateforme (ADMINEXPRESS-COG-CARTO)."""
    url = "https://data.geopf.fr/wfs/ows"
    cql = f"insee_com='{code_insee}'" if code_insee else f"nom='{commune_name}'"
    params = {
        "service": "WFS",
        "version": "2.0.0",
        "request": "GetFeature",
        "typeName": "ADMINEXPRESS-COG-CARTO.LATEST:commune",
        "CQL_FILTER": cql,
        "outputFormat": "application/json",
    }
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    features = resp.json().get("features", [])
    if not features:
        raise ValueError(f"Aucune commune trouvée sur le WFS IGN pour {cql}.")
    props = features[0].get("properties", {})
    resolved_name = str(props.get("nom") or commune_name or code_insee)
    resolved_insee = str(props.get("insee_com") or code_insee or "N/A")
    gdf = gpd.GeoDataFrame.from_features([features[0]], crs=WGS84_CRS)
    gdf["source"] = "IGN Admin Express (WFS Géoplateforme)"
    return gdf, resolved_name, resolved_insee


def _fetch_area_from_osm(
    commune_name: str,
    country: Optional[str] = None,
) -> Tuple[gpd.GeoDataFrame, str, str]:
    """Télécharge un polygone administratif mondial via OpenStreetMap Nominatim (Bénin, Afrique, Europe, etc.)."""
    url = "https://nominatim.openstreetmap.org/search"
    if "," in commune_name or not country:
        query = commune_name
    else:
        query = f"{commune_name}, {country}"

    params = {
        "q": query,
        "format": "geojson",
        "polygon_geojson": 1,
        "limit": 8,
    }
    headers = {"User-Agent": "TP2-Teledetection-Master-Landsat/2.1"}
    resp = requests.get(url, params=params, headers=headers, timeout=30)
    resp.raise_for_status()
    features = resp.json().get("features", [])
    poly_features = [
        f for f in features if f.get("geometry", {}).get("type") in ("Polygon", "MultiPolygon")
    ]
    if not poly_features:
        raise ValueError(f"Aucun polygone administratif trouvé sur OpenStreetMap Nominatim pour '{query}'.")

    # Privilégier les limites administratives (boundary/administrative)
    admin_polys = [
        f
        for f in poly_features
        if f.get("properties", {}).get("category") == "boundary"
        or f.get("properties", {}).get("type") == "administrative"
    ]
    chosen = admin_polys[0] if admin_polys else poly_features[0]
    display_name = commune_name.split(",")[0].strip()
    osm_id = str(chosen.get("properties", {}).get("osm_id", "OSM"))

    gdf = gpd.GeoDataFrame.from_features([chosen], crs=WGS84_CRS)
    gdf["source"] = f"OpenStreetMap Nominatim ({query})"
    return gdf, display_name, f"OSM:{osm_id}"


def download_study_area_boundary(
    commune_name: Optional[str] = COMMUNE_NAME,
    country: Optional[str] = COUNTRY_NAME,
    code_insee: Optional[str] = None,
    custom_aoi_path: Optional[str | Path] = None,
    custom_aoi_layer: Optional[str] = None,
    custom_bbox_wgs84: Optional[Sequence[float]] = None,
    zone_label: Optional[str] = None,
    target_crs: Optional[str] = DEFAULT_TARGET_CRS_MODE,
    force: bool = False,
    verbose: bool = True,
) -> gpd.GeoDataFrame:
    """Charge ou télécharge toute zone d'étude (France, Bénin, international, fichier vecteur ou BBOX).

    Modes supportés :
    1. Commune / ville mondiale : `commune_name` + `country` (ex. `"Rennes"`, `"France"` ou `"Parakou"`, `"Bénin"`).
    2. Commune française par code INSEE : `code_insee` (ex. `"35238"`, `"44109"`).
    3. Fichier vecteur local : `custom_aoi_path` (`.gpkg`, `.geojson`, `.shp`).
    4. Boîte englobante WGS84 : `custom_bbox_wgs84 = [lon_min, lat_min, lon_max, lat_max]`.

    Avec `target_crs="AUTO"`, sélectionne `EPSG:2154` en France métropolitaine et la zone UTM métrique
    locale (ex. `EPSG:32631` au Bénin) partout ailleurs dans le monde.
    """
    create_project_structure(verbose=False)

    # Si l'utilisateur saisit "Cotonou, Bénin" directement dans commune_name, extraire le pays
    parsed_commune = commune_name
    parsed_country = country
    if commune_name and "," in commune_name and _is_france(country):
        parts = [p.strip() for p in commune_name.split(",", 1)]
        parsed_commune = parts[0]
        if len(parts) > 1 and parts[1]:
            parsed_country = parts[1]

    # Déterminer un libellé lisible et vérifier le cache local
    if custom_aoi_path is not None:
        aoi_file = Path(custom_aoi_path)
        label = zone_label or aoi_file.stem
    elif custom_bbox_wgs84 is not None:
        label = zone_label or "zone_bbox"
    else:
        label = zone_label or parsed_commune or str(code_insee or COMMUNE_NAME)
        if code_insee is None and _is_france(parsed_country) and _norm_text(label) == "rennes":
            code_insee = COMMUNE_INSEE

    slug = slugify_zone(label)
    # Vérifier le cache existant (avec EPSG explicite ou recherche par préfixe slug en mode AUTO)
    cached_gpkg: Optional[Path] = None
    if not force:
        if target_crs and str(target_crs).upper() != "AUTO":
            cand = get_zone_paths(label, target_crs=target_crs)["vector_gpkg"]
            if cand.exists():
                cached_gpkg = cand
        elif slug == "rennes" and _is_france(parsed_country):
            cand = get_zone_paths("Rennes", target_crs="EPSG:2154")["vector_gpkg"]
            if cand.exists():
                cached_gpkg = cand
        else:
            matches = sorted((get_zone_paths(label)["vector_gpkg"].parent).glob(f"{slug}_commune_*.gpkg"))
            if matches:
                cached_gpkg = matches[0]

    if cached_gpkg is not None and cached_gpkg.exists() and cached_gpkg.stat().st_size > 0:
        try:
            gdf_proj = gpd.read_file(cached_gpkg, layer=f"commune_{slug}")
        except Exception:
            gdf_proj = gpd.read_file(cached_gpkg)
        if target_crs and str(target_crs).upper() != "AUTO" and str(gdf_proj.crs) != target_crs:
            gdf_proj = gdf_proj.to_crs(target_crs)
        if "nom_commune" not in gdf_proj.columns:
            gdf_proj["nom_commune"] = label
        if "pays" not in gdf_proj.columns:
            gdf_proj["pays"] = parsed_country or "International"
        if "code_insee" not in gdf_proj.columns:
            gdf_proj["code_insee"] = str(code_insee or "N/A")
        if "surface_km2" not in gdf_proj.columns:
            gdf_proj["surface_km2"] = gdf_proj.geometry.area / 1e6
        if "source" not in gdf_proj.columns:
            gdf_proj["source"] = f"Cache local ({cached_gpkg.name})"
        gdf_proj["crs"] = str(gdf_proj.crs)
        gdf_proj["zone_slug"] = slug
        return gdf_proj

    # --- Mode 1 : Fichier vecteur personnalisé (.gpkg, .geojson, .shp, .kml, .zip) ---
    if custom_aoi_path is not None:
        aoi_file = Path(custom_aoi_path)
        if not aoi_file.exists():
            raise FileNotFoundError(f"Fichier de zone d'étude introuvable : {aoi_file}")
        read_kwargs = {"layer": custom_aoi_layer} if custom_aoi_layer else {}
        gdf_raw = gpd.read_file(aoi_file, **read_kwargs)
        if gdf_raw.empty:
            raise ValueError(f"Le fichier vecteur est vide : {aoi_file}")
        if gdf_raw.crs is None:
            logger.warning("CRS absent dans %s ; WGS84 (EPSG:4326) supposé par défaut.", aoi_file.name)
            gdf_raw = gdf_raw.set_crs(WGS84_CRS)
        poly_only = gdf_raw[gdf_raw.geometry.geom_type.isin(["Polygon", "MultiPolygon"])]
        if poly_only.empty:
            raise ValueError(
                f"Le fichier {aoi_file.name} doit contenir au moins un polygone (Polygon/MultiPolygon)."
            )
        geom_union = (
            poly_only.geometry.union_all()
            if hasattr(poly_only.geometry, "union_all")
            else poly_only.geometry.unary_union
        )
        gdf_wgs84 = gpd.GeoDataFrame(
            {"source": [f"Fichier utilisateur ({aoi_file.name})"]},
            geometry=[geom_union],
            crs=poly_only.crs,
        ).to_crs(WGS84_CRS)
        resolved_name = label
        resolved_insee = "CUSTOM"

    # --- Mode 2 : Boîte englobante WGS84 ---
    elif custom_bbox_wgs84 is not None:
        if len(custom_bbox_wgs84) != 4:
            raise ValueError("custom_bbox_wgs84 doit contenir exactement 4 valeurs : [lon_min, lat_min, lon_max, lat_max].")
        lon_min, lat_min, lon_max, lat_max = [float(v) for v in custom_bbox_wgs84]
        gdf_wgs84 = gpd.GeoDataFrame(
            {"source": [f"Emprise BBOX WGS84 [{lon_min:.4f}, {lat_min:.4f}, {lon_max:.4f}, {lat_max:.4f}]"]},
            geometry=[box(lon_min, lat_min, lon_max, lat_max)],
            crs=WGS84_CRS,
        )
        resolved_name = label
        resolved_insee = "BBOX"

    # --- Mode 3 : Téléchargement automatique (IGN en France, OpenStreetMap à l'international) ---
    else:
        if _is_france(parsed_country):
            sources = [
                ("IGN Admin Express (API Géo)", lambda: _fetch_commune_from_api_geo(parsed_commune, code_insee)),
                ("IGN Géoplateforme WFS", lambda: _fetch_commune_from_ign_wfs(parsed_commune, code_insee)),
                ("OpenStreetMap Nominatim", lambda: _fetch_area_from_osm(parsed_commune or str(code_insee), parsed_country)),
            ]
        else:
            sources = [
                ("OpenStreetMap Nominatim", lambda: _fetch_area_from_osm(parsed_commune or label, parsed_country)),
            ]

        gdf_wgs84 = None
        resolved_name = label
        resolved_insee = str(code_insee or "N/A")
        last_error = None

        for src_label, fetcher in sources:
            try:
                logger.info("Téléchargement des limites de %s (%s) via %s", label, parsed_country, src_label)
                if verbose:
                    print(f"Téléchargement des limites de {label} ({parsed_country}) via {src_label}...")
                gdf_wgs84, resolved_name, resolved_insee = fetcher()
                break
            except Exception as exc:
                last_error = exc
                logger.warning("Échec sur %s pour '%s' : %s", src_label, label, exc)
                if verbose:
                    print(f"Échec sur {src_label} ({exc}). Essai source suivante...")

        if gdf_wgs84 is None:
            logger.error("Impossible de télécharger les limites de '%s' : %s", label, last_error)
            raise RuntimeError(f"Impossible de télécharger les limites de '{label}' : {last_error}")

    # Nettoyage géométrique et sélection automatique du CRS métrique adapté
    gdf_wgs84["geometry"] = gdf_wgs84.geometry.buffer(0)
    resolved_crs = resolve_target_crs(gdf_wgs84, target_crs=target_crs, country=parsed_country)

    gdf_proj = gdf_wgs84.to_crs(resolved_crs)
    gdf_proj["nom_commune"] = resolved_name
    gdf_proj["pays"] = parsed_country or "International"
    gdf_proj["code_insee"] = resolved_insee
    gdf_proj["surface_km2"] = gdf_proj.geometry.area / 1e6
    gdf_proj["crs"] = str(gdf_proj.crs)
    gdf_proj["zone_slug"] = slug

    gpkg_path = get_zone_paths(label, target_crs=resolved_crs)["vector_gpkg"]
    gdf_proj.to_file(gpkg_path, layer=f"commune_{slug}", driver="GPKG")

    if verbose:
        area_km2 = gdf_proj["surface_km2"].sum()
        bounds = gdf_proj.total_bounds
        print(f"Limites sauvegardées : {gpkg_path.name} ({area_km2:.2f} km², {resolved_crs})")
        print(f"Emprise : X=[{bounds[0]:.1f}, {bounds[2]:.1f}] m, Y=[{bounds[1]:.1f}, {bounds[3]:.1f}] m")

    return gdf_proj


def _select_mosaic_items(
    items: List[Any],
    aoi_geom_wgs84: Any,
    aoi_area_deg2: float,
    required_assets: Sequence[str],
    min_cov: float = MIN_COVERAGE_RATIO,
) -> Tuple[List[Any], float]:
    """Sélectionne la meilleure scène Landsat unique (>= 99 %) ou le meilleur assemblage multi-scènes WRS-2.

    Stratégie :
    1. Si une scène unique couvre >= `min_cov` (99 %), privilégie Tier 1 (T1) puis la couverture nuageuse minimale.
    2. Sinon, cherche d'abord un passage orbital WRS-2 de **même date et même Path** (zéro couture radiométrique)
       dont l'union des scènes (Rows adjacentes) couvre >= `min_cov`.
    3. En dernier recours, construit une couverture gloutonne minimale sur la fenêtre saisonnière.
    """
    enriched = []
    for item in items:
        if not all(asset_key in item.assets for asset_key in required_assets):
            continue
        geom = shape(item.geometry)
        inter = geom.intersection(aoi_geom_wgs84)
        if inter.is_empty:
            continue
        cov = inter.area / aoi_area_deg2
        cloud = float(item.properties.get("eo:cloud_cover", 100.0))
        cloud_land = float(item.properties.get("landsat:cloud_cover_land", cloud))
        category = str(item.properties.get("landsat:collection_category", "T2"))
        tier_rank = 0 if category.upper() == "T1" else 1
        date_str = str(item.properties.get("datetime", ""))[:10]
        wrs_path = str(item.properties.get("landsat:wrs_path", "?"))
        wrs_row = str(item.properties.get("landsat:wrs_row", "?"))
        wrs_tile = f"P{wrs_path}R{wrs_row}"
        enriched.append(
            {
                "item": item,
                "geom": geom,
                "inter": inter,
                "cov": cov,
                "cloud": cloud,
                "cloud_land": cloud_land,
                "tier_rank": tier_rank,
                "date": date_str,
                "wrs_path": wrs_path,
                "wrs_row": wrs_row,
                "wrs_tile": wrs_tile,
            }
        )

    if not enriched:
        return [], 0.0

    # 1. Scène unique couvrant >= min_cov (priorité Tier 1 puis moindre couverture nuageuse)
    full_singles = [e for e in enriched if e["cov"] >= min_cov]
    if full_singles:
        full_singles.sort(key=lambda e: (e["tier_rank"], e["cloud"], e["cloud_land"]))
        best = full_singles[0]
        return [best["item"]], float(best["cov"])

    # 2. Mosaïque même date / même WRS-2 Path (prioritaire : radiométrie homogène entre Rows adjacentes)
    by_pass: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for e in enriched:
        by_pass.setdefault((e["date"], e["wrs_path"]), []).append(e)

    pass_candidates = []
    for _, group in by_pass.items():
        # Dédoublonner par scène WRS-2 (Path/Row) en gardant Tier 1 puis la moins nuageuse
        best_per_tile: Dict[str, Dict[str, Any]] = {}
        for e in group:
            tile = e["wrs_tile"]
            prev = best_per_tile.get(tile)
            if prev is None or (e["tier_rank"], e["cloud"]) < (prev["tier_rank"], prev["cloud"]):
                best_per_tile[tile] = e
        tiles = list(best_per_tile.values())
        union_geom = unary_union([e["inter"] for e in tiles])
        total_cov = union_geom.area / aoi_area_deg2
        max_tier = max(e["tier_rank"] for e in tiles)
        mean_cloud = float(np.mean([e["cloud"] for e in tiles]))
        pass_candidates.append((total_cov, max_tier, mean_cloud, tiles))

    full_passes = [c for c in pass_candidates if c[0] >= min_cov]
    if full_passes:
        full_passes.sort(key=lambda c: (c[1], c[2], len(c[3])))
        _, _, _, tiles = full_passes[0]
        tiles.sort(key=lambda e: (-e["cov"], e["tier_rank"], e["cloud"]))
        chosen: List[Dict[str, Any]] = []
        covered = None
        for e in tiles:
            if covered is None:
                chosen.append(e)
                covered = e["inter"]
            else:
                gain = e["inter"].difference(covered).area / aoi_area_deg2
                if gain > 0.0005:
                    chosen.append(e)
                    covered = covered.union(e["inter"])
            if covered.area / aoi_area_deg2 >= max(min_cov, 0.999):
                break
        return [e["item"] for e in chosen], float(covered.area / aoi_area_deg2)

    # 3. Secours glouton multi-dates (meilleure combinaison disponible sur la fenêtre)
    remaining = sorted(enriched, key=lambda e: (e["tier_rank"], -e["cov"], e["cloud"]))
    chosen_greedy: List[Dict[str, Any]] = []
    covered = None
    for _ in range(min(8, len(remaining))):
        best_e = None
        best_gain = 0.0
        for e in remaining:
            if e in chosen_greedy:
                continue
            gain = e["inter"].area / aoi_area_deg2 if covered is None else e["inter"].difference(covered).area / aoi_area_deg2
            if gain > best_gain + 1e-4 or (
                abs(gain - best_gain) <= 1e-4
                and best_e is not None
                and (e["tier_rank"], e["cloud"]) < (best_e["tier_rank"], best_e["cloud"])
            ):
                best_gain = gain
                best_e = e
        if best_e is None or best_gain < 0.005:
            break
        chosen_greedy.append(best_e)
        covered = best_e["inter"] if covered is None else covered.union(best_e["inter"])
        if covered.area / aoi_area_deg2 >= min_cov:
            break

    final_cov = float(covered.area / aoi_area_deg2) if covered is not None else 0.0
    return [e["item"] for e in chosen_greedy], final_cov


def search_best_landsat_items(
    aoi_gdf: gpd.GeoDataFrame,
    bands: Optional[List[str]] = None,
    include_qa: bool = True,
    max_cloud_cover: float = MAX_CLOUD_COVER,
    platforms: Optional[List[str]] = None,
    zone_name: Optional[str] = None,
    season_start: Optional[str] = None,
    season_end: Optional[str] = None,
    verbose: bool = True,
) -> Tuple[List[Any], Dict[str, Any]]:
    """Recherche automatiquement la meilleure scène (ou mosaïque WRS-2) Landsat 8/9 Collection 2 Level-2.

    Filtre les plateformes Landsat 8 et 9 (OLI / OLI-2, sans les artefacts SLC-off de Landsat 7),
    privilégie les produits Tier 1 (T1) et assemble automatiquement les scènes WRS-2 si nécessaire.
    """
    bands = bands or REQUIRED_BANDS
    platforms = platforms or LANDSAT_PLATFORMS
    required_assets = [_get_stac_asset_key(b) for b in bands]
    if include_qa:
        required_assets.append(LANDSAT_QA_ASSET)

    label = zone_name or (
        str(aoi_gdf["nom_commune"].iloc[0]) if "nom_commune" in aoi_gdf.columns else "Zone d'étude"
    )
    aoi_wgs84 = aoi_gdf.to_crs(WGS84_CRS)
    aoi_geom_wgs84 = (
        aoi_wgs84.geometry.union_all()
        if hasattr(aoi_wgs84.geometry, "union_all")
        else aoi_wgs84.geometry.unary_union
    )
    aoi_area_deg2 = aoi_geom_wgs84.area
    centroid_lat = float(aoi_geom_wgs84.centroid.y)

    catalog = pystac_client.Client.open(
        STAC_URL,
        modifier=planetary_computer.sign_inplace,
    )

    current_year = datetime.now(timezone.utc).year
    candidate_years = list(range(current_year, 2015, -1))

    selected_items: List[Any] = []
    selected_window = ""
    best_coverage = 0.0
    used_cloud_limit = max_cloud_cover

    cloud_tiers = sorted({float(max_cloud_cover), 20.0, 40.0})
    cloud_tiers = [c for c in cloud_tiers if c >= float(max_cloud_cover)]

    for cloud_limit in cloud_tiers:
        for min_cov in (0.999, MIN_COVERAGE_RATIO, 0.85, 0.50):
            for year in candidate_years:
                windows = build_seasonal_windows(
                    year=year,
                    latitude=centroid_lat,
                    season_start=season_start,
                    season_end=season_end,
                )
                for date_range in windows:
                    search = catalog.search(
                        collections=[STAC_COLLECTION],
                        intersects=aoi_geom_wgs84.__geo_interface__,
                        datetime=date_range,
                        query={
                            "eo:cloud_cover": {"lt": cloud_limit},
                            "platform": {"in": platforms},
                        },
                        max_items=80,
                    )
                    items = list(search.items())
                    chosen, cov = _select_mosaic_items(
                        items,
                        aoi_geom_wgs84,
                        aoi_area_deg2,
                        required_assets=required_assets,
                        min_cov=min_cov,
                    )
                    if chosen and cov >= min_cov:
                        selected_items = chosen
                        best_coverage = cov
                        selected_window = date_range
                        used_cloud_limit = cloud_limit
                        break
                if selected_items:
                    break
            if selected_items:
                break
        if selected_items:
            break

    if not selected_items:
        raise RuntimeError(
            f"Aucune scène Landsat 8/9 C2 L2 (< {cloud_tiers[-1]} % nuages) couvrant '{label}' n'a été trouvée."
        )

    primary = selected_items[0]
    props = primary.properties
    wrs_list = [
        f"{it.properties.get('landsat:wrs_path', '?')}/{it.properties.get('landsat:wrs_row', '?')}"
        for it in selected_items
    ]
    dates_list = sorted({str(it.properties.get("datetime", ""))[:10] for it in selected_items})
    mean_cloud = round(float(np.mean([float(it.properties.get("eo:cloud_cover", 0.0)) for it in selected_items])), 2)
    mean_cloud_land = round(
        float(
            np.mean(
                [
                    float(it.properties.get("landsat:cloud_cover_land", it.properties.get("eo:cloud_cover", 0.0)))
                    for it in selected_items
                ]
            )
        ),
        2,
    )
    is_mosaic = len(selected_items) > 1

    # Lire scale et offset directement depuis les métadonnées STAC (repli sur constantes USGS C2 L2)
    first_asset_key = _get_stac_asset_key(bands[0])
    raster_bands_meta = primary.assets[first_asset_key].extra_fields.get("raster:bands", [{}])
    scale_factor = float(raster_bands_meta[0].get("scale", LANDSAT_SCALE_FACTOR)) if raster_bands_meta else LANDSAT_SCALE_FACTOR
    add_offset = float(raster_bands_meta[0].get("offset", LANDSAT_ADD_OFFSET)) if raster_bands_meta else LANDSAT_ADD_OFFSET

    thermal_scale = LANDSAT_THERMAL_SCALE_FACTOR
    thermal_offset = LANDSAT_THERMAL_ADD_OFFSET
    if LANDSAT_THERMAL_ASSET in primary.assets:
        th_meta = primary.assets[LANDSAT_THERMAL_ASSET].extra_fields.get("raster:bands", [{}])
        if th_meta:
            thermal_scale = float(th_meta[0].get("scale", LANDSAT_THERMAL_SCALE_FACTOR))
            thermal_offset = float(th_meta[0].get("offset", LANDSAT_THERMAL_ADD_OFFSET))

    product_label = (
        f"MOSAIC_{len(selected_items)}SCENES_{primary.id}" if is_mosaic else primary.id
    )
    is_heterogeneous_dates = len(dates_list) > 1
    mosaic_warning = (
        f"Mosaïque multi-dates ({' / '.join(dates_list)}) assemblée en mode repli : "
        "une hétérogénéité radiométrique ou phénologique entre scènes est possible."
        if is_heterogeneous_dates
        else None
    )
    if mosaic_warning:
        logger.warning(mosaic_warning)

    metadata: Dict[str, Any] = {
        "collection": STAC_COLLECTION,
        "zone_name": label,
        "zone_slug": slugify_zone(label),
        "target_crs": str(aoi_gdf.crs),
        "product_id": product_label,
        "source_product_ids": [it.id for it in selected_items],
        "n_tiles": len(selected_items),
        "is_mosaic": is_mosaic,
        "is_heterogeneous_dates": is_heterogeneous_dates,
        "mosaic_warning": mosaic_warning,
        "datetime": props.get("datetime"),
        "date": " / ".join(dates_list),
        "cloud_cover_pct": mean_cloud,
        "cloud_cover_land_pct": mean_cloud_land,
        "platform": props.get("platform", "landsat-8"),
        "instruments": props.get("instruments", ["oli", "tirs"]),
        "wrs_path_row": " + ".join(wrs_list),
        "collection_number": str(props.get("landsat:collection_number", "02")),
        "collection_category": str(props.get("landsat:collection_category", "T1")),
        "correction_level": str(props.get("landsat:correction", "L2SP")),
        "sun_elevation": round(float(props.get("view:sun_elevation", 0.0)), 2) if props.get("view:sun_elevation") is not None else None,
        "scale_factor": scale_factor,
        "add_offset": add_offset,
        "thermal_scale_factor": thermal_scale,
        "thermal_add_offset": thermal_offset,
        "proj_epsg": props.get("proj:epsg") or props.get("proj:code"),
        "search_window": selected_window,
        "coverage_ratio": round(min(best_coverage, 1.0), 4),
        "bands": list(bands),
        "thermal_band": LANDSAT_THERMAL_BAND if LANDSAT_THERMAL_BAND in bands else None,
        "qa_band": LANDSAT_QA_BAND if include_qa else None,
    }

    if verbose:
        mode_txt = f"MOSAÏQUE ({len(selected_items)} scènes)" if is_mosaic else "SCÈNE UNIQUE"
        print("=" * 72)
        print(f"LANDSAT COLLECTION 2 LEVEL-2 ({mode_txt}) — {label.upper()}")
        print("=" * 72)
        print(f"  Identifiant produit   : {metadata['product_id']}")
        print(f"  Date d'acquisition    : {metadata['date']}")
        print(f"  Couverture nuageuse   : {metadata['cloud_cover_pct']} % (terre : {metadata['cloud_cover_land_pct']} %, seuil < {used_cloud_limit} %)")
        print(f"  Plateforme / WRS-2    : {metadata['platform']} / Path-Row {metadata['wrs_path_row']}")
        print(f"  Collection / Niveau   : C{metadata['collection_number']} {metadata['collection_category']} ({metadata['correction_level']})")
        print(f"  Calibration SR        : DN * {metadata['scale_factor']} + ({metadata['add_offset']})")
        print(f"  Couverture sur zone   : {metadata['coverage_ratio'] * 100:.2f} %")
        print(f"  Fenêtre recherchée    : {metadata['search_window']}")
        if mosaic_warning:
            print(f"  [AVERTISSEMENT]       : {mosaic_warning}")
        print("=" * 72)

    return selected_items, metadata


def _read_cog_window_to_memfile(
    asset_href: str,
    aoi_gdf: gpd.GeoDataFrame,
    buffer_m: float,
    target_crs: Optional[Any] = None,
    nodata_value: int = 0,
    resampling: Resampling = Resampling.nearest,
) -> Optional[MemoryFile]:
    """Lit uniquement la fenêtre COG intersectant la zone d'étude (+ tampon) dans un MemoryFile."""
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        with rasterio.open(asset_href) as src:
            reader = (
                WarpedVRT(
                    src,
                    crs=target_crs,
                    src_nodata=nodata_value,
                    nodata=nodata_value,
                    resampling=resampling,
                )
                if (target_crs is not None and src.crs != target_crs)
                else src
            )
            try:
                aoi_native = aoi_gdf.to_crs(reader.crs)
                minx, miny, maxx, maxy = aoi_native.total_bounds
                minx -= buffer_m
                miny -= buffer_m
                maxx += buffer_m
                maxy += buffer_m

                win = from_bounds(minx, miny, maxx, maxy, transform=reader.transform)
                win = win.round_offsets().round_lengths()
                full_window = rasterio.windows.Window(0, 0, reader.width, reader.height)
                win = win.intersection(full_window)
                if win.width <= 0 or win.height <= 0:
                    return None

                data = reader.read(1, window=win)
                if not np.any(data != nodata_value):
                    return None
                win_transform = reader.window_transform(win)
                prof = {
                    "driver": "GTiff",
                    "height": data.shape[0],
                    "width": data.shape[1],
                    "count": 1,
                    "dtype": str(data.dtype),
                    "crs": reader.crs,
                    "transform": win_transform,
                    "nodata": nodata_value,
                }
            finally:
                if reader is not src:
                    reader.close()

    mem = MemoryFile()
    with mem.open(**prof) as dst:
        dst.write(data, 1)
    return mem


def download_landsat_bands(
    aoi_gdf: gpd.GeoDataFrame,
    bands: Optional[List[str]] = None,
    include_thermal: bool = LANDSAT_INCLUDE_THERMAL,
    include_qa: bool = True,
    buffer_m: float = DOWNLOAD_BUFFER_M,
    zone_name: Optional[str] = None,
    max_cloud_cover: float = MAX_CLOUD_COVER,
    platforms: Optional[List[str]] = None,
    season_start: Optional[str] = None,
    season_end: Optional[str] = None,
    force: bool = False,
    verbose: bool = True,
) -> Tuple[Dict[str, Path], Dict[str, Any]]:
    """Télécharge les bandes Landsat 8/9 C2 L2 (6 optiques SR_B2..SR_B7 + thermique ST_B10 + QA_PIXEL)."""
    create_project_structure(verbose=False)
    gdf = aoi_gdf

    bands = list(bands or REQUIRED_BANDS)
    if include_thermal and LANDSAT_THERMAL_BAND not in bands:
        bands.append(LANDSAT_THERMAL_BAND)
    all_download_bands = list(bands) + ([LANDSAT_QA_BAND] if include_qa and LANDSAT_QA_BAND not in bands else [])

    label = zone_name or (
        str(gdf["nom_commune"].iloc[0]) if "nom_commune" in gdf.columns else COMMUNE_NAME
    )
    paths = get_zone_paths(label, target_crs=str(gdf.crs or TARGET_CRS))
    zone_raw_dir = paths["raw_dir"]
    meta_json_path = paths["stac_metadata"]
    zone_raw_dir.mkdir(parents=True, exist_ok=True)

    # Vérification du cache local (invalide automatiquement si ancienne collection ou couverture < 98 %)
    if meta_json_path.exists() and not force:
        with open(meta_json_path, "r", encoding="utf-8") as fh:
            cached_meta = json.load(fh)
        band_paths = {b: zone_raw_dir / f"{cached_meta['product_id']}_{b}.tif" for b in all_download_bands}
        cached_cov = float(cached_meta.get("coverage_ratio", 1.0))
        cached_col = cached_meta.get("collection", "")
        if cached_col == STAC_COLLECTION and cached_cov >= 0.98 and all(p.exists() for p in band_paths.values()):
            cached_meta.setdefault("zone_name", label)
            cached_meta.setdefault("zone_slug", slugify_zone(label))
            cached_meta.setdefault("target_crs", str(gdf.crs or TARGET_CRS))
            return band_paths, cached_meta

    selected_items, metadata = search_best_landsat_items(
        gdf,
        bands=bands,
        include_qa=include_qa,
        max_cloud_cover=max_cloud_cover,
        platforms=platforms,
        zone_name=label,
        season_start=season_start,
        season_end=season_end,
        verbose=verbose,
    )
    band_paths: Dict[str, Path] = {}
    out_prefix = metadata["product_id"]

    # CRS natif de référence de la première scène
    first_asset = _get_stac_asset_key(bands[0])
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        with rasterio.open(selected_items[0].assets[first_asset].href) as ref_src:
            mosaic_crs = ref_src.crs

    for band in all_download_bands:
        asset_key = _get_stac_asset_key(band)
        is_qa = band == LANDSAT_QA_BAND
        nodata_val = 1 if is_qa else 0
        out_path = zone_raw_dir / f"{out_prefix}_{band}.tif"
        memfiles: List[MemoryFile] = []
        datasets = []
        try:
            for item in selected_items:
                mf = _read_cog_window_to_memfile(
                    item.assets[asset_key].href,
                    gdf,
                    buffer_m=buffer_m,
                    target_crs=mosaic_crs,
                    nodata_value=nodata_val,
                    resampling=Resampling.nearest,
                )
                if mf is not None:
                    memfiles.append(mf)

            if not memfiles:
                raise RuntimeError(f"Aucune donnée valide lue pour la bande {band} (asset '{asset_key}').")

            datasets = [mf.open() for mf in memfiles]
            if len(datasets) == 1:
                merged = datasets[0].read()
                out_transform = datasets[0].transform
            else:
                merged, out_transform = rasterio_merge(datasets, nodata=nodata_val)

            out_profile = {
                "driver": "GTiff",
                "height": merged.shape[1],
                "width": merged.shape[2],
                "count": 1,
                "dtype": str(merged.dtype),
                "crs": datasets[0].crs,
                "transform": out_transform,
                "compress": "deflate",
                "tiled": True,
                "blockxsize": 256,
                "blockysize": 256,
                "nodata": nodata_val,
            }

            with rasterio.open(out_path, "w", **out_profile) as dst:
                dst.write(merged[0], 1)
                dst.set_band_description(1, band)

            if verbose:
                res_x = abs(out_transform.a)
                tiles_info = f", mosaïque {len(datasets)} scènes" if len(datasets) > 1 else ""
                print(
                    f"  - {band:<8} (asset '{asset_key:<8}') -> {out_path.name} "
                    f"({merged.shape[2]}x{merged.shape[1]} px, rés. {res_x:.0f} m{tiles_info})"
                )
        except Exception as exc:
            logger.error("Erreur lors du téléchargement/mosaïquage de la bande %s : %s", band, exc)
            raise RuntimeError(f"Échec du téléchargement de la bande {band} : {exc}") from exc
        finally:
            for ds in datasets:
                ds.close()
            for mf in memfiles:
                mf.close()

        band_paths[band] = out_path

    metadata["raw_files"] = {b: str(p.relative_to(paths["raw_dir"].parent.parent)) for b, p in band_paths.items()}
    with open(meta_json_path, "w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, ensure_ascii=False)

    if verbose:
        print(f"Métadonnées STAC enregistrées : {meta_json_path.name}")

    return band_paths, metadata


def download_data(
    commune_name: Optional[str] = COMMUNE_NAME,
    country: Optional[str] = COUNTRY_NAME,
    code_insee: Optional[str] = None,
    custom_aoi_path: Optional[str | Path] = None,
    custom_aoi_layer: Optional[str] = None,
    custom_bbox_wgs84: Optional[Sequence[float]] = None,
    zone_label: Optional[str] = None,
    target_crs: Optional[str] = DEFAULT_TARGET_CRS_MODE,
    buffer_m: float = DOWNLOAD_BUFFER_M,
    max_cloud_cover: float = MAX_CLOUD_COVER,
    season_start: Optional[str] = None,
    season_end: Optional[str] = None,
    force: bool = False,
    verbose: bool = True,
) -> Tuple[gpd.GeoDataFrame, Dict[str, Path], Dict[str, Any]]:
    """Point d'entrée public unifié : télécharge la zone d'étude (France, international ou vecteur local) et Landsat 8/9 C2 L2."""
    aoi_gdf = download_study_area_boundary(
        commune_name=commune_name,
        country=country,
        code_insee=code_insee,
        custom_aoi_path=custom_aoi_path,
        custom_aoi_layer=custom_aoi_layer,
        custom_bbox_wgs84=custom_bbox_wgs84,
        zone_label=zone_label,
        target_crs=target_crs,
        force=force,
        verbose=verbose,
    )
    resolved_zone = str(aoi_gdf["nom_commune"].iloc[0])
    band_paths, metadata = download_landsat_bands(
        aoi_gdf=aoi_gdf,
        zone_name=resolved_zone,
        buffer_m=buffer_m,
        max_cloud_cover=max_cloud_cover,
        season_start=season_start,
        season_end=season_end,
        force=force,
        verbose=verbose,
    )
    return aoi_gdf, band_paths, metadata


if __name__ == "__main__":
    download_data(verbose=True)
