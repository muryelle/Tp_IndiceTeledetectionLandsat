# -*- coding: utf-8 -*-
"""Calcul des 24 indices spectraux Landsat 8/9 (18 optiques OLI + 6 thermiques/optico-thermiques TIRS).

Utilise les 6 bandes optiques Landsat 8/9 Collection 2 Level-2 en réflectance de surface [0, 1]
(SR_B2 Blue, SR_B3 Green, SR_B4 Red, SR_B5 NIR, SR_B6 SWIR1, SR_B7 SWIR2) et la bande thermique
TIRS 1 calibrée en température de surface °C (ST_B10, 10,9 µm, exclusive à Landsat vs Sentinel-2).

Note capteur : Landsat 8/9 OLI ne possède pas de bande Red Edge (contrairement à Sentinel-2 MSI),
mais embarque TIRS/TIRS-2 (ST_B10), permettant LST, UTFVI, TVDI, VSWI, EBBI et RSEI.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio.features import geometry_mask
from scipy.ndimage import uniform_filter
from shapely.geometry import Point

from scripts.config import (
    COMMUNE_NAME,
    DASK_CHUNK_SIZE,
    LOG_FILE,
    LOG_LEVEL,
    TARGET_CRS,
    TERRITORIAL_SITES,
    WGS84_CRS,
    slugify_zone,
)
from scripts.logging_utils import get_logger

logger = get_logger(__name__, level=LOG_LEVEL, log_file=LOG_FILE)

# Ordre canonique des 24 indices Landsat 8/9 (18 optiques OLI + 6 thermiques/optico-thermiques TIRS)
OPTICAL_INDICES_ORDER: List[str] = [
    "NDVI",
    "SAVI",
    "EVI",
    "GNDVI",
    "ARVI",
    "NDWI",
    "NDMI",
    "MSAVI",
    "NDBI",
    "NBR",
    "BAI",
    "SATVI",
    "MNDWI",
    "AWEI",
    "NBR2",
    "BSI",
    "IBI",
    "ALBEDO",
]

THERMAL_INDICES_ORDER: List[str] = [
    "LST",
    "UTFVI",
    "TVDI",
    "VSWI",
    "EBBI",
    "RSEI",
]

INDICES_ORDER: List[str] = OPTICAL_INDICES_ORDER + THERMAL_INDICES_ORDER

# Métadonnées scientifiques, cartographiques et pédagogiques des 24 indices (18 optiques OLI + 6 thermiques TIRS)
INDICES_METADATA: Dict[str, Dict[str, Any]] = {
    "NDVI": {
        "full_name": "Normalized Difference Vegetation Index",
        "french_name": "Indice de Végétation par Différence Normalisée",
        "authors": "Rouse et al. (1974) ; USGS Landsat",
        "type": "Végétation",
        "domain": "Biomasse végétale, couvert chlorophyllien, phénologie",
        "bands": "SR_B5 (NIR), SR_B4 (Red)",
        "formula_text": "(NIR - Red) / (NIR + Red)",
        "typical_range": "[-1 ; +1] (végétation active : 0,2 à 0,9)",
        "limits": "Saturation sur forte biomasse (LAI > 3), sensible au sol nu et aux aérosols ; mixage à 30 m",
        "cmap": "RdYlGn",
        "vmin": -0.2,
        "vmax": 0.9,
        "unit": "sans unité",
    },
    "SAVI": {
        "full_name": "Soil Adjusted Vegetation Index",
        "french_name": "Indice de Végétation Ajusté au Sol",
        "authors": "Huete (1988) ; USGS Landsat",
        "type": "Végétation / Sol",
        "domain": "Végétation clairsemée, parcelles agricoles partiellement couvertes",
        "bands": "SR_B5 (NIR), SR_B4 (Red) ; L = 0,5",
        "formula_text": "((NIR - Red) / (NIR + Red + 0.5)) * 1.5",
        "typical_range": "[-1 ; +1] (végétation : 0,15 à 0,75)",
        "limits": "Paramètre L fixe (0,5) non optimal pour tous les taux de recouvrement",
        "cmap": "YlGn",
        "vmin": -0.1,
        "vmax": 0.75,
        "unit": "sans unité",
    },
    "EVI": {
        "full_name": "Enhanced Vegetation Index",
        "french_name": "Indice de Végétation Amélioré",
        "authors": "Huete et al. (2002) ; USGS Landsat",
        "type": "Végétation",
        "domain": "Forêts denses, canopées à fort LAI, suivi écosystémique",
        "bands": "SR_B5 (NIR), SR_B4 (Red), SR_B2 (Blue)",
        "formula_text": "2.5 * ((NIR - Red) / (NIR + 6*Red - 7.5*Blue + 1))",
        "typical_range": "Plage utile [-1 ; +1] (non borné ; forêt dense : 0,5 à 0,8)",
        "limits": "Sensible à la topographie et aux surfaces très réfléchissantes/bleues (instabilité dénominateur)",
        "cmap": "YlGn",
        "vmin": -0.1,
        "vmax": 0.85,
        "unit": "sans unité",
    },
    "GNDVI": {
        "full_name": "Green Normalized Difference Vegetation Index",
        "french_name": "Indice de Végétation Vert Normalisé",
        "authors": "Gitelson et al. (1996)",
        "type": "Végétation / Chlorophylle",
        "domain": "Teneur en chlorophylle, stress azoté agricole, maturité culturale",
        "bands": "SR_B5 (NIR), SR_B3 (Green)",
        "formula_text": "(NIR - Green) / (NIR + Green)",
        "typical_range": "[-1 ; +1] (végétation saine : 0,3 à 0,85)",
        "limits": "Moins sensible aux couverts très ouverts que le NDVI ; opposé exact du NDWI de McFeeters",
        "cmap": "Greens",
        "vmin": 0.0,
        "vmax": 0.85,
        "unit": "sans unité",
    },
    "ARVI": {
        "full_name": "Atmospherically Resistant Vegetation Index",
        "french_name": "Indice de Végétation Résistant à l'Atmosphère",
        "authors": "Kaufman & Tanré (1992)",
        "type": "Végétation / Atmosphère",
        "domain": "Milieux urbains pollués, brume sèche, forte charge en aérosols",
        "bands": "SR_B5 (NIR), SR_B4 (Red), SR_B2 (Blue)",
        "formula_text": "(NIR - (2*Red - Blue)) / (NIR + (2*Red - Blue))",
        "typical_range": "Plage utile [-1 ; +1] (non borné ; végétation : 0,2 à 0,8)",
        "limits": "Sensible à la qualité de la correction atmosphérique du bleu (SR_B2 / LaSRC) et aux sols clairs",
        "cmap": "RdYlGn",
        "vmin": -0.3,
        "vmax": 0.85,
        "unit": "sans unité",
    },
    "NDWI": {
        "full_name": "Normalized Difference Water Index (McFeeters)",
        "french_name": "Indice d'Eau par Différence Normalisée",
        "authors": "McFeeters (1996)",
        "type": "Eau",
        "domain": "Détection des plans d'eau, rivières, étangs, zones inondées",
        "bands": "SR_B3 (Green), SR_B5 (NIR)",
        "formula_text": "(Green - NIR) / (Green + NIR)",
        "typical_range": "[-1 ; +1] (eau : > 0,0 à +0,6)",
        "limits": "Confusion possible avec bâti sombre/ombres (préférer MNDWI = (SR_B3-SR_B6)/(SR_B3+SR_B6) en ville) ; cours d'eau < 30 m mixés",
        "cmap": "BrBG",
        "vmin": -0.7,
        "vmax": 0.4,
        "unit": "sans unité",
    },
    "NDMI": {
        "full_name": "Normalized Difference Moisture Index",
        "french_name": "Indice d'Humidité de la Végétation",
        "authors": "Gao (1996) / Wilson & Sader (2002) ; USGS Landsat",
        "type": "Humidité / Stress hydrique",
        "domain": "Teneur en eau foliaire, sécheresse agricole et forestière",
        "bands": "SR_B5 (NIR), SR_B6 (SWIR1)",
        "formula_text": "(NIR - SWIR1) / (NIR + SWIR1)",
        "typical_range": "[-1 ; +1] (végétation hydratée : 0,2 à 0,6 ; eau/saturé : > 0,2)",
        "limits": "Valeurs positives aussi sur l'eau (croiser avec NDWI/NDVI) ; opposé exact du NDBI",
        "cmap": "RdBu",
        "vmin": -0.4,
        "vmax": 0.5,
        "unit": "sans unité",
    },
    "MSAVI": {
        "full_name": "Modified Soil Adjusted Vegetation Index (MSAVI2)",
        "french_name": "Indice de Végétation Ajusté au Sol Modifié",
        "authors": "Qi et al. (1994) ; USGS Landsat",
        "type": "Végétation / Sol",
        "domain": "Semis précoces, friches, parcelles agricoles à fort sol nu",
        "bands": "SR_B5 (NIR), SR_B4 (Red)",
        "formula_text": "(2*NIR + 1 - sqrt((2*NIR + 1)^2 - 8*(NIR - Red))) / 2",
        "typical_range": "[-1 ; +1] (végétation : 0,2 à 0,85)",
        "limits": "Formule non linéaire exigeant des réflectances SR [0, 1] ; saturation résiduelle sur forte biomasse",
        "cmap": "YlGn",
        "vmin": -0.1,
        "vmax": 0.85,
        "unit": "sans unité",
    },
    "NDBI": {
        "full_name": "Normalized Difference Built-up Index",
        "french_name": "Indice de Bâti par Différence Normalisée",
        "authors": "Zha et al. (2003)",
        "type": "Urbanisation / Bâti",
        "domain": "Cartographie de l'artificialisation, tissus urbains, zones d'activités",
        "bands": "SR_B6 (SWIR1), SR_B5 (NIR)",
        "formula_text": "(SWIR1 - NIR) / (SWIR1 + NIR)",
        "typical_range": "[-1 ; +1] (bâti / sol sec : 0,0 à +0,4)",
        "limits": "Confusion forte entre bâti et sols nus secs (parcelles moissonnées, latérite) ; NDBI = -NDMI",
        "cmap": "RdYlBu_r",
        "vmin": -0.5,
        "vmax": 0.4,
        "unit": "sans unité",
    },
    "NBR": {
        "full_name": "Normalized Burn Ratio",
        "french_name": "Ratio Normalisé de Brûlis",
        "authors": "Key & Benson (2006) ; USGS Landsat",
        "type": "Incendies / Végétation & SWIR2",
        "domain": "Cartographie des brûlis, sévérité d'incendie (dNBR), santé et structure foliaire",
        "bands": "SR_B5 (NIR), SR_B7 (SWIR2)",
        "formula_text": "(NIR - SWIR2) / (NIR + SWIR2)",
        "typical_range": "[-1 ; +1] (végétation saine : 0,4 à 0,85 ; bâti/sol nu : -0,2 à +0,2 ; brûlis : < -0,1)",
        "limits": "Confusion monodate possible entre sols nus secs et zones brûlées (utiliser dNBR pré/post-feu)",
        "cmap": "RdYlGn",
        "vmin": -0.3,
        "vmax": 0.85,
        "unit": "sans unité",
    },
    "BAI": {
        "full_name": "Burn Area Index",
        "french_name": "Indice des Zones Brûlées",
        "authors": "Chuvieco et al. (2002)",
        "type": "Incendies / Surfaces sombres",
        "domain": "Détection des surfaces incendiées et cendres/charbons post-feu",
        "bands": "SR_B4 (Red), SR_B5 (NIR)",
        "formula_text": "1 / ((0.1 - Red)^2 + (0.06 - NIR)^2)",
        "typical_range": "]0 ; +∞[ (convention TP : écrêté à 1000 pour la stabilité numérique ; sans seuil fixe)",
        "limits": "Non borné par nature (le plafonnement à 1000 est une convention du TP qui modifie la queue de distribution) ; faux positifs eau/bâti sombre",
        "cmap": "inferno",
        "vmin": 0.0,
        "vmax": 200.0,
        "unit": "sans unité",
    },
    "SATVI": {
        "full_name": "Soil-Adjusted Total Vegetation Index",
        "french_name": "Indice de Végétation Totale Ajusté au Sol",
        "authors": "Marsett et al. (2006)",
        "type": "Végétation totale / Sols & Résidus",
        "domain": "Couvert végétal vivant + sénescent (chaumes, résidus secs, prairies sèches)",
        "bands": "SR_B6 (SWIR1), SR_B4 (Red), SR_B7 (SWIR2)",
        "formula_text": "((SWIR1 - Red) / (SWIR1 + Red + 0.5)) * 1.5 - (SWIR2 / 2)",
        "typical_range": "[-1,5 ; +1,0] (sans seuil fixe ; végétation totale : 0,15 à 0,5)",
        "limits": "Sensible à l'humidité de surface et aux minéraux argileux/toitures ; calibré sur Landsat TM/OLI",
        "cmap": "viridis",
        "vmin": -0.05,
        "vmax": 0.35,
        "unit": "sans unité",
    },
    "MNDWI": {
        "full_name": "Modified Normalized Difference Water Index",
        "french_name": "Indice d'Eau Modifié (Xu)",
        "authors": "Xu (2006) — Landsat",
        "type": "Eau (urbain)",
        "domain": "Plans d'eau en milieu urbain, suppression du bruit bâti/ombres (identique à NDSI neige)",
        "bands": "SR_B3 (Green), SR_B6 (SWIR1)",
        "formula_text": "(Green - SWIR1) / (Green + SWIR1)",
        "typical_range": "[-1 ; +1] (eau libre : > 0,0 à +0,7)",
        "limits": "Formule identique au NDSI (neige) ; cours d'eau < 30 m atténués par mixage pixel",
        "cmap": "BrBG",
        "vmin": -0.6,
        "vmax": 0.5,
        "unit": "sans unité",
    },
    "AWEI": {
        "full_name": "Automated Water Extraction Index (AWEInsh)",
        "french_name": "Indice d'Extraction Automatique de l'Eau",
        "authors": "Feyisa et al. (2014) — Landsat",
        "type": "Eau (multi-bandes)",
        "domain": "Extraction robuste de l'eau libre sans seuillage manuel sensible aux sols sombres",
        "bands": "SR_B3 (Green), SR_B5 (NIR), SR_B6 (SWIR1), SR_B7 (SWIR2)",
        "formula_text": "4*(Green - SWIR1) - (0.25*NIR + 2.75*SWIR2)",
        "typical_range": "Non borné (eau libre : > 0,0 ; surfaces terrestres : < 0,0)",
        "limits": "Variante non-shadow (AWEInsh) ; les ombres topographiques très profondes requièrent AWEIsh",
        "cmap": "PuBu",
        "vmin": -1.2,
        "vmax": 0.3,
        "unit": "sans unité",
    },
    "NBR2": {
        "full_name": "Normalized Burn Ratio 2",
        "french_name": "Ratio Normalisé de Brûlis 2 (SWIR1/SWIR2)",
        "authors": "USGS Landsat C2 Spectral Index",
        "type": "Incendies / Humidité SWIR",
        "domain": "Récupération post-incendie, sensibilité à l'humidité des sols et résidus secs",
        "bands": "SR_B6 (SWIR1), SR_B7 (SWIR2)",
        "formula_text": "(SWIR1 - SWIR2) / (SWIR1 + SWIR2)",
        "typical_range": "[-1 ; +1] (végétation/sol humide : 0,2 à 0,5 ; brûlis/minéral sec : < 0,15)",
        "limits": "Moins contrasté que NBR sur brûlis frais ; utile en suivi temporel post-feu et humidité",
        "cmap": "YlGnBu",
        "vmin": 0.0,
        "vmax": 0.45,
        "unit": "sans unité",
    },
    "BSI": {
        "full_name": "Bare Soil Index",
        "french_name": "Indice de Sol Nu",
        "authors": "Rikimaru et al. (2002)",
        "type": "Sols nus / Érosion",
        "domain": "Détection des sols nus agricoles, défrichements, carrières et zones érodées",
        "bands": "SR_B2 (Blue), SR_B4 (Red), SR_B5 (NIR), SR_B6 (SWIR1)",
        "formula_text": "((SWIR1 + Red) - (NIR + Blue)) / ((SWIR1 + Red) + (NIR + Blue))",
        "typical_range": "[-1 ; +1] (sol nu / bâti sec : > 0,05 ; forêt dense : < -0,25)",
        "limits": "Confusion partielle avec le bâti minéral clair ; croiser avec IBI ou NDBI",
        "cmap": "YlOrBr",
        "vmin": -0.4,
        "vmax": 0.3,
        "unit": "sans unité",
    },
    "IBI": {
        "full_name": "Index-based Built-up Index",
        "french_name": "Indice de Bâti Composite (Xu)",
        "authors": "Xu (2008) — Landsat",
        "type": "Urbanisation / Bâti (avancé)",
        "domain": "Séparation du bâti réel et des sols nus en combinant NDBI, SAVI et MNDWI",
        "bands": "SR_B3, SR_B4, SR_B5, SR_B6",
        "formula_text": "(NDBI+1 - 0.5*(SAVI+MNDWI+2)) / (NDBI+1 + 0.5*(SAVI+MNDWI+2))",
        "typical_range": "[-1 ; +1] (tissu urbain dense : > 0,0 ; végétation/eau : < -0,1)",
        "limits": "Sensible aux sols nus très secs en saison sèche ; plus discriminant que NDBI seul",
        "cmap": "RdYlBu_r",
        "vmin": -0.30,
        "vmax": 0.25,
        "unit": "sans unité",
    },
    "ALBEDO": {
        "full_name": "Broadband Shortwave Surface Albedo",
        "french_name": "Albédo de Surface Ondes Courtes (Liang)",
        "authors": "Liang (2001) — Landsat OLI",
        "type": "Bilan radiatif / Énergie",
        "domain": "Fraction du rayonnement solaire réfléchi, bilan d'énergie et îlots de chaleur",
        "bands": "SR_B2, SR_B4, SR_B5, SR_B6, SR_B7",
        "formula_text": "0.356*B2 + 0.130*B4 + 0.373*B5 + 0.085*B6 + 0.072*B7 - 0.0018",
        "typical_range": "[0 ; 1] (eau : < 0,06 ; forêt : 0,10–0,16 ; urbain/sol clair : 0,18–0,35)",
        "limits": "Albédo directionnel ciel clair (sans correction BRDF complète)",
        "cmap": "magma",
        "vmin": 0.05,
        "vmax": 0.28,
        "unit": "sans unité",
    },
    "LST": {
        "full_name": "Land Surface Temperature (TIRS 1)",
        "french_name": "Température de Surface du Sol (°C)",
        "authors": "USGS Landsat C2 L2 (ST_B10)",
        "type": "Thermique (exclusif Landsat)",
        "domain": "Îlots de chaleur urbains (ICU), stress thermique, bilan d'énergie (impossible sur Sentinel-2)",
        "bands": "ST_B10 (TIR 1, 10,9 µm)",
        "formula_text": "DN * 0.00341802 + 149.0 - 273.15",
        "typical_range": "Variable selon saison/climat (été tempéré : 20 à 48 °C)",
        "limits": "Résolution native TIRS 100 m rééchantillonnée à 30 m ; dépend de l'heure de passage (~10h50 UTC)",
        "cmap": "RdYlBu_r",
        "vmin": None,
        "vmax": None,
        "unit": "°C",
        "thermal": True,
    },
    "UTFVI": {
        "full_name": "Urban Thermal Field Variance Index",
        "french_name": "Indice de Variance du Champ Thermique Urbain",
        "authors": "Zhang (2006) — TIRS",
        "type": "Îlot de chaleur urbain (exclusif Landsat)",
        "domain": "Intensité écologique des ICU (6 classes : <0 absent à >0,020 extrême)",
        "bands": "ST_B10 (TIR 1, en Kelvin)",
        "formula_text": "(LST_K - mean(LST_K)) / mean(LST_K)",
        "typical_range": "[-0,03 ; +0,03] (ICU fort : > 0,010 ; extrême : > 0,020)",
        "limits": "Relatif à la moyenne de la zone d'étude (sensible au contour urbain/rural choisi)",
        "cmap": "RdYlBu_r",
        "vmin": -0.020,
        "vmax": 0.025,
        "unit": "sans unité",
        "thermal": True,
    },
    "TVDI": {
        "full_name": "Temperature Vegetation Dryness Index",
        "french_name": "Indice de Sécheresse Température-Végétation",
        "authors": "Sandholt et al. (2002) — OLI+TIRS",
        "type": "Sécheresse / Humidité sol (exclusif Landsat)",
        "domain": "Humidité superficielle du sol et stress hydrique via le triangle LST–NDVI",
        "bands": "ST_B10 (TIR 1), SR_B5 (NIR), SR_B4 (Red)",
        "formula_text": "(LST - LST_min(NDVI)) / (LST_max(NDVI) - LST_min(NDVI))",
        "typical_range": "[0 ; 1] (0 = bord humide empirique ; 1 = bord sec empirique de la scène)",
        "limits": "Ajustement empirique des bords sec/humide propre à la scène (P02/P98 par classe NDVI) : non comparable en absolu entre dates/zones sans calibration commune",
        "cmap": "RdYlBu_r",
        "vmin": 0.0,
        "vmax": 1.0,
        "unit": "sans unité",
        "thermal": True,
    },
    "VSWI": {
        "full_name": "Vegetation Supply Water Index",
        "french_name": "Indice d'Approvisionnement en Eau de la Végétation",
        "authors": "Carlson et al. (1990) — OLI+TIRS",
        "type": "Stress hydrique (exclusif Landsat)",
        "domain": "Suivi du stress hydrique cultural combinant vigueur (NDVI) et température (LST)",
        "bands": "SR_B5 (NIR), SR_B4 (Red), ST_B10 (TIR 1, °C)",
        "formula_text": "NDVI / LST_C  (pour LST_C > 1 °C)",
        "typical_range": "[-0,02 ; +0,04] °C⁻¹ (végétation bien hydratée : > 0,020 ; stress/urbain : < 0,010)",
        "limits": "Non défini si LST <= 0 °C ; sensible à la température saisonnière ambiante",
        "cmap": "RdYlGn",
        "vmin": -0.010,
        "vmax": 0.032,
        "unit": "°C⁻¹",
        "thermal": True,
    },
    "EBBI": {
        "full_name": "Enhanced Built-Up and Bareness Index",
        "french_name": "Indice Amélioré de Bâti et Sol Nu (Optique + TIR)",
        "authors": "As-syakur et al. (2012) — Landsat OLI+TIRS",
        "type": "Bâti / Sol nu thermique (exclusif Landsat)",
        "domain": "Discrimination simultanée bâti / sol nu exploitant la chaleur thermique TIRS",
        "bands": "SR_B6 (SWIR1), SR_B5 (NIR), ST_B10 (TIR 1)",
        "formula_text": "(SWIR1 - NIR) / (10 * sqrt(SWIR1 + TIR_norm))",
        "typical_range": "[-0,06 ; +0,04] (bâti chaud / sol sec : > 0,0 ; végétation fraîche : < -0,015)",
        "limits": "Dépendant de l'échelle thermique normalisée et de l'heure d'acquisition solaire",
        "cmap": "RdYlBu_r",
        "vmin": -0.04,
        "vmax": 0.03,
        "unit": "sans unité",
        "thermal": True,
    },
    "RSEI": {
        "full_name": "Remote Sensing Ecological Index",
        "french_name": "Indice Écologique de Télédétection (ACP 4 axes)",
        "authors": "Xu (2013) — Landsat OLI+TIRS",
        "type": "Qualité écologique (exclusif Landsat)",
        "domain": "Synthèse par ACP locale (PC1) : Verdure (NDVI), Humidité (WET), Sécheresse (NDBSI) et Chaleur (LST)",
        "bands": "SR_B2..SR_B7 + ST_B10 (ACP locale PC1 normalisée [0, 1])",
        "formula_text": "Norm_P01_P99(PC1[NDVI, WET_TC, NDBSI, LST])",
        "typical_range": "[0 ; 1] relatif à la scène (0–0,2 : dégradé/urbain chaud ; 0,8–1,0 : excellent/forêt fraîche)",
        "limits": "ACP locale normalisée par percentiles (P01–P99) : spécifique à l'image/territoire, ne permet pas une comparaison absolue multi-dates ou multi-zones sans calibration commune",
        "cmap": "RdYlGn",
        "vmin": 0.0,
        "vmax": 1.0,
        "unit": "sans unité",
        "thermal": True,
    },
}


def _safe_divide(num: np.ndarray, den: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Division flottante sécurisée : retourne np.nan là où le dénominateur est proche de zéro."""
    result = np.full(num.shape, np.nan, dtype=np.float32)
    valid = np.isfinite(num) & np.isfinite(den) & (np.abs(den) > eps)
    result[valid] = (num[valid] / den[valid]).astype(np.float32)
    return result


def compute_ndvi(bands: Dict[str, np.ndarray]) -> np.ndarray:
    """NDVI = (NIR - Red) / (NIR + Red) -> SR_B5, SR_B4."""
    nir, red = bands["SR_B5"], bands["SR_B4"]
    return _safe_divide(nir - red, nir + red)


def compute_savi(bands: Dict[str, np.ndarray], L: float = 0.5) -> np.ndarray:
    """SAVI = ((NIR - Red) / (NIR + Red + L)) * (1 + L), L = 0.5 -> SR_B5, SR_B4."""
    nir, red = bands["SR_B5"], bands["SR_B4"]
    return _safe_divide(nir - red, nir + red + L) * np.float32(1.0 + L)


def compute_evi(bands: Dict[str, np.ndarray]) -> np.ndarray:
    """EVI = 2.5 * ((NIR - Red) / (NIR + 6*Red - 7.5*Blue + 1)) -> SR_B5, SR_B4, SR_B2."""
    nir, red, blue = bands["SR_B5"], bands["SR_B4"], bands["SR_B2"]
    denom = nir + 6.0 * red - 7.5 * blue + 1.0
    evi = np.float32(2.5) * _safe_divide(nir - red, denom)
    # Écrêtage léger uniquement des valeurs non physiques extrêmes liées à denom ~ 0
    return np.where(np.isfinite(evi), np.clip(evi, -1.5, 1.5), np.nan).astype(np.float32)


def compute_gndvi(bands: Dict[str, np.ndarray]) -> np.ndarray:
    """GNDVI = (NIR - Green) / (NIR + Green) -> SR_B5, SR_B3."""
    nir, green = bands["SR_B5"], bands["SR_B3"]
    return _safe_divide(nir - green, nir + green)


def compute_arvi(bands: Dict[str, np.ndarray]) -> np.ndarray:
    """ARVI = (NIR - (2*Red - Blue)) / (NIR + (2*Red - Blue)) -> SR_B5, SR_B4, SR_B2."""
    nir, red, blue = bands["SR_B5"], bands["SR_B4"], bands["SR_B2"]
    rb = 2.0 * red - blue
    arvi = _safe_divide(nir - rb, nir + rb)
    return np.where(np.isfinite(arvi), np.clip(arvi, -1.5, 1.5), np.nan).astype(np.float32)


def compute_ndwi(bands: Dict[str, np.ndarray]) -> np.ndarray:
    """NDWI (McFeeters, 1996) = (Green - NIR) / (Green + NIR) -> SR_B3, SR_B5."""
    green, nir = bands["SR_B3"], bands["SR_B5"]
    return _safe_divide(green - nir, green + nir)


def compute_ndmi(bands: Dict[str, np.ndarray]) -> np.ndarray:
    """NDMI = (NIR - SWIR1) / (NIR + SWIR1) -> SR_B5, SR_B6."""
    nir, swir1 = bands["SR_B5"], bands["SR_B6"]
    return _safe_divide(nir - swir1, nir + swir1)


def compute_msavi(bands: Dict[str, np.ndarray]) -> np.ndarray:
    """MSAVI = (2*NIR + 1 - sqrt((2*NIR + 1)^2 - 8*(NIR - Red))) / 2 -> SR_B5, SR_B4."""
    nir, red = bands["SR_B5"], bands["SR_B4"]
    valid = np.isfinite(nir) & np.isfinite(red)
    result = np.full(nir.shape, np.nan, dtype=np.float32)
    term = 2.0 * nir[valid] + 1.0
    radicand = np.maximum(term**2 - 8.0 * (nir[valid] - red[valid]), 0.0)
    result[valid] = ((term - np.sqrt(radicand)) / 2.0).astype(np.float32)
    return result


def compute_ndbi(bands: Dict[str, np.ndarray]) -> np.ndarray:
    """NDBI = (SWIR1 - NIR) / (SWIR1 + NIR) -> SR_B6, SR_B5."""
    swir1, nir = bands["SR_B6"], bands["SR_B5"]
    return _safe_divide(swir1 - nir, swir1 + nir)


def compute_nbr(bands: Dict[str, np.ndarray]) -> np.ndarray:
    """NBR = (NIR - SWIR2) / (NIR + SWIR2) -> SR_B5, SR_B7 (Key & Benson, 2006 / USGS Landsat)."""
    nir, swir2 = bands["SR_B5"], bands["SR_B7"]
    return _safe_divide(nir - swir2, nir + swir2)


def compute_bai(bands: Dict[str, np.ndarray], cap: Optional[float] = 1000.0) -> np.ndarray:
    """BAI = 1 / ((0.1 - Red)^2 + (0.06 - NIR)^2) -> SR_B4, SR_B5.

    Convention du TP : par défaut, les valeurs extrêmes sont plafonnées à `cap=1000.0` pour éviter
    des divergences numériques lorsque (Red, NIR) ≈ (0.10, 0.06) et préserver la lisibilité cartographique.
    Ce plafonnement n'est pas une borne naturelle du BAI (théoriquement dans ]0, +∞[) et modifie la queue
    de distribution ; passer `cap=None` pour conserver les valeurs brutes non écrêtées.
    """
    red, nir = bands["SR_B4"], bands["SR_B5"]
    denom = (0.1 - red) ** 2 + (0.06 - nir) ** 2
    bai = _safe_divide(np.ones_like(red, dtype=np.float32), denom, eps=1e-7)
    if cap is not None:
        return np.where(np.isfinite(bai), np.clip(bai, 0.0, float(cap)), np.nan).astype(np.float32)
    return np.where(np.isfinite(bai), bai, np.nan).astype(np.float32)


def compute_satvi(bands: Dict[str, np.ndarray]) -> np.ndarray:
    """SATVI = ((SWIR1 - Red) / (SWIR1 + Red + 0.5)) * 1.5 - (SWIR2 / 2) -> SR_B6, SR_B4, SR_B7."""
    swir1, red, swir2 = bands["SR_B6"], bands["SR_B4"], bands["SR_B7"]
    term1 = _safe_divide(swir1 - red, swir1 + red + 0.5) * np.float32(1.5)
    return (term1 - (swir2 / np.float32(2.0))).astype(np.float32)


def compute_mndwi(bands: Dict[str, np.ndarray]) -> np.ndarray:
    """MNDWI (Xu, 2006) = (Green - SWIR1) / (Green + SWIR1) -> SR_B3, SR_B6."""
    green, swir1 = bands["SR_B3"], bands["SR_B6"]
    return _safe_divide(green - swir1, green + swir1)


def compute_awei(bands: Dict[str, np.ndarray]) -> np.ndarray:
    """AWEInsh (Feyisa et al., 2014) = 4*(Green - SWIR1) - (0.25*NIR + 2.75*SWIR2)."""
    green, nir, swir1, swir2 = bands["SR_B3"], bands["SR_B5"], bands["SR_B6"], bands["SR_B7"]
    res = 4.0 * (green - swir1) - (0.25 * nir + 2.75 * swir2)
    return np.where(np.isfinite(res), res, np.nan).astype(np.float32)


def compute_nbr2(bands: Dict[str, np.ndarray]) -> np.ndarray:
    """NBR2 (USGS Landsat) = (SWIR1 - SWIR2) / (SWIR1 + SWIR2) -> SR_B6, SR_B7."""
    swir1, swir2 = bands["SR_B6"], bands["SR_B7"]
    return _safe_divide(swir1 - swir2, swir1 + swir2)


def compute_bsi(bands: Dict[str, np.ndarray]) -> np.ndarray:
    """BSI (Rikimaru et al., 2002) = ((SWIR1 + Red) - (NIR + Blue)) / ((SWIR1 + Red) + (NIR + Blue))."""
    blue, red, nir, swir1 = bands["SR_B2"], bands["SR_B4"], bands["SR_B5"], bands["SR_B6"]
    return _safe_divide((swir1 + red) - (nir + blue), (swir1 + red) + (nir + blue))


def compute_ibi(bands: Dict[str, np.ndarray]) -> np.ndarray:
    """IBI (Xu, 2008) combinant NDBI, SAVI et MNDWI décalés positivement (+1) dans [-1, +1]."""
    ndbi_p = compute_ndbi(bands) + np.float32(1.0)
    savi_p = compute_savi(bands) + np.float32(1.0)
    mndwi_p = compute_mndwi(bands) + np.float32(1.0)
    half_sm = np.float32(0.5) * (savi_p + mndwi_p)
    return _safe_divide(ndbi_p - half_sm, ndbi_p + half_sm)


def compute_albedo(bands: Dict[str, np.ndarray]) -> np.ndarray:
    """Albédo ondes courtes (Liang, 2001 — Landsat OLI)."""
    alb = (
        0.356 * bands["SR_B2"]
        + 0.130 * bands["SR_B4"]
        + 0.373 * bands["SR_B5"]
        + 0.085 * bands["SR_B6"]
        + 0.072 * bands["SR_B7"]
        - 0.0018
    )
    return np.where(np.isfinite(alb), np.clip(alb, 0.0, 1.0), np.nan).astype(np.float32)


def compute_lst(bands: Dict[str, np.ndarray]) -> np.ndarray:
    """LST (°C) directement issue de la bande thermique calibrée ST_B10 (USGS C2 L2)."""
    if "ST_B10" not in bands:
        raise KeyError("La bande thermique 'ST_B10' est absente pour calculer LST.")
    return bands["ST_B10"].astype(np.float32)


def compute_utfvi(bands: Dict[str, np.ndarray]) -> np.ndarray:
    """UTFVI (Zhang, 2006) = (LST_K - mean(LST_K)) / mean(LST_K) — échelle écologique ICU."""
    lst_k = compute_lst(bands) + np.float32(273.15)
    valid = np.isfinite(lst_k)
    if not np.any(valid):
        return np.full_like(lst_k, np.nan, dtype=np.float32)
    t_mean = float(np.mean(lst_k[valid]))
    res = np.full_like(lst_k, np.nan, dtype=np.float32)
    res[valid] = ((lst_k[valid] - t_mean) / max(t_mean, 1e-6)).astype(np.float32)
    return res


def compute_tvdi(bands: Dict[str, np.ndarray], n_bins: int = 25) -> np.ndarray:
    """TVDI (Sandholt et al., 2002) via ajustement des bords sec/humide dans l'espace triangle LST–NDVI."""
    ndvi = compute_ndvi(bands)
    lst = compute_lst(bands)
    valid = np.isfinite(ndvi) & np.isfinite(lst)
    res = np.full_like(lst, np.nan, dtype=np.float32)
    land = valid & (ndvi > 0.05)
    if land.sum() < 100:
        land = valid
    if land.sum() < 20:
        return res

    nd_v = ndvi[land]
    ls_v = lst[land]
    lo_n, hi_n = float(np.percentile(nd_v, 2)), float(np.percentile(nd_v, 98))
    edges = np.linspace(lo_n, hi_n, n_bins + 1)

    bx, dry_y, wet_y = [], [], []
    for i in range(n_bins):
        m = (nd_v >= edges[i]) & (nd_v < edges[i + 1])
        if m.sum() >= 15:
            bx.append(0.5 * (edges[i] + edges[i + 1]))
            dry_y.append(float(np.percentile(ls_v[m], 98)))
            wet_y.append(float(np.percentile(ls_v[m], 2)))

    if len(bx) >= 3:
        b_dry, a_dry = np.polyfit(bx, dry_y, 1)
        b_wet, a_wet = np.polyfit(bx, wet_y, 1)
        # Contrainte physique : le bord sec décroît avec le NDVI (refroidissement évapotranspiratif)
        if b_dry > 0.0:
            b_dry = 0.0
            a_dry = float(np.percentile(ls_v, 98))
        ts_max = a_dry + b_dry * ndvi
        ts_min = a_wet + b_wet * ndvi
    else:
        ts_max = np.full_like(lst, float(np.percentile(ls_v, 98)), dtype=np.float32)
        ts_min = np.full_like(lst, float(np.percentile(ls_v, 2)), dtype=np.float32)

    denom = np.maximum(ts_max - ts_min, 0.5)
    tvdi = np.clip((lst - ts_min) / denom, 0.0, 1.0)
    res[valid] = tvdi[valid].astype(np.float32)
    return res


def compute_vswi(bands: Dict[str, np.ndarray]) -> np.ndarray:
    """VSWI (Carlson et al., 1990) = NDVI / LST_C (pour LST_C > 1 °C)."""
    ndvi = compute_ndvi(bands)
    lst = compute_lst(bands)
    res = np.full_like(lst, np.nan, dtype=np.float32)
    valid = np.isfinite(ndvi) & np.isfinite(lst) & (lst > 1.0)
    res[valid] = (ndvi[valid] / lst[valid]).astype(np.float32)
    return res


def compute_ebbi(bands: Dict[str, np.ndarray]) -> np.ndarray:
    """EBBI (As-syakur et al., 2012) = (SWIR1 - NIR) / (10 * sqrt(SWIR1 + TIR_norm))."""
    swir1, nir = bands["SR_B6"], bands["SR_B5"]
    lst_k = compute_lst(bands) + np.float32(273.15)
    tir_norm = np.clip((lst_k - np.float32(270.0)) / np.float32(60.0), 0.01, 1.0)
    denom = np.float32(10.0) * np.sqrt(np.maximum(swir1 + tir_norm, 1e-4))
    return _safe_divide(swir1 - nir, denom)


def compute_rsei(bands: Dict[str, np.ndarray]) -> np.ndarray:
    """RSEI (Xu, 2013) : PC1 normalisée [0, 1] sur Verdure (NDVI), Humidité (WET), Sécheresse (NDBSI), Chaleur (LST)."""
    ndvi = compute_ndvi(bands)
    # Tasseled Cap Wetness pour Landsat 8 OLI (Baig et al., 2014)
    wet = (
        0.1511 * bands["SR_B2"]
        + 0.1973 * bands["SR_B3"]
        + 0.3283 * bands["SR_B4"]
        + 0.3407 * bands["SR_B5"]
        - 0.7117 * bands["SR_B6"]
        - 0.4559 * bands["SR_B7"]
    ).astype(np.float32)
    ndbsi = np.float32(0.5) * (compute_bsi(bands) + compute_ibi(bands))
    lst = compute_lst(bands)

    valid = np.isfinite(ndvi) & np.isfinite(wet) & np.isfinite(ndbsi) & np.isfinite(lst)
    res = np.full_like(ndvi, np.nan, dtype=np.float32)
    if valid.sum() < 20:
        return res

    def _norm01(arr_1d: np.ndarray) -> np.ndarray:
        lo, hi = float(np.percentile(arr_1d, 1)), float(np.percentile(arr_1d, 99))
        return np.clip((arr_1d - lo) / max(hi - lo, 1e-6), 0.0, 1.0).astype(np.float64)

    X = np.column_stack([
        _norm01(ndvi[valid]),
        _norm01(wet[valid]),
        _norm01(ndbsi[valid]),
        _norm01(lst[valid]),
    ])
    X_centered = X - X.mean(axis=0, keepdims=True)
    cov = np.cov(X_centered, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    pc1_vec = eigvecs[:, -1]
    # Orienter PC1 positivement avec la qualité écologique (NDVI + WET positifs, NDBSI + LST négatifs)
    if (pc1_vec[0] + pc1_vec[1] - pc1_vec[2] - pc1_vec[3]) < 0.0:
        pc1_vec = -pc1_vec
    pc1 = X_centered @ pc1_vec
    rsei_vals = _norm01(pc1)
    res[valid] = rsei_vals.astype(np.float32)
    return res


INDEX_FUNCTIONS = {
    "NDVI": compute_ndvi,
    "SAVI": compute_savi,
    "EVI": compute_evi,
    "GNDVI": compute_gndvi,
    "ARVI": compute_arvi,
    "NDWI": compute_ndwi,
    "NDMI": compute_ndmi,
    "MSAVI": compute_msavi,
    "NDBI": compute_ndbi,
    "NBR": compute_nbr,
    "BAI": compute_bai,
    "SATVI": compute_satvi,
    "MNDWI": compute_mndwi,
    "AWEI": compute_awei,
    "NBR2": compute_nbr2,
    "BSI": compute_bsi,
    "IBI": compute_ibi,
    "ALBEDO": compute_albedo,
    "LST": compute_lst,
    "UTFVI": compute_utfvi,
    "TVDI": compute_tvdi,
    "VSWI": compute_vswi,
    "EBBI": compute_ebbi,
    "RSEI": compute_rsei,
}


def get_available_indices_order(bands: Optional[Dict[str, np.ndarray]] = None) -> List[str]:
    """Retourne les indices calculables selon la présence ou non de la bande thermique ST_B10."""
    if bands is not None and "ST_B10" not in bands:
        return list(OPTICAL_INDICES_ORDER)
    return list(INDICES_ORDER)


def compute_all_indices(bands: Dict[str, np.ndarray], verbose: bool = True) -> Dict[str, np.ndarray]:
    """Calcule tous les indices spectraux Landsat 8/9 disponibles (jusqu'à 24 : 18 optiques + 6 thermiques)."""
    indices: Dict[str, np.ndarray] = {}
    order = get_available_indices_order(bands)
    for name in order:
        arr = INDEX_FUNCTIONS[name](bands)
        indices[name] = arr
        if verbose:
            valid = arr[np.isfinite(arr)]
            if valid.size == 0:
                print(f"  - {name:<6} | [AUCUN PIXEL VALIDE]")
            else:
                print(
                    f"  - {name:<6} | médiane={np.median(valid):7.3f} | "
                    f"moyenne={np.mean(valid):7.3f} | P05={np.percentile(valid, 5):7.3f} | "
                    f"P95={np.percentile(valid, 95):7.3f}"
                )
    return indices


def compute_all_indices_chunked(
    bands: Dict[str, np.ndarray],
    chunk_size: int = DASK_CHUNK_SIZE,
    verbose: bool = False,
) -> Dict[str, np.ndarray]:
    """Calcule l'ensemble des 24 indices (18 optiques + 6 thermiques ST_B10) par blocs Dask/xarray.

    Toutes les expressions élémentaires (18 optiques + LST, UTFVI, VSWI, EBBI) ainsi que les projections
    linéaires de TVDI (bords sec/humide par histogrammes/réductions) et RSEI (normalisation + matrice de
    covariance 4x4 calculée par blocs Dask) sont évaluées de façon paresseuse sur des tuiles
    `(chunk_size, chunk_size)`. Si `dask` ou `xarray` est indisponible, bascule sur `compute_all_indices`.
    """
    try:
        import dask.array as da
        import xarray as xr
    except ImportError:  # pragma: no cover
        logger.warning("dask/xarray indisponible ; repli sur le calcul NumPy standard.")
        return compute_all_indices(bands, verbose=verbose)

    ds = xr.Dataset(
        {
            bname: (("y", "x"), da.from_array(arr.astype(np.float32), chunks=(chunk_size, chunk_size)))
            for bname, arr in bands.items()
        }
    )

    def _safe_div_da(num: xr.DataArray, den: xr.DataArray, eps: float = 1e-6) -> xr.DataArray:
        return xr.where(np.isfinite(num) & np.isfinite(den) & (np.abs(den) > eps), num / den, np.nan).astype("float32")

    def _approx_quantiles_da(da_arr: da.Array, qs: List[float]) -> Optional[List[float]]:
        """Calcule des quantiles par blocs via Dask (avec repli exact si tableau vide/petit)."""
        flat = da_arr.ravel()
        valid_mask = ~da.isnan(flat)
        n_valid = int(valid_mask.sum().compute())
        if n_valid == 0:
            return None
        # Échantillonnage borné si gigantesque ou calcul direct par blocs Dask
        vals_dask = flat[valid_mask]
        vals_dask.compute_chunk_sizes()
        if n_valid <= 200_000:
            arr_np = np.asarray(vals_dask.compute(), dtype=np.float64)
            return [float(np.percentile(arr_np, q * 100.0)) for q in qs]
        return [float(v) for v in da.percentile(vals_dask, [q * 100.0 for q in qs]).compute()]

    b2, b3, b4, b5, b6, b7 = (
        ds["SR_B2"], ds["SR_B3"], ds["SR_B4"], ds["SR_B5"], ds["SR_B6"], ds["SR_B7"]
    )
    rb = 2.0 * b4 - b2
    msavi_term = 2.0 * b5 + 1.0
    msavi_raw = msavi_term**2 - 8.0 * (b5 - b4)
    msavi_rad = xr.where(np.isfinite(msavi_raw), xr.where(msavi_raw > 0.0, msavi_raw, 0.0), np.nan)

    ndvi_da = _safe_div_da(b5 - b4, b5 + b4)
    savi_da = (_safe_div_da(b5 - b4, b5 + b4 + 0.5) * 1.5).astype("float32")
    ndbi_da = _safe_div_da(b6 - b5, b6 + b5)
    mndwi_da = _safe_div_da(b3 - b6, b3 + b6)
    bsi_da = _safe_div_da((b6 + b4) - (b5 + b2), (b6 + b4) + (b5 + b2))
    half_sm = 0.5 * ((savi_da + 1.0) + (mndwi_da + 1.0))
    ibi_da = _safe_div_da((ndbi_da + 1.0) - half_sm, (ndbi_da + 1.0) + half_sm)
    albedo_raw = 0.356 * b2 + 0.130 * b4 + 0.373 * b5 + 0.085 * b6 + 0.072 * b7 - 0.0018
    albedo_da = xr.where(np.isfinite(albedo_raw), albedo_raw.clip(0.0, 1.0), np.nan).astype("float32")

    lazy_vars: Dict[str, xr.DataArray] = {
        "NDVI": ndvi_da,
        "SAVI": savi_da,
        "EVI": (2.5 * _safe_div_da(b5 - b4, b5 + 6.0 * b4 - 7.5 * b2 + 1.0)).clip(-1.5, 1.5).astype("float32"),
        "GNDVI": _safe_div_da(b5 - b3, b5 + b3),
        "ARVI": _safe_div_da(b5 - rb, b5 + rb).clip(-1.5, 1.5).astype("float32"),
        "NDWI": _safe_div_da(b3 - b5, b3 + b5),
        "NDMI": _safe_div_da(b5 - b6, b5 + b6),
        "MSAVI": ((msavi_term - np.sqrt(msavi_rad)) / 2.0).astype("float32"),
        "NDBI": ndbi_da,
        "NBR": _safe_div_da(b5 - b7, b5 + b7),
        "BAI": _safe_div_da(
            xr.ones_like(b4), (0.1 - b4) ** 2 + (0.06 - b5) ** 2, eps=1e-7
        ).clip(0.0, 1000.0).astype("float32"),
        "SATVI": (_safe_div_da(b6 - b4, b6 + b4 + 0.5) * 1.5 - (b7 / 2.0)).astype("float32"),
        "MNDWI": mndwi_da,
        "AWEI": (4.0 * (b3 - b6) - (0.25 * b5 + 2.75 * b7)).astype("float32"),
        "NBR2": _safe_div_da(b6 - b7, b6 + b7),
        "BSI": bsi_da,
        "IBI": ibi_da,
        "ALBEDO": albedo_da,
    }

    if "ST_B10" in ds:
        lst_da = ds["ST_B10"].astype("float32")
        lst_k_da = lst_da + 273.15
        t_mean_k = float(da.nanmean(lst_k_da.data).compute()) if int((~da.isnan(lst_k_da.data)).sum().compute()) > 0 else np.nan
        utfvi_da = (
            xr.where(np.isfinite(lst_k_da) & np.isfinite(t_mean_k), (lst_k_da - t_mean_k) / max(abs(t_mean_k), 1e-6), np.nan).astype("float32")
        )
        vswi_da = xr.where(np.isfinite(ndvi_da) & np.isfinite(lst_da) & (lst_da > 1.0), ndvi_da / lst_da, np.nan).astype("float32")
        tir_norm_da = ((lst_k_da - 270.0) / 60.0).clip(0.01, 1.0)
        ebbi_denom = 10.0 * np.sqrt(xr.where(b6 + tir_norm_da > 1e-4, b6 + tir_norm_da, 1e-4))
        ebbi_da = _safe_div_da(b6 - b5, ebbi_denom)

        # TVDI par blocs Dask : estimation des bords sec/humide par tranches NDVI
        valid_tv = np.isfinite(ndvi_da) & np.isfinite(lst_da)
        land_tv = valid_tv & (ndvi_da > 0.05)
        n_land = int(land_tv.data.sum().compute())
        use_mask = land_tv if n_land >= 100 else valid_tv
        n_use = int(use_mask.data.sum().compute())
        if n_use < 20:
            tvdi_da = xr.full_like(lst_da, np.nan, dtype="float32")
        else:
            nd_masked = xr.where(use_mask, ndvi_da, np.nan).data
            ls_masked = xr.where(use_mask, lst_da, np.nan).data
            q_nd = _approx_quantiles_da(nd_masked, [0.02, 0.98])
            q_ls = _approx_quantiles_da(ls_masked, [0.02, 0.98])
            edges = np.linspace(q_nd[0], q_nd[1], 26)
            bx, dry_y, wet_y = [], [], []
            for bi in range(25):
                bin_m = use_mask & (ndvi_da >= edges[bi]) & (ndvi_da < edges[bi + 1])
                cnt = int(bin_m.data.sum().compute())
                if cnt >= 15:
                    qs_bin = _approx_quantiles_da(xr.where(bin_m, lst_da, np.nan).data, [0.02, 0.98])
                    if qs_bin is not None:
                        bx.append(0.5 * (edges[bi] + edges[bi + 1]))
                        wet_y.append(qs_bin[0])
                        dry_y.append(qs_bin[1])
            if len(bx) >= 3:
                b_dry, a_dry = np.polyfit(bx, dry_y, 1)
                b_wet, a_wet = np.polyfit(bx, wet_y, 1)
                if b_dry > 0.0:
                    b_dry, a_dry = 0.0, q_ls[1]
                ts_max_da = a_dry + b_dry * ndvi_da
                ts_min_da = a_wet + b_wet * ndvi_da
            else:
                ts_max_da = xr.full_like(lst_da, q_ls[1], dtype="float32")
                ts_min_da = xr.full_like(lst_da, q_ls[0], dtype="float32")
            tv_denom = xr.where((ts_max_da - ts_min_da) > 0.5, ts_max_da - ts_min_da, 0.5)
            tvdi_da = xr.where(valid_tv, ((lst_da - ts_min_da) / tv_denom).clip(0.0, 1.0), np.nan).astype("float32")

        # RSEI par blocs Dask : normalisation [0,1] + matrice de covariance 4x4 par blocs
        wet_da = (
            0.1511 * b2 + 0.1973 * b3 + 0.3283 * b4 + 0.3407 * b5 - 0.7117 * b6 - 0.4559 * b7
        ).astype("float32")
        ndbsi_da = (0.5 * (bsi_da + ibi_da)).astype("float32")
        valid_rsei = np.isfinite(ndvi_da) & np.isfinite(wet_da) & np.isfinite(ndbsi_da) & np.isfinite(lst_da)
        n_rsei = int(valid_rsei.data.sum().compute())
        if n_rsei < 20:
            rsei_da = xr.full_like(ndvi_da, np.nan, dtype="float32")
        else:
            comp_raw = [ndvi_da, wet_da, ndbsi_da, lst_da]
            comp_norm = []
            for c_da in comp_raw:
                qs_c = _approx_quantiles_da(xr.where(valid_rsei, c_da, np.nan).data, [0.01, 0.99])
                lo_c, hi_c = qs_c[0], qs_c[1]
                cn = xr.where(valid_rsei, ((c_da - lo_c) / max(hi_c - lo_c, 1e-6)).clip(0.0, 1.0), np.nan).astype("float64")
                comp_norm.append(cn)
            means = [float(da.nanmean(c.data).compute()) for c in comp_norm]
            centered = [c - m for c, m in zip(comp_norm, means)]
            cov = np.zeros((4, 4), dtype=np.float64)
            for i_c in range(4):
                for j_c in range(i_c, 4):
                    val_ij = float(da.nansum((centered[i_c] * centered[j_c]).data).compute()) / max(n_rsei - 1, 1)
                    cov[i_c, j_c] = val_ij
                    cov[j_c, i_c] = val_ij
            _, eigvecs = np.linalg.eigh(cov)
            pc1_vec = eigvecs[:, -1]
            if (pc1_vec[0] + pc1_vec[1] - pc1_vec[2] - pc1_vec[3]) < 0.0:
                pc1_vec = -pc1_vec
            pc1_da = sum(centered[k] * float(pc1_vec[k]) for k in range(4))
            qs_p = _approx_quantiles_da(xr.where(valid_rsei, pc1_da, np.nan).data, [0.01, 0.99])
            rsei_da = xr.where(
                valid_rsei, ((pc1_da - qs_p[0]) / max(qs_p[1] - qs_p[0], 1e-6)).clip(0.0, 1.0), np.nan
            ).astype("float32")

        lazy_vars.update({
            "LST": lst_da,
            "UTFVI": utfvi_da,
            "TVDI": tvdi_da,
            "VSWI": vswi_da,
            "EBBI": ebbi_da,
            "RSEI": rsei_da,
        })

    lazy_indices = xr.Dataset(lazy_vars)
    computed = lazy_indices.compute()
    result: Dict[str, np.ndarray] = {}
    order = get_available_indices_order(bands)
    for name in order:
        arr = np.asarray(computed[name].values, dtype=np.float32)
        result[name] = arr
        if verbose:
            valid = arr[np.isfinite(arr)]
            if valid.size == 0:
                print(f"  - {name:<6} (Dask) | [AUCUN PIXEL VALIDE]")
            else:
                print(
                    f"  - {name:<6} (Dask) | médiane={np.median(valid):7.3f} | "
                    f"moyenne={np.mean(valid):7.3f} | P05={np.percentile(valid, 5):7.3f} | "
                    f"P95={np.percentile(valid, 95):7.3f}"
                )
    return result


def compute_indices_statistics(
    indices: Dict[str, np.ndarray],
    raise_on_empty: bool = False,
) -> pd.DataFrame:
    """Calcule les statistiques descriptives complètes pour chaque indice calculé sur la zone d'étude.

    Gère explicitement les matrices entièrement invalides (`valid.size == 0`) : retourne des statistiques
    `NaN` avec `Pixels_valides = 0` (et journalise un avertissement), ou lève `ValueError` si `raise_on_empty=True`.
    """
    rows = []
    for name in [n for n in INDICES_ORDER if n in indices]:
        arr = indices[name]
        valid = arr[np.isfinite(arr)]
        meta = INDICES_METADATA[name]
        if valid.size == 0:
            msg = f"Indice {name} sans aucun pixel valide (zone entièrement masquée ou dénominateur nul)."
            if raise_on_empty:
                raise ValueError(msg)
            logger.warning(msg)
            stats_vals = dict(Min=np.nan, P05=np.nan, P25=np.nan, Mediane=np.nan, Moyenne=np.nan, Ecart_type=np.nan, P75=np.nan, P95=np.nan, Max=np.nan)
        else:
            stats_vals = dict(
                Min=round(float(np.min(valid)), 4),
                P05=round(float(np.percentile(valid, 5)), 4),
                P25=round(float(np.percentile(valid, 25)), 4),
                Mediane=round(float(np.median(valid)), 4),
                Moyenne=round(float(np.mean(valid)), 4),
                Ecart_type=round(float(np.std(valid)), 4),
                P75=round(float(np.percentile(valid, 75)), 4),
                P95=round(float(np.percentile(valid, 95)), 4),
                Max=round(float(np.max(valid)), 4),
            )
        rows.append(
            {
                "Indice": name,
                "Type": meta["type"],
                "Bandes": meta["bands"],
                "Unite": meta.get("unit", "sans unité"),
                **stats_vals,
                "Pixels_valides": int(valid.size),
            }
        )
    return pd.DataFrame(rows)


def build_summary_table() -> pd.DataFrame:
    """Construit le tableau synthétique comparatif de la Partie 5."""
    rows = []
    for name in INDICES_ORDER:
        meta = INDICES_METADATA[name]
        rows.append(
            {
                "Indice": name,
                "Type": meta["type"],
                "Domaine d'application": meta["domain"],
                "Bandes": meta["bands"],
                "Valeurs usuelles": meta["typical_range"],
                "Limites": meta["limits"],
            }
        )
    return pd.DataFrame(rows)


def _pick_best_window_center(
    score: np.ndarray,
    valid_mask: np.ndarray,
    transform: Any,
    window_px: int = 5,
    avoid_centers: Optional[List[Tuple[float, float]]] = None,
    min_dist_m: float = 500.0,
) -> Tuple[float, float]:
    """Trouve le centre (x, y) maximisant la moyenne locale d'un score sur une fenêtre glissante."""
    v_float = valid_mask.astype(np.float32)
    clean_score = np.where(valid_mask & np.isfinite(score), score, 0.0).astype(np.float32)

    count_map = uniform_filter(v_float, size=window_px, mode="constant", cval=0.0)
    sum_map = uniform_filter(clean_score, size=window_px, mode="constant", cval=0.0)

    # Ne retenir que les fenêtres bien remplies (>= 50 % de pixels valides dans la commune)
    enough = count_map >= 0.5
    if not np.any(enough):
        enough = count_map > 0.1
    if not np.any(enough):
        enough = valid_mask

    mean_map = np.full(score.shape, -np.inf, dtype=np.float32)
    mean_map[enough] = sum_map[enough] / np.maximum(count_map[enough], 1e-6)

    # Écarter les zones déjà sélectionnées pour assurer la diversité spatiale
    if avoid_centers:
        h, w = score.shape
        rows_idx, cols_idx = np.indices((h, w))
        xs = transform.c + (cols_idx + 0.5) * transform.a
        ys = transform.f + (rows_idx + 0.5) * transform.e
        for ax, ay in avoid_centers:
            too_close = ((xs - ax) ** 2 + (ys - ay) ** 2) < (min_dist_m ** 2)
            mean_map[too_close] = -np.inf

    if not np.any(np.isfinite(mean_map)):
        mean_map = np.where(valid_mask & np.isfinite(score), score, -np.inf)

    best_flat = int(np.argmax(mean_map))
    br, bc = divmod(best_flat, score.shape[1])
    cx = float(transform.c + (bc + 0.5) * transform.a)
    cy = float(transform.f + (br + 0.5) * transform.e)
    return cx, cy


def detect_territorial_sites_auto(
    indices: Dict[str, np.ndarray],
    profile: Dict[str, Any],
    aoi_gdf: gpd.GeoDataFrame,
    zone_name: str = "Zone d'étude",
) -> gpd.GeoDataFrame:
    """Détecte automatiquement 4 sites représentatifs (urbain, agricole, forêt, eau) adaptés à la résolution du raster."""
    crs = aoi_gdf.crs or TARGET_CRS
    aoi_union = (
        aoi_gdf.geometry.union_all()
        if hasattr(aoi_gdf.geometry, "union_all")
        else aoi_gdf.geometry.unary_union
    )
    minx, miny, maxx, maxy = aoi_gdf.total_bounds
    span_m = min(maxx - minx, maxy - miny)

    transform = profile["transform"]
    pixel_res = max(float(abs(transform.a)), 1.0)

    def _odd_px(target_m: float, min_px: int = 3) -> int:
        px = max(min_px, int(round(target_m / pixel_res)))
        return px if px % 2 == 1 else px + 1

    # Rayons et espacements adaptés à la taille de la zone et à la résolution (30 m Landsat)
    base_buf = float(np.clip(span_m * 0.035, max(120.0, pixel_res * 4.0), 300.0))
    water_buf = float(np.clip(span_m * 0.020, max(90.0, pixel_res * 3.0), 180.0))
    min_dist = float(np.clip(span_m * 0.12, 300.0, 900.0))

    ndvi = indices["NDVI"]
    evi = indices["EVI"]
    ndwi = indices["NDWI"]
    ndmi = indices["NDMI"]
    ndbi = indices["NDBI"]
    valid = np.isfinite(ndvi) & np.isfinite(ndwi) & np.isfinite(ndbi) & np.isfinite(evi)

    chosen_centers: List[Tuple[float, float]] = []

    # 1. Plans d'eau / Zone humide (NDWI maximal sur fenêtre fine ~60-90 m)
    water_win = _odd_px(60.0, min_px=3)
    wx, wy = _pick_best_window_center(ndwi, valid, transform, window_px=water_win, min_dist_m=min_dist)
    chosen_centers.append((wx, wy))

    # 2. Centre urbain / Bâti dense (signature NDBI-NDVI + texture locale + densité ~450 m + centralité)
    h, w = ndvi.shape
    rows_idx, cols_idx = np.indices((h, w))
    xs = transform.c + (cols_idx + 0.5) * transform.a
    ys = transform.f + (rows_idx + 0.5) * transform.e
    centroid = aoi_union.centroid
    dist_center = np.hypot(xs - centroid.x, ys - centroid.y)
    sigma = max(span_m * 0.35, 1000.0)
    centrality_weight = np.exp(-0.5 * (dist_center / sigma) ** 2).astype(np.float32)

    tex_win = _odd_px(90.0, min_px=3)
    ndvi_clean = np.where(valid, ndvi, 0.0).astype(np.float32)
    m1 = uniform_filter(ndvi_clean, size=tex_win, mode="nearest")
    m2 = uniform_filter(ndvi_clean ** 2, size=tex_win, mode="nearest")
    local_std = np.sqrt(np.maximum(m2 - m1 ** 2, 0.0))

    density_win = _odd_px(450.0, min_px=5)
    urban_px = (valid & (ndwi < 0.05) & (ndvi < 0.28) & (ndbi > -0.02)).astype(np.float32)
    urban_density = uniform_filter(urban_px, size=density_win, mode="constant", cval=0.0)

    urban_mask = valid & (ndwi < 0.05) & (ndvi < 0.32)
    urban_score = (
        1.5 * urban_density
        + 0.6 * np.clip(ndbi - ndvi, -0.5, 1.0)
        + 1.5 * np.clip(local_std, 0.0, 0.25)
    ) * (0.45 + 0.55 * centrality_weight)

    urban_win = min(_odd_px(350.0, min_px=5), max(3, min(h, w) // 4))
    ux, uy = _pick_best_window_center(
        urban_score, urban_mask if np.any(urban_mask) else valid, transform, window_px=urban_win,
        avoid_centers=chosen_centers, min_dist_m=min_dist,
    )
    chosen_centers.append((ux, uy))

    # 3. Zone forestière / Boisement dense (fort NDVI + EVI + NDMI)
    min_forest_px = max(10, int(round(10000.0 / (pixel_res ** 2))))
    forest_mask = valid & (ndwi < -0.15) & (ndvi >= 0.55)
    if forest_mask.sum() < min_forest_px:
        forest_mask = valid & (ndwi < -0.10)
    forest_score = ndvi + evi + 0.5 * ndmi
    forest_win = _odd_px(120.0, min_px=3)
    fx, fy = _pick_best_window_center(
        forest_score, forest_mask if np.any(forest_mask) else valid, transform, window_px=forest_win,
        avoid_centers=chosen_centers, min_dist_m=min_dist,
    )
    chosen_centers.append((fx, fy))

    # 4. Zone agricole / Végétation modérée (NDVI intermédiaire ~0.42, hors eau)
    agri_mask = valid & (ndwi < -0.10) & (ndvi >= 0.22) & (ndvi <= 0.62)
    agri_score = 1.0 - np.abs(ndvi - 0.42)
    agri_win = _odd_px(150.0, min_px=3)
    ax, ay = _pick_best_window_center(
        agri_score, agri_mask if np.any(agri_mask) else valid, transform, window_px=agri_win,
        avoid_centers=chosen_centers, min_dist_m=min_dist,
    )

    specs = [
        (
            f"Centre urbain ({zone_name})",
            "Centre urbain",
            "Urbain dense",
            ux,
            uy,
            base_buf,
            "#d62728",
            f"Secteur artificialisé dense détecté automatiquement dans {zone_name} (NDBI élevé, NDVI faible).",
        ),
        (
            f"Zone agricole / mixte ({zone_name})",
            "Zone agricole",
            "Agricole / Mixte",
            ax,
            ay,
            base_buf,
            "#ff7f0e",
            f"Secteur de végétation intermédiaire / parcelles détecté automatiquement dans {zone_name}.",
        ),
        (
            f"Zone forestière / boisée ({zone_name})",
            "Zone forestière",
            "Forêt / Boisement",
            fx,
            fy,
            base_buf,
            "#2ca02c",
            f"Massif arboré ou couvert végétal dense détecté automatiquement dans {zone_name} (NDVI/EVI maximaux).",
        ),
        (
            f"Plans d'eau / zone humide ({zone_name})",
            "Plans d'eau",
            "Eau / Humide",
            wx,
            wy,
            water_buf,
            "#1f77b4",
            f"Surface en eau ou secteur le plus humide détecté automatiquement dans {zone_name} (NDWI maximal).",
        ),
    ]

    records = []
    for full_name, short_lbl, cat, cx, cy, buf, col, desc in specs:
        poly = Point(cx, cy).buffer(buf).intersection(aoi_union)
        records.append(
            {
                "site": full_name,
                "short_label": short_lbl,
                "category": cat,
                "buffer_m": round(buf, 0),
                "color": col,
                "description": desc,
                "center_x": cx,
                "center_y": cy,
                "geometry": poly,
            }
        )

    return gpd.GeoDataFrame(records, crs=crs)


def build_territorial_sites_gdf(
    aoi_gdf: gpd.GeoDataFrame,
    custom_sites: Optional[Dict[str, Dict[str, Any]]] = None,
) -> gpd.GeoDataFrame:
    """Crée une couche GeoDataFrame (CRS de la zone) des sites de référence découpés dans la zone d'étude."""
    crs = aoi_gdf.crs or TARGET_CRS
    aoi_union = (
        aoi_gdf.geometry.union_all()
        if hasattr(aoi_gdf.geometry, "union_all")
        else aoi_gdf.geometry.unary_union
    )
    sites_dict = custom_sites if custom_sites is not None else TERRITORIAL_SITES

    records = []
    for site_name, info in sites_dict.items():
        pt_wgs84 = gpd.GeoSeries([Point(info["lon"], info["lat"])], crs=WGS84_CRS)
        pt_proj = pt_wgs84.to_crs(crs).iloc[0]
        zone_poly = pt_proj.buffer(float(info["buffer_m"])).intersection(aoi_union)
        records.append(
            {
                "site": site_name,
                "short_label": info["short_label"],
                "category": info["category"],
                "buffer_m": info["buffer_m"],
                "color": info["color"],
                "description": info["description"],
                "center_x": pt_proj.x,
                "center_y": pt_proj.y,
                "geometry": zone_poly,
            }
        )

    return gpd.GeoDataFrame(records, crs=crs)


def extract_territorial_profiles(
    indices: Dict[str, np.ndarray],
    profile: Dict[str, Any],
    aoi_gdf: gpd.GeoDataFrame,
    zone_name: Optional[str] = None,
    custom_sites: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[pd.DataFrame, gpd.GeoDataFrame]:
    """Extrait les valeurs médianes des 24 indices disponibles (18 optiques + 6 thermiques) pour 4 milieux types.

    - Pour Rennes (défaut) ou si `custom_sites` est fourni : utilise les sites nommés.
    - Pour toute autre commune ou emprise personnalisée : détecte automatiquement les 4 sites
      représentatifs (centre urbain, zone agricole, zone forestière, plans d'eau) à partir des indices.
    """
    gdf = aoi_gdf

    label = zone_name or (
        str(gdf["nom_commune"].iloc[0]) if "nom_commune" in gdf.columns else COMMUNE_NAME
    )
    slug = slugify_zone(label)

    if custom_sites is not None:
        sites_gdf = build_territorial_sites_gdf(gdf, custom_sites=custom_sites)
    elif slug == "rennes":
        candidate = build_territorial_sites_gdf(gdf, custom_sites=TERRITORIAL_SITES)
        if all((not geom.is_empty) and geom.area > 0 for geom in candidate.geometry):
            sites_gdf = candidate
        else:
            sites_gdf = detect_territorial_sites_auto(indices, profile, gdf, zone_name=label)
    else:
        sites_gdf = detect_territorial_sites_auto(indices, profile, gdf, zone_name=label)

    height, width = profile["height"], profile["width"]
    transform = profile["transform"]

    rows = []
    for _, site_row in sites_gdf.iterrows():
        inside_site = geometry_mask(
            geometries=[site_row.geometry],
            out_shape=(height, width),
            transform=transform,
            invert=True,
        )
        record: Dict[str, Any] = {
            "Site": site_row["short_label"],
            "Nom_complet": site_row["site"],
            "Type_espace": site_row["category"],
            "Nb_pixels": int(inside_site.sum()),
        }
        for idx_name in [n for n in INDICES_ORDER if n in indices]:
            vals = indices[idx_name][inside_site]
            vals = vals[np.isfinite(vals)]
            record[idx_name] = round(float(np.median(vals)), 4) if vals.size > 0 else np.nan
        rows.append(record)

    return pd.DataFrame(rows), sites_gdf
