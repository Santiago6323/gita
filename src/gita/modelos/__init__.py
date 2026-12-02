"""
gita.modelos — GMM (selección de M y distancias) y autoencoder para reducir dimensión.
"""

from .autoencoder import codificar, entrenar_autoencoder
from .gmm import (
    distancia_bhattacharyya_gmm,
    distancia_mahalanobis_gmm,
    graficar_seleccion_m,
    momentos_gmm,
    seleccionar_m,
)

__all__ = [
    "codificar",
    "entrenar_autoencoder",
    "distancia_bhattacharyya_gmm",
    "distancia_mahalanobis_gmm",
    "graficar_seleccion_m",
    "momentos_gmm",
    "seleccionar_m",
]
