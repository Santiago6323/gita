"""
Métricas de evaluación: AUC con intervalo de confianza por bootstrap.

Funciona con cualquier puntaje (distancias, log-verosimilitudes, probabilidades
de un clasificador...): basta un puntaje por participante y su clase.
"""

import numpy as np
import pandas as pd


def _auc(s_pos, s_neg):
    """AUC = P(puntaje positivo > puntaje negativo); los empates cuentan 1/2."""
    dif = s_pos[:, None] - s_neg[None, :]
    return float(np.mean(dif > 0) + 0.5 * np.mean(dif == 0))


def auc(y, puntaje, positiva=1, n_bootstrap=1000, alfa=0.05, random_state=0):
    """AUC de un puntaje para separar la clase positiva del resto.

    AUC = P(puntaje de una muestra positiva > puntaje de una negativa).
    0.5 = azar; 1 = la clase positiva siempre tiene el puntaje más alto;
    0 = siempre el más bajo (separación perfecta al revés). Es la misma
    área bajo la curva ROC que sklearn.metrics.roc_auc_score.

    El intervalo de confianza es por bootstrap estratificado: se remuestrea
    cada clase por separado, conservando su tamaño. Los NaN del puntaje se
    ignoran.

    Parameters
    ----------
    y : array-like
        Clase de cada muestra.
    puntaje : array-like
        Puntaje numérico de cada muestra.
    positiva :
        Etiqueta de la clase positiva (todas las demás son la negativa).
    n_bootstrap : int
        Remuestreos para el intervalo de confianza (0 = sin intervalo).
    alfa : float
        0.05 -> intervalo del 95 %.
    random_state : int o None
        Semilla del bootstrap.

    Returns
    -------
    dict con auc, ic_inf, ic_sup, n_positiva, n_negativa y sentido
    ("<positiva> mayor" si auc >= 0.5, "<positiva> menor" si no). Si alguna
    clase queda vacía, auc e intervalo son NaN.
    """
    y = np.asarray(y)
    s = np.asarray(puntaje, dtype=float)
    if y.shape != s.shape:
        raise ValueError(f"y y puntaje deben tener el mismo tamaño ({y.shape} vs {s.shape}).")
    ok = ~np.isnan(s)
    es_pos = y == positiva
    s_pos, s_neg = s[es_pos & ok], s[~es_pos & ok]

    r = {"auc": np.nan, "ic_inf": np.nan, "ic_sup": np.nan,
         "n_positiva": len(s_pos), "n_negativa": len(s_neg), "sentido": None}
    if not len(s_pos) or not len(s_neg):
        return r

    r["auc"] = _auc(s_pos, s_neg)
    r["sentido"] = "{} {}".format(positiva, "mayor" if r["auc"] >= 0.5 else "menor")
    if n_bootstrap:
        rng = np.random.default_rng(random_state)
        boot = [_auc(rng.choice(s_pos, len(s_pos)), rng.choice(s_neg, len(s_neg)))
                for _ in range(n_bootstrap)]
        r["ic_inf"], r["ic_sup"] = (float(v) for v in
                                    np.percentile(boot, [100 * alfa / 2, 100 * (1 - alfa / 2)]))
    return r


def auc_por_grupo(df, puntajes, positiva, grupos=None, clase="clase",
                  n_bootstrap=1000, alfa=0.05, random_state=0):
    """AUC de uno o varios puntajes, por grupo (p. ej. por dimensión y tarea).

    Aplica `auc` a cada combinación de `grupos` y a cada columna de `puntajes`.

    Parameters
    ----------
    df : DataFrame
        Una fila por participante (o muestra).
    puntajes : str o lista de str
        Columnas numéricas a evaluar (p. ej. ["bhattacharyya", "mahalanobis"]).
    positiva :
        Etiqueta de la clase positiva en la columna `clase`.
    grupos : str, lista de str o None
        Columnas que definen cada análisis. None = todo el DataFrame.
    clase : str
        Columna con la clase de cada fila.
    n_bootstrap, alfa, random_state :
        Como en `auc` (todas las combinaciones usan la misma semilla).

    Returns
    -------
    DataFrame con las columnas de `grupos`, puntaje, n_positiva, n_negativa,
    auc, ic_inf, ic_sup y sentido.
    """
    puntajes = [puntajes] if isinstance(puntajes, str) else list(puntajes)
    grupos = [] if grupos is None else ([grupos] if isinstance(grupos, str) else list(grupos))
    faltan = [c for c in grupos + puntajes + [clase] if c not in df.columns]
    if faltan:
        raise ValueError("Columnas que no están en el DataFrame: {}".format(faltan))

    iterador = df.groupby(grupos, sort=False) if grupos else [((), df)]
    filas = []
    for claves, g in iterador:
        claves = claves if isinstance(claves, tuple) else (claves,)
        for p in puntajes:
            filas.append({**dict(zip(grupos, claves)), "puntaje": p,
                          **auc(g[clase], g[p], positiva=positiva, n_bootstrap=n_bootstrap,
                                alfa=alfa, random_state=random_state)})
    columnas = grupos + ["puntaje", "n_positiva", "n_negativa", "auc", "ic_inf", "ic_sup", "sentido"]
    return pd.DataFrame(filas, columns=columnas)
