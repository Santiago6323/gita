import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from gita.metricas import auc, auc_por_grupo


@pytest.fixture
def puntajes():
    rng = np.random.default_rng(0)
    s = np.r_[rng.normal(1, 1, 12), rng.normal(0, 1, 11)]
    s[12] = s[0]                                   # un empate
    y = np.array(["DCL"] * 12 + ["CTR"] * 11)
    return y, s


@pytest.fixture
def tabla():
    rng = np.random.default_rng(1)
    filas = []
    for dim in ("prosody", "phonation"):
        for tarea in ("t1", "t2"):
            for clase, mu in (("CTR", 0.0), ("DCL", 1.5 if tarea == "t1" else -1.5)):
                for i in range(10):
                    filas.append((dim, tarea, clase, rng.normal(mu, 1), rng.normal(-mu, 1)))
    return pd.DataFrame(filas, columns=["dimension", "tarea", "clase", "d1", "d2"])


def test_auc_igual_a_sklearn(puntajes):
    y, s = puntajes
    r = auc(y, s, positiva="DCL")
    assert r["auc"] == pytest.approx(roc_auc_score(y == "DCL", s))
    assert (r["n_positiva"], r["n_negativa"]) == (12, 11)


def test_auc_extremos_y_sentido():
    y = np.array([1, 1, 1, 0, 0, 0])
    assert auc(y, [4, 5, 6, 1, 2, 3], n_bootstrap=0)["auc"] == 1.0
    r = auc(y, [1, 2, 3, 4, 5, 6], n_bootstrap=0)
    assert r["auc"] == 0.0 and r["sentido"] == "1 menor"
    assert auc(y, [1, 1, 1, 1, 1, 1], n_bootstrap=0)["auc"] == 0.5    # todo empatado


def test_intervalo_bootstrap(puntajes):
    y, s = puntajes
    r = auc(y, s, positiva="DCL", random_state=0)
    assert 0 <= r["ic_inf"] <= r["auc"] <= r["ic_sup"] <= 1
    assert r == auc(y, s, positiva="DCL", random_state=0)            # reproducible
    sin = auc(y, s, positiva="DCL", n_bootstrap=0)
    assert np.isnan(sin["ic_inf"]) and np.isnan(sin["ic_sup"])


def test_nan_y_clase_vacia():
    r = auc([1, 1, 0, 0], [3.0, np.nan, 1.0, 2.0], n_bootstrap=0)
    assert r["n_positiva"] == 1 and r["auc"] == 1.0
    vacia = auc([0, 0, 0], [1.0, 2.0, 3.0])
    assert np.isnan(vacia["auc"]) and vacia["sentido"] is None


def test_tamanos_distintos():
    with pytest.raises(ValueError):
        auc([1, 0], [1.0, 2.0, 3.0])


def test_auc_por_grupo(tabla):
    r = auc_por_grupo(tabla, ["d1", "d2"], positiva="DCL", grupos=["dimension", "tarea"],
                      n_bootstrap=200)
    assert len(r) == 2 * 2 * 2
    assert list(r.columns[:3]) == ["dimension", "tarea", "puntaje"]
    t1 = r[(r["tarea"] == "t1") & (r["puntaje"] == "d1")]
    t2 = r[(r["tarea"] == "t2") & (r["puntaje"] == "d1")]
    assert (t1["auc"] > 0.8).all() and (t1["sentido"] == "DCL mayor").all()
    assert (t2["auc"] < 0.2).all() and (t2["sentido"] == "DCL menor").all()


def test_auc_por_grupo_sin_grupos_y_columna_faltante(tabla):
    r = auc_por_grupo(tabla, "d1", positiva="DCL", n_bootstrap=0)
    assert len(r) == 1 and r.loc[0, "n_positiva"] == 40
    with pytest.raises(ValueError, match="no_existe"):
        auc_por_grupo(tabla, "no_existe", positiva="DCL")
