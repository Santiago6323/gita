import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from gita.modelos.autoencoder import codificar, entrenar_autoencoder


def _datos(n=300, d=20, k=3, semilla=0):
    """Datos de rango bajo: d características generadas desde k factores (+ ruido)."""
    rng = np.random.default_rng(semilla)
    factores = rng.standard_normal((n, k))
    return factores @ rng.standard_normal((k, d)) + 0.05 * rng.standard_normal((n, d))


def test_formas_y_resultado():
    X = _datos()
    r = entrenar_autoencoder(X, 3, epocas=50, dispositivo="cpu", verbose=False)
    assert r["latente"].shape == (300, 3)
    assert r["autoencoder"]["arquitectura"] == [20, 8, 3]    # round(sqrt(20*3)) = 8
    assert list(r["historial"].columns) == ["epoca", "perdida_entrenamiento", "perdida_validacion"]
    assert 1 <= r["mejor_epoca"] <= len(r["historial"])


def test_aprende_a_reconstruir():
    # datos de rango 3 estandarizados: varianza 1 por columna; el AE debe bajar mucho de ahí
    r = entrenar_autoencoder(_datos(), 3, capas_ocultas=[16], epocas=300, dispositivo="cpu",
                             verbose=False)
    assert r["error_reconstruccion"] < 0.1


def test_codificar_igual_al_latente_y_datos_nuevos():
    X = _datos()
    r = entrenar_autoencoder(X, 3, epocas=30, dispositivo="cpu", verbose=False)
    np.testing.assert_allclose(codificar(r["autoencoder"], X), r["latente"], atol=1e-6)
    assert codificar(r["autoencoder"], _datos(n=10, semilla=1)).shape == (10, 3)
    with pytest.raises(ValueError, match="características"):
        codificar(r["autoencoder"], X[:, :5])


def test_reproducible_con_semilla():
    X = _datos()
    a = entrenar_autoencoder(X, 2, epocas=20, semilla=7, dispositivo="cpu", verbose=False)
    b = entrenar_autoencoder(X, 2, epocas=20, semilla=7, dispositivo="cpu", verbose=False)
    np.testing.assert_array_equal(a["latente"], b["latente"])


def test_dataframe_conserva_metadatos():
    X = _datos(n=50)
    df = pd.DataFrame(X, columns=[f"emb_{j}" for j in range(20)])
    df.insert(0, "id", [f"s{i:02d}" for i in range(50)])
    df.insert(1, "ruta", [f"/a/s{i:02d}.wav" for i in range(50)])
    r = entrenar_autoencoder(df, 4, epocas=10, dispositivo="cpu", verbose=False)
    Z = r["latente"]
    assert list(Z.columns) == ["id", "ruta", "z_0", "z_1", "z_2", "z_3"]
    assert Z["id"].tolist() == df["id"].tolist()
    # mismas columnas en otro orden: codificar las alinea por nombre
    np.testing.assert_allclose(codificar(r["autoencoder"], df[df.columns[::-1]])[["z_0"]],
                               Z[["z_0"]], atol=1e-6)


def test_sin_validacion_entrena_todas_las_epocas():
    r = entrenar_autoencoder(_datos(n=40), 2, epocas=15, validacion=0, dispositivo="cpu",
                             verbose=False)
    assert len(r["historial"]) == 15 and r["historial"]["perdida_validacion"].isna().all()


def test_errores():
    X = _datos(n=40)
    with pytest.raises(ValueError, match="dim_latente"):
        entrenar_autoencoder(X, 20, verbose=False)
    X_nan = X.copy()
    X_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        entrenar_autoencoder(X_nan, 2, verbose=False)
    with pytest.raises(ValueError, match="2D"):
        entrenar_autoencoder(np.zeros(10), 2, verbose=False)


def test_un_autoencoder_por_capa():
    capas = {f"capa_{i}": _datos(n=60, semilla=i) for i in range(3)}
    r = entrenar_autoencoder(capas, 2, epocas=10, dispositivo="cpu", verbose=False)
    assert set(r) == {"latente", "autoencoder", "historial", "mejor_epoca", "error_reconstruccion"}
    assert list(r["latente"]) == ["capa_0", "capa_1", "capa_2"]
    assert all(z.shape == (60, 2) for z in r["latente"].values())
    # cada capa tiene su propio autoencoder: igual a entrenarla sola
    sola = entrenar_autoencoder(capas["capa_1"], 2, epocas=10, dispositivo="cpu", verbose=False)
    np.testing.assert_array_equal(r["latente"]["capa_1"], sola["latente"])

    Z = codificar(r["autoencoder"], capas)
    for k in capas:
        np.testing.assert_allclose(Z[k], r["latente"][k], atol=1e-6)
    with pytest.raises(ValueError, match="claves"):
        codificar(r["autoencoder"], {"capa_0": capas["capa_0"]})
    with pytest.raises(TypeError):
        codificar(r["autoencoder"], capas["capa_0"])
