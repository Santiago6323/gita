import pandas as pd
import pytest

from gita.caracteristicas import extraer_parte, separar_por_clase


def _matriz(f0):
    return pd.DataFrame({
        "id": ["s01-1", "s01-2", "s02-1", "s03-1"],
        "ruta": ["/PREPROCESADOS/AD/s01-1.wav", "/PREPROCESADOS/AD/s01-2.wav",
                 "/PREPROCESADOS/CTR/s02-1.wav", "/PREPROCESADOS/CTR/s03-1.wav"],
        "f0": f0,
    })


def test_extraer_parte_uno_y_varios_separadores():
    s = pd.Series(["a/AD/x.wav", "b/CTR/y.wav"])
    assert list(extraer_parte(s, "/", -2)) == ["AD", "CTR"]
    assert list(extraer_parte(["AD_s01-3"], ["_", "-"], 1)) == ["s01"]


def test_extraer_parte_sin_suficientes_partes():
    with pytest.raises(ValueError, match="no tienen la parte"):
        extraer_parte(["sin_separador"], "/", -2)
    with pytest.raises(ValueError, match="vacío"):
        extraer_parte(["a"], "")


def test_dataframe_unico_y_etiquetas_por_orden():
    res = separar_por_clase(_matriz([1, 2, 3, 4]), "ruta", ["CTR", "AD"],
                            separador="/", parte=-2, verbose=False)
    assert set(res) == {"CTR", "AD"}
    assert len(res["AD"]) == 2 and len(res["CTR"]) == 2
    assert (res["CTR"]["label"] == 0).all() and (res["AD"]["label"] == 1).all()
    assert list(res["AD"].columns) == ["id", "ruta", "f0", "clase", "label"]


def test_sin_separador_coincide_en_otra_parte_de_la_ruta():
    # "AD" aparece en "PREPROCESADOS": sin separador las filas CTR son ambiguas
    with pytest.raises(ValueError, match="más de una clase"):
        separar_por_clase(_matriz([1, 2, 3, 4]), "ruta", ["CTR", "AD"], verbose=False)


def test_dict_de_dimensiones_y_sujetos(capsys):
    feats = {"phonation": _matriz([1, 2, 3, 4]), "prosody": _matriz([5, 6, 7, 8])}
    res = separar_por_clase(feats, "ruta", ["CTR", "AD"], separador="/", parte=-2,
                            sujeto=("id", "-", 0))
    assert set(res["AD"]) == {"phonation", "prosody"}
    assert list(res["AD"]["prosody"]["f0"]) == [5, 6]
    salida = capsys.readouterr().out
    assert "AD: (2, 5) (1 sujetos)" in salida and "CTR: (2, 5) (2 sujetos)" in salida


def test_sujeto_en_dos_clases():
    df = _matriz([1, 2, 3, 4])
    df.loc[2, "id"] = "s01-3"  # s01 queda en AD y en CTR
    with pytest.raises(ValueError, match="sujetos en más de una clase"):
        separar_por_clase(df, "ruta", ["CTR", "AD"], separador="/", parte=-2,
                          sujeto=("id", "-", 0), verbose=False)


def test_dimensiones_inconsistentes():
    otra = _matriz([5, 6, 7, 8]).drop(index=3)
    with pytest.raises(ValueError, match="distintas"):
        separar_por_clase({"a": _matriz([1, 2, 3, 4]), "b": otra}, "ruta", ["CTR", "AD"],
                          separador="/", parte=-2, verbose=False)


def test_sin_clase_nan_descarta_y_etiquetas_explicitas():
    df = _matriz([1, 2, 3, 4])
    df.loc[3, "ruta"] = "/PREPROCESADOS/OTRO/s03-1.wav"
    res = separar_por_clase(df, "ruta", {"enfermo": "AD", "control": "CTR"},
                            separador="/", parte=-2, etiquetas={"control": 0, "enfermo": 1},
                            sin_clase="nan", verbose=False)
    assert len(res["control"]) == 1 and (res["control"]["label"] == 0).all()
    assert (res["enfermo"]["label"] == 1).all()


def test_etiquetas_incompletas():
    with pytest.raises(ValueError, match="etiquetas no define"):
        separar_por_clase(_matriz([1, 2, 3, 4]), "ruta", ["CTR", "AD"], separador="/",
                          parte=-2, etiquetas={"CTR": 0}, verbose=False)


def test_acepta_ruta_pkl(tmp_path):
    from gita.caracteristicas import guardar_pkl
    ruta = tmp_path / "c.pkl"
    guardar_pkl({"phonation": _matriz([1, 2, 3, 4])}, ruta)
    res = separar_por_clase(ruta, "ruta", ["CTR", "AD"], separador="/", parte=-2, verbose=False)
    assert len(res["AD"]["phonation"]) == 2
