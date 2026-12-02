import sys

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

import numpy as np

import soundfile as sf

from gita.caracteristicas import cargar_pkl, limpiar_nan
from gita.audio.caracterizacion.wav2vec import (cargar_modelo, embeddings_senal,
                                               extraer_embeddings, media_temporal)


def _config():
    # wav2vec2 diminuto y aleatorio: no descarga nada de internet
    return transformers.Wav2Vec2Config(
        hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32,
        conv_dim=(8, 8), conv_stride=(5, 2), conv_kernel=(10, 3),
        num_conv_pos_embeddings=16, num_conv_pos_embedding_groups=2, vocab_size=10,
    )


@pytest.fixture
def modelo_local(tmp_path):
    transformers.Wav2Vec2Model(_config()).save_pretrained(tmp_path)
    transformers.Wav2Vec2FeatureExtractor(sampling_rate=16000).save_pretrained(tmp_path)
    return tmp_path


def test_cargar_modelo_congelado(modelo_local):
    m = cargar_modelo(str(modelo_local), dispositivo="cpu")
    assert m["n_capas"] == 3 and m["dim"] == 16 and m["fs"] == 16000
    assert m["dispositivo"] == torch.device("cpu")
    assert not m["modelo"].training
    assert not any(p.requires_grad for p in m["modelo"].parameters())


def test_checkpoint_ctc_carga_solo_backbone(tmp_path):
    transformers.Wav2Vec2ForCTC(_config()).save_pretrained(tmp_path)
    transformers.Wav2Vec2FeatureExtractor(sampling_rate=16000).save_pretrained(tmp_path)
    m = cargar_modelo(str(tmp_path), dispositivo="cpu")
    assert type(m["modelo"]).__name__ == "Wav2Vec2Model"


def test_sin_torch_error_claro(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    with pytest.raises(ImportError, match="gita-lab\\[wav2vec\\]"):
        cargar_modelo("cualquiera")


# --- embeddings_senal ---------------------------------------------------------

@pytest.fixture
def modelo(modelo_local):
    return cargar_modelo(str(modelo_local), dispositivo="cpu")


def _ruido(segundos, fs=16000, canales=None, semilla=0):
    rng = np.random.default_rng(semilla)
    forma = (int(segundos * fs),) if canales is None else (int(segundos * fs), canales)
    return rng.standard_normal(forma) * 0.1


def test_forma_todas_las_capas(modelo):
    emb = embeddings_senal(_ruido(1.0), 16000, modelo)
    # CNN diminuta del test: kernels (10, 3), strides (5, 2)
    n_frames = ((16000 - 10) // 5 + 1 - 3) // 2 + 1
    assert emb.shape == (3, n_frames, 16)
    assert emb.dtype == np.float32


def test_coincide_con_el_modelo_directo(modelo):
    x = _ruido(0.5)
    emb = embeddings_senal(x, 16000, modelo)
    entradas = modelo["extractor"](x.astype(np.float32), sampling_rate=16000, return_tensors="pt")
    with torch.no_grad():
        ocultas = modelo["modelo"](**entradas, output_hidden_states=True).hidden_states
    for i in range(3):
        np.testing.assert_allclose(emb[i], ocultas[i][0].numpy(), atol=1e-5)


def test_seleccion_de_capas(modelo):
    x = _ruido(0.5)
    todas = embeddings_senal(x, 16000, modelo)
    np.testing.assert_array_equal(embeddings_senal(x, 16000, modelo, capas=-1), todas[2])
    np.testing.assert_array_equal(embeddings_senal(x, 16000, modelo, capas=[0, 2]), todas[[0, 2]])
    with pytest.raises(ValueError, match="fuera de rango"):
        embeddings_senal(x, 16000, modelo, capas=3)


def test_estereo_y_remuestreo(modelo):
    x8k = _ruido(1.0, fs=8000, canales=2)
    emb = embeddings_senal(x8k, 8000, modelo, capas=0)
    ref = embeddings_senal(_ruido(1.0), 16000, modelo, capas=0)
    assert emb.shape == ref.shape   # 1 s a 8 kHz -> 1 s a 16 kHz: mismos frames


def test_senal_vacia_o_muy_corta(modelo):
    with pytest.raises(ValueError, match="vacía"):
        embeddings_senal(np.array([]), 16000, modelo)
    with pytest.raises(ValueError, match="corta"):
        embeddings_senal(np.zeros(5), 16000, modelo)


# --- extraer_embeddings -------------------------------------------------------

@pytest.fixture
def carpeta_audios(tmp_path):
    carpeta = tmp_path / "audios"
    (carpeta / "AD").mkdir(parents=True)
    (carpeta / "CTR").mkdir()
    sf.write(carpeta / "AD" / "s01.wav", _ruido(1.0, semilla=1), 16000)
    sf.write(carpeta / "CTR" / "s02.wav", _ruido(0.5, fs=8000, canales=2, semilla=2), 8000)
    return carpeta


def _frames(segundos):
    n = int(segundos * 16000)
    return ((n - 10) // 5 + 1 - 3) // 2 + 1


def test_extraer_media_por_capa(carpeta_audios, modelo):
    r = extraer_embeddings(carpeta_audios, modelo, verbose=False)
    assert set(r["embeddings"]) == {"capa_0", "capa_1", "capa_2"}
    df = r["embeddings"]["capa_2"]
    assert list(df.columns[:2]) == ["id", "ruta"] and df.shape == (2, 2 + 16)
    assert df["id"].tolist() == ["s01", "s02"]
    assert r["fallidos"] == [] and r["pooling"] == "media" and r["tiempo_s"] > 0
    # la media coincide con promediar embeddings_senal a mano
    senal, fs = sf.read(df["ruta"][0])
    esperado = embeddings_senal(senal, fs, modelo, capas=2).mean(axis=0)
    np.testing.assert_allclose(df.iloc[0, 2:].to_numpy(dtype=float), esperado, atol=1e-6)


def test_extraer_frames_y_capas(carpeta_audios, modelo):
    r = extraer_embeddings(carpeta_audios, modelo, capas=[-1], pooling=None, verbose=False)
    assert list(r["embeddings"]) == ["capa_2"] and r["capas"] == [2]
    df = r["embeddings"]["capa_2"]
    assert list(df.columns[:3]) == ["id", "ruta", "frame"]
    assert (df["id"] == "s01").sum() == _frames(1.0)
    assert (df["id"] == "s02").sum() == _frames(0.5)
    assert df.loc[df["id"] == "s02", "frame"].tolist() == list(range(_frames(0.5)))


def test_audio_danado_no_detiene(carpeta_audios, modelo):
    (carpeta_audios / "CTR" / "roto.wav").write_text("no es audio")
    r = extraer_embeddings(carpeta_audios, modelo, capas=0, verbose=False)
    assert len(r["fallidos"]) == 1 and r["fallidos"][0]["ruta"].endswith("roto.wav")
    df = r["embeddings"]["capa_0"]
    assert len(df) == 3 and df.loc[df["id"] == "roto"].iloc[:, 2:].isna().all(axis=None)
    limpio = limpiar_nan(df, estrategia="eliminar", verbose=False)
    assert limpio["caracteristicas"]["id"].tolist() == ["s01", "s02"]

    r = extraer_embeddings(carpeta_audios, modelo, capas=0, pooling=None, verbose=False)
    assert "roto" not in set(r["embeddings"]["capa_0"]["id"])


def test_lista_y_guardado(carpeta_audios, modelo_local, tmp_path):
    rutas = [carpeta_audios / "AD" / "s01.wav"]
    salida = tmp_path / "salida"
    r = extraer_embeddings(rutas, str(modelo_local), capas=[0, 1], carpeta_salida=salida, verbose=False)
    guardado = cargar_pkl(salida / f"{modelo_local.name}_estaticas.pkl")
    assert set(guardado) == {"capa_0", "capa_1"}
    assert guardado["capa_1"].equals(r["embeddings"]["capa_1"])


def test_pooling_invalido(carpeta_audios, modelo):
    with pytest.raises(ValueError, match="pooling"):
        extraer_embeddings(carpeta_audios, modelo, pooling="max", verbose=False)


# --- media_temporal -----------------------------------------------------------

def test_media_temporal_formas():
    emb = np.random.default_rng(0).standard_normal((13, 49, 768)).astype(np.float32)
    assert media_temporal(emb).shape == (13, 1, 768)
    assert media_temporal(emb, keepdims=False).shape == (13, 768)
    assert media_temporal(emb[-1]).shape == (1, 768)
    assert media_temporal(emb).dtype == np.float32


def test_media_temporal_igual_a_la_tesis(modelo):
    # Tesis: torch.stack([h.mean(dim=1).squeeze(0) for h in hidden_states]) -> (13, 768)
    x = _ruido(1.0)
    entradas = modelo["extractor"](x.astype(np.float32), sampling_rate=16000, return_tensors="pt")
    with torch.no_grad():
        ocultas = modelo["modelo"](**entradas, output_hidden_states=True).hidden_states
    tesis = torch.stack([h.mean(dim=1).squeeze(0) for h in ocultas]).numpy()

    emb = embeddings_senal(x, 16000, modelo)
    np.testing.assert_allclose(media_temporal(emb)[:, 0, :], tesis, atol=1e-6)
    # también directamente sobre el tensor (1, n_frames, dim) de una capa
    np.testing.assert_allclose(media_temporal(ocultas[0][0]), tesis[[0]], atol=1e-6)


def test_media_temporal_errores():
    with pytest.raises(ValueError, match="forma"):
        media_temporal(np.zeros(5))
    with pytest.raises(ValueError, match="frames"):
        media_temporal(np.zeros((13, 0, 768)))
