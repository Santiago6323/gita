import sys

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from gita.audio.caracterizacion.wav2vec import cargar_modelo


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
