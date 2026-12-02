"""
Embeddings de modelos autosupervisados de voz (wav2vec 2.0, HuBERT, WavLM, ...).

Solo extracción: el modelo queda congelado y aquí no se entrena nada. Lo que se
haga después con los embeddings (MLP, GMM, ...) va en otro módulo.

Dependencias opcionales: pip install "gita-lab[wav2vec]"  (torch, transformers)
"""


def _importar_dependencias():
    """Importa torch y transformers solo cuando se necesitan."""
    try:
        import torch
        import transformers
    except ImportError as e:
        raise ImportError(
            "gita.audio.caracterizacion.wav2vec necesita torch y transformers: "
            'pip install "gita-lab[wav2vec]"'
        ) from e
    return torch, transformers


def cargar_modelo(nombre, dispositivo=None):
    """Carga un modelo autosupervisado de voz y su extractor, congelado para inferencia.

    Parameters
    ----------
    nombre : str
        Repositorio de Hugging Face (p. ej.
        ``"facebook/wav2vec2-base-10k-voxpopuli-ft-en"``) o carpeta local con
        el modelo. Sirve para wav2vec 2.0, HuBERT, WavLM y similares. Si el
        checkpoint está afinado para ASR (``-ft-``), se carga solo el
        backbone (la cabeza CTC se descarta).
    dispositivo : str o torch.device, opcional
        ``"cuda"``, ``"cpu"``, ``"cuda:1"``... Por defecto, GPU si hay y si no CPU.

    Returns
    -------
    dict
        ``modelo``      backbone en modo eval, sin gradientes
        ``extractor``   feature extractor del modelo (normalización de entrada)
        ``dispositivo`` torch.device donde quedó el modelo
        ``nombre``      el ``nombre`` recibido
        ``n_capas``     salidas ocultas: 1 (entrada al Transformer) + una por capa
                        Transformer (13 en un modelo base, 25 en uno large)
        ``dim``         dimensión de cada embedding (768 base, 1024 large)
        ``fs``          frecuencia de muestreo que espera el modelo (Hz)
    """
    torch, transformers = _importar_dependencias()

    if dispositivo is None:
        dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    dispositivo = torch.device(dispositivo)

    extractor = transformers.AutoFeatureExtractor.from_pretrained(nombre)
    modelo = transformers.AutoModel.from_pretrained(nombre).to(dispositivo)
    modelo.eval()
    modelo.requires_grad_(False)

    return {
        "modelo": modelo,
        "extractor": extractor,
        "dispositivo": dispositivo,
        "nombre": nombre,
        "n_capas": modelo.config.num_hidden_layers + 1,
        "dim": modelo.config.hidden_size,
        "fs": extractor.sampling_rate,
    }
