"""
Embeddings de modelos autosupervisados de voz (wav2vec 2.0, HuBERT, WavLM, ...).

Solo extracción: el modelo queda congelado y aquí no se entrena nada. Lo que se
haga después con los embeddings (MLP, GMM, ...) va en otro módulo.

Dependencias opcionales: pip install "gita-lab[wav2vec]"  (torch, transformers)
"""

import numpy as np

from ..preprocesamiento import a_mono, remuestrear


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


def _indices_capas(capas, n_capas):
    """Normaliza ``capas`` (None, int o lista) a una lista de índices válidos."""
    if capas is None:
        return list(range(n_capas))
    unica = isinstance(capas, (int, np.integer))
    indices = [int(capas)] if unica else [int(c) for c in capas]
    if not indices:
        raise ValueError("capas no puede estar vacía.")
    fuera = [c for c in indices if not -n_capas <= c < n_capas]
    if fuera:
        raise ValueError(f"Capas fuera de rango {fuera}: el modelo tiene {n_capas} (0 a {n_capas - 1}).")
    return [c % n_capas for c in indices]


def embeddings_senal(senal, fs, modelo, capas=None):
    """Pasa una señal por el modelo y devuelve sus embeddings por frame.

    La señal se convierte a mono y se remuestrea a ``modelo["fs"]`` si hace
    falta; la normalización de entrada la hace el extractor del modelo. Toda
    la señal entra en una sola pasada (el modelo calcula todas las capas a la
    vez, pedir menos capas no lo hace más rápido, solo ocupa menos memoria).

    Parameters
    ----------
    senal : array (n,) o (n, canales)
        Señal de audio, p. ej. la que devuelve ``soundfile.read``.
    fs : int
        Frecuencia de muestreo de ``senal`` (Hz).
    modelo : dict
        Lo que devuelve :func:`cargar_modelo`.
    capas : None, int o lista de int
        Capas a devolver: 0 es la entrada al Transformer (salida de la CNN
        proyectada) y ``n_capas - 1`` la última capa Transformer. Admite
        negativos (-1 = última). None: todas.

    Returns
    -------
    numpy.ndarray, float32
        Forma ``(n_capas_pedidas, n_frames, dim)``; con ``capas`` entero,
        ``(n_frames, dim)``. Un frame cada 20 ms (unos 50 por segundo) en
        wav2vec 2.0 / HuBERT / WavLM.

    Raises
    ------
    ValueError
        Señal vacía o demasiado corta para el modelo, o capas fuera de rango.
    """
    torch, _ = _importar_dependencias()
    indices = _indices_capas(capas, modelo["n_capas"])

    senal = remuestrear(a_mono(senal), fs, modelo["fs"])
    if senal.size == 0:
        raise ValueError("La señal está vacía.")

    entradas = modelo["extractor"](
        senal.astype(np.float32), sampling_rate=modelo["fs"], return_tensors="pt"
    )
    entradas = {k: v.to(modelo["dispositivo"]) for k, v in entradas.items()}

    try:
        with torch.no_grad():
            salida = modelo["modelo"](**entradas, output_hidden_states=True)
    except RuntimeError as e:
        if "kernel size" in str(e) or "Kernel size" in str(e):
            raise ValueError(
                f"Señal demasiado corta para el modelo ({senal.size / modelo['fs'] * 1000:.0f} ms)."
            ) from e
        raise

    ocultas = salida.hidden_states                     # n_capas x (1, n_frames, dim)
    emb = torch.stack([ocultas[i][0] for i in indices])  # (n_pedidas, n_frames, dim)
    emb = emb.float().cpu().numpy()
    return emb[0] if isinstance(capas, (int, np.integer)) else emb
