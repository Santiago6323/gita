"""
Embeddings de modelos autosupervisados de voz (wav2vec 2.0, HuBERT, WavLM, ...).

Solo extracción: el modelo queda congelado y aquí no se entrena nada. Lo que se
haga después con los embeddings (MLP, GMM, ...) va en otro módulo.

Dependencias opcionales: pip install "gita-lab[wav2vec]"  (torch, transformers)
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from ...caracteristicas import guardar_pkl
from ...datos import listar_archivos
from ..preprocesamiento import a_mono, remuestrear

POOLINGS = ("media", None)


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


def media_temporal(emb, keepdims=True):
    """Promedia los embeddings en el tiempo (sobre los frames), capa por capa.

    Es el pooling de la tesis (``h.mean(dim=1)`` sobre cada capa): una
    secuencia de frames pasa a ser un solo vector por capa.

    Parameters
    ----------
    emb : array (n_capas, n_frames, dim) o (n_frames, dim)
        Lo que devuelve :func:`embeddings_senal`. También acepta un tensor de
        torch.
    keepdims : bool
        True: conserva el eje de los frames con tamaño 1,
        ``(13, n_frames, 768) -> (13, 1, 768)``. False: lo elimina,
        ``-> (13, 768)``.

    Returns
    -------
    numpy.ndarray, float32
        ``(n_capas, 1, dim)`` o ``(1, dim)`` con ``keepdims=True``;
        ``(n_capas, dim)`` o ``(dim,)`` con ``keepdims=False``. Se acumula en
        float64 para no perder precisión con secuencias largas.

    Raises
    ------
    ValueError
        Si ``emb`` no es 2D/3D o no tiene frames.
    """
    if hasattr(emb, "detach"):                      # tensor de torch
        emb = emb.detach().cpu().numpy()
    emb = np.asarray(emb)
    if emb.ndim not in (2, 3):
        raise ValueError(
            f"emb debe ser (n_capas, n_frames, dim) o (n_frames, dim); tiene forma {emb.shape}."
        )
    if emb.shape[-2] == 0:
        raise ValueError("emb no tiene frames.")
    return emb.mean(axis=-2, keepdims=keepdims, dtype=np.float64).astype(np.float32)


def _nombre_corto(nombre):
    """Nombre del modelo sin organización ni carpetas: "facebook/wav2vec2-base" -> "wav2vec2-base"."""
    return Path(str(nombre).rstrip("/\\")).name


def extraer_embeddings(entrada, modelo, capas=None, pooling="media", carpeta_salida=None,
                       verbose=True):
    """Extrae embeddings de varios audios con un modelo autosupervisado congelado.

    Aplica :func:`embeddings_senal` a cada audio. Un audio que falla (archivo
    dañado, demasiado corto, sin memoria en la GPU...) no detiene la
    extracción: queda registrado en ``fallidos``.

    Parameters
    ----------
    entrada : carpeta, archivo o lista de rutas
        Carpeta de audios (.wav, incluye subcarpetas) o lista de rutas (p. ej.
        ``seleccionar_datos(...)["seleccionados"]``).
    modelo : dict o str
        Lo que devuelve :func:`cargar_modelo`, o el nombre del modelo (se carga
        con :func:`cargar_modelo` en el dispositivo por defecto).
    capas : None, int o lista de int
        Capas a extraer (ver :func:`embeddings_senal`). None: todas.
    pooling : {"media", None}
        ``"media"``: un vector por audio (promedio de los frames en el tiempo).
        ``None``: un vector por frame (~50 por segundo); ocupa mucha memoria
        con muchas capas y audios largos.
    carpeta_salida : str o Path, opcional
        Si se da, guarda ``<modelo>_estaticas.pkl`` (``pooling="media"``) o
        ``<modelo>_dinamicas.pkl`` (``pooling=None``) con el dict de
        DataFrames, y ``errores_<modelo>.csv`` si hubo fallos.
    verbose : bool
        Barra de progreso y resumen.

    Returns
    -------
    dict
        ``"embeddings"``: {``"capa_<i>"``: DataFrame} con columnas ``id``
        (nombre del archivo sin extensión), ``ruta``, ``frame`` (solo con
        ``pooling=None``) y ``emb_0`` ... ``emb_<dim-1>``. Con
        ``pooling="media"`` un audio fallido queda como fila de NaN (se
        quita con ``limpiar_nan``); con ``pooling=None`` no aporta frames.
        ``"fallidos"``: lista de dicts ``{"ruta", "error"}``.
        ``"tiempo_s"``: duración de la extracción (s), sin contar la carga
        del modelo.
        ``"modelo"``, ``"capas"``, ``"pooling"``: lo usado.
    """
    if pooling not in POOLINGS:
        raise ValueError(f"pooling debe ser uno de {POOLINGS}.")
    torch, _ = _importar_dependencias()
    from tqdm.auto import tqdm   # dependencia de transformers

    if isinstance(modelo, (str, Path)):
        modelo = cargar_modelo(str(modelo))
    indices = _indices_capas(capas, modelo["n_capas"])
    rutas = [str(Path(r).resolve()) for r in listar_archivos(entrada, extensiones=(".wav",))]
    if not rutas:
        raise ValueError(f"No hay archivos .wav en {entrada}")

    columnas = [f"emb_{j}" for j in range(modelo["dim"])]
    vectores = {i: [] for i in indices}          # por capa: arrays (n_frames o 1, dim)
    meta = []                                    # (id, ruta, n_filas) por audio
    fallidos = []

    inicio = time.time()
    for ruta in tqdm(rutas, desc="Extrayendo embeddings", disable=not verbose):
        try:
            senal, fs = sf.read(ruta)
            emb = embeddings_senal(senal, fs, modelo, capas=indices)   # (n_capas, n_frames, dim)
        except Exception as e:   # un audio malo no detiene la extracción
            fallidos.append({"ruta": ruta, "error": f"{type(e).__name__}: {e}"})
            if modelo["dispositivo"].type == "cuda":
                torch.cuda.empty_cache()
            if pooling == "media":
                for i in indices:
                    vectores[i].append(np.full((1, modelo["dim"]), np.nan, dtype=np.float32))
                meta.append((Path(ruta).stem, ruta, 1))
            continue

        if pooling == "media":
            emb = media_temporal(emb)                                 # (n_capas, 1, dim)
        for k, i in enumerate(indices):
            vectores[i].append(emb[k])
        meta.append((Path(ruta).stem, ruta, emb.shape[1]))
    tiempo = time.time() - inicio

    ids = np.repeat([m[0] for m in meta], [m[2] for m in meta]) if meta else []
    rutas_filas = np.repeat([m[1] for m in meta], [m[2] for m in meta]) if meta else []
    embeddings = {}
    for i in indices:
        datos = np.concatenate(vectores[i]) if vectores[i] else np.empty((0, modelo["dim"]), np.float32)
        df = pd.DataFrame(datos, columns=columnas)
        df.insert(0, "id", ids)
        df.insert(1, "ruta", rutas_filas)
        if pooling is None:
            df.insert(2, "frame", np.concatenate([np.arange(m[2]) for m in meta]) if meta else [])
        embeddings[f"capa_{i}"] = df
        vectores[i] = None   # libera memoria a medida que se arma cada DataFrame

    if verbose:
        n = len(rutas)
        print(f"{n - len(fallidos)}/{n} audios en {tiempo / 60:.1f} min ({tiempo / n:.2f} s/audio)")
        for f in fallidos:
            print(f"  falló {f['ruta']}: {f['error']}")

    if carpeta_salida is not None:
        carpeta = Path(carpeta_salida)
        corto = _nombre_corto(modelo["nombre"])
        tipo = "estaticas" if pooling == "media" else "dinamicas"
        pkl = guardar_pkl(embeddings, carpeta / f"{corto}_{tipo}.pkl")
        if fallidos:
            pd.DataFrame(fallidos).to_csv(carpeta / f"errores_{corto}.csv", index=False)
        if verbose:
            print(f"Guardado: {pkl.resolve()}")

    return {
        "embeddings": embeddings,
        "fallidos": fallidos,
        "tiempo_s": tiempo,
        "modelo": modelo["nombre"],
        "capas": indices,
        "pooling": pooling,
    }
