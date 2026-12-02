"""
Autoencoder para reducir la dimensión de una matriz de características.

    X (n, d) -> encoder -> Z (n, dim_latente) -> decoder -> X_rec (n, d)

Se entrena sin etiquetas, minimizando el error de reconstrucción (MSE) entre X
y X_rec. Lo que interesa después es Z, el espacio latente.

Para no filtrar información de prueba al entrenamiento: entrenar con los datos
de entrenamiento (``entrenar_autoencoder``) y llevar los de prueba al mismo
espacio latente con ``codificar``.

Con un dict {capa: matriz} (p. ej. ``extraer_embeddings(...)["embeddings"]``)
se entrena un autoencoder independiente por capa y todo se devuelve por capa.

Dependencia opcional: pip install "gita-lab[autoencoder]"  (torch)
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from ..caracteristicas import METADATOS


def _importar_torch():
    try:
        import torch
    except ImportError as e:
        raise ImportError(
            'gita.modelos.autoencoder necesita torch: pip install "gita-lab[autoencoder]"'
        ) from e
    return torch


def _separar(X, columnas=None):
    """Devuelve (matriz float32, metadatos o None, nombres de columnas)."""
    if isinstance(X, pd.DataFrame):
        if columnas is None:
            columnas = [c for c in X.columns if c not in METADATOS]
        faltan = [c for c in columnas if c not in X.columns]
        if faltan:
            raise KeyError(f"Faltan columnas de características: {faltan[:5]}")
        meta = X[[c for c in X.columns if c in METADATOS]].reset_index(drop=True)
        matriz = X[columnas].to_numpy(dtype=np.float32)
    else:
        matriz = np.asarray(X, dtype=np.float32)
        if matriz.ndim != 2:
            raise ValueError(f"X debe ser 2D (n_muestras, n_caracteristicas); tiene forma {matriz.shape}.")
        if columnas is not None and len(columnas) != matriz.shape[1]:
            raise ValueError(f"X tiene {matriz.shape[1]} columnas y el autoencoder espera {len(columnas)}.")
        meta = None
        columnas = list(columnas) if columnas is not None else list(range(matriz.shape[1]))
    if not np.isfinite(matriz).all():
        raise ValueError("X tiene NaN o infinitos: límpialos antes (p. ej. con limpiar_nan).")
    return matriz, meta, list(columnas)


def _como_salida(Z, meta):
    """Z como array, o como DataFrame con los metadatos si la entrada era un DataFrame."""
    if meta is None:
        return Z
    df = pd.DataFrame(Z, columns=[f"z_{j}" for j in range(Z.shape[1])])
    return pd.concat([meta, df], axis=1)


def _red(torch, d, dim_latente, capas_ocultas):
    """Encoder d -> ocultas -> latente (lineal) y decoder espejo latente -> ocultas -> d."""
    nn = torch.nn
    tam = [d] + list(capas_ocultas) + [dim_latente]

    def bloque(dims):
        capas = []
        for i in range(len(dims) - 1):
            capas.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:          # sin activación en la salida (latente o reconstrucción)
                capas.append(nn.ReLU())
        return nn.Sequential(*capas)

    return nn.ModuleDict({"encoder": bloque(tam), "decoder": bloque(tam[::-1])})


def entrenar_autoencoder(X, dim_latente, capas_ocultas=None, estandarizar=True, epocas=500,
                         paciencia=20, lr=1e-3, weight_decay=0.0, tam_lote=64, validacion=0.1,
                         semilla=42, dispositivo=None, verbose=True):
    """Entrena un autoencoder sobre X y devuelve su espacio latente.

    Parameters
    ----------
    X : array (n_muestras, n_caracteristicas), DataFrame o dict {nombre: matriz}
        Matriz de características; la dimensión de entrada es su número de
        columnas. Con un DataFrame se usan todas las columnas salvo ``id``,
        ``ruta`` y ``frame``, que se conservan en la salida. Sin NaN.
        Con un dict (p. ej. ``{"capa_0": df, ..., "capa_12": df}``) se entrena
        un autoencoder independiente por cada matriz, con los mismos
        parámetros, y cada valor del resultado es un dict con las mismas claves.
    dim_latente : int
        Dimensión del espacio latente (menor que la de entrada).
    capas_ocultas : list de int, opcional
        Tamaños de las capas ocultas del encoder (el decoder es su espejo),
        p. ej. ``[256, 64]`` para 768 -> 256 -> 64 -> latente. Por defecto una
        capa con la media geométrica de la entrada y el latente
        (768 y 32 -> 157). ``[]``: encoder lineal (equivalente a PCA).
    estandarizar : bool
        Si True, estandariza cada característica (media 0, desviación 1) con
        los datos de X antes de entrenar; ``codificar`` aplica la misma
        transformación a datos nuevos.
    epocas : int
        Máximo de épocas.
    paciencia : int
        Detiene el entrenamiento si el error de validación no mejora en
        ``paciencia`` épocas, y se queda con los pesos de la mejor época.
    lr, weight_decay : float
        Tasa de aprendizaje y regularización L2 de Adam.
    tam_lote : int
        Tamaño del lote (mini-batch).
    validacion : float
        Fracción de filas de X (al azar) usada para la parada temprana.
        0: sin validación, entrena todas las ``epocas``.
    semilla : int
        Fija la inicialización, la partición y el orden de los lotes.
    dispositivo : str, opcional
        ``"cuda"`` o ``"cpu"``; por defecto GPU si hay.
    verbose : bool
        Imprime el progreso cada 25 épocas y el resumen.

    Returns
    -------
    dict
        ``"latente"``: Z, array ``(n_muestras, dim_latente)``; con un DataFrame,
        DataFrame con los metadatos y columnas ``z_0 ... z_<dim_latente-1>``.
        ``"autoencoder"``: lo necesario para :func:`codificar` (red, escalador,
        columnas, dispositivo).
        ``"historial"``: DataFrame por época con ``perdida_entrenamiento`` y
        ``perdida_validacion`` (MSE en el espacio estandarizado).
        ``"mejor_epoca"``, ``"error_reconstruccion"``: época elegida y su MSE
        de validación (de entrenamiento si ``validacion=0``).
        Con un dict en X: ``{"latente": {nombre: Z}, "autoencoder": {nombre: ...},
        ...}``.
    """
    if isinstance(X, dict):
        if not X:
            raise ValueError("X está vacío.")
        parametros = dict(capas_ocultas=capas_ocultas, estandarizar=estandarizar, epocas=epocas,
                          paciencia=paciencia, lr=lr, weight_decay=weight_decay,
                          tam_lote=tam_lote, validacion=validacion, semilla=semilla,
                          dispositivo=dispositivo, verbose=verbose)
        por_capa = {}
        for nombre, matriz in X.items():
            if verbose:
                print(f"--- {nombre} ---")
            por_capa[nombre] = entrenar_autoencoder(matriz, dim_latente, **parametros)
        claves = ("latente", "autoencoder", "historial", "mejor_epoca", "error_reconstruccion")
        return {k: {nombre: r[k] for nombre, r in por_capa.items()} for k in claves}

    torch = _importar_torch()
    matriz, meta, columnas = _separar(X)
    n, d = matriz.shape

    dim_latente = int(dim_latente)
    if not 1 <= dim_latente < d:
        raise ValueError(f"dim_latente debe estar entre 1 y {d - 1} (la entrada tiene {d}).")
    if capas_ocultas is None:
        capas_ocultas = [int(round(np.sqrt(d * dim_latente)))]
    if not 0 <= validacion < 1:
        raise ValueError("validacion debe estar en [0, 1).")
    n_val = int(round(n * validacion))
    if validacion > 0 and (n_val < 1 or n - n_val < 1):
        raise ValueError(f"Con {n} muestras no se puede separar validacion={validacion}.")

    if dispositivo is None:
        dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    dispositivo = torch.device(dispositivo)

    escalador = StandardScaler().fit(matriz) if estandarizar else None
    Xs = escalador.transform(matriz).astype(np.float32) if estandarizar else matriz

    rng = np.random.default_rng(semilla)
    orden = rng.permutation(n)
    idx_val, idx_ent = orden[:n_val], orden[n_val:]
    X_ent = torch.from_numpy(Xs[idx_ent]).to(dispositivo)
    X_val = torch.from_numpy(Xs[idx_val]).to(dispositivo) if n_val else None

    torch.manual_seed(semilla)
    red = _red(torch, d, dim_latente, capas_ocultas).to(dispositivo)
    optimizador = torch.optim.Adam(red.parameters(), lr=lr, weight_decay=weight_decay)
    mse = torch.nn.MSELoss()
    generador = torch.Generator().manual_seed(semilla)

    def reconstruir(x):
        return red["decoder"](red["encoder"](x))

    historial, mejor, mejor_epoca, mejor_estado, sin_mejora = [], np.inf, 0, None, 0
    for epoca in range(1, epocas + 1):
        red.train()
        perm = torch.randperm(len(X_ent), generator=generador).to(dispositivo)
        suma = 0.0
        for i in range(0, len(X_ent), tam_lote):
            lote = X_ent[perm[i:i + tam_lote]]
            optimizador.zero_grad()
            perdida = mse(reconstruir(lote), lote)
            perdida.backward()
            optimizador.step()
            suma += perdida.item() * len(lote)
        p_ent = suma / len(X_ent)

        red.eval()
        with torch.no_grad():
            p_val = mse(reconstruir(X_val), X_val).item() if n_val else np.nan
        historial.append({"epoca": epoca, "perdida_entrenamiento": p_ent, "perdida_validacion": p_val})

        criterio = p_val if n_val else p_ent
        if criterio < mejor:
            mejor, mejor_epoca, sin_mejora = criterio, epoca, 0
            mejor_estado = {k: v.detach().clone() for k, v in red.state_dict().items()}
        else:
            sin_mejora += 1

        if verbose and (epoca == 1 or epoca % 25 == 0):
            print(f"Época {epoca:4d} | entrenamiento {p_ent:.4f} | validación {p_val:.4f}")
        if n_val and sin_mejora >= paciencia:
            break

    red.load_state_dict(mejor_estado)
    red.eval()

    autoencoder = {
        "red": red,
        "escalador": escalador,
        "columnas": columnas,
        "dispositivo": dispositivo,
        "dim_latente": dim_latente,
        "arquitectura": [d] + list(capas_ocultas) + [dim_latente],
    }
    if verbose:
        arq = " -> ".join(map(str, autoencoder["arquitectura"]))
        print(f"Autoencoder {arq} | mejor época {mejor_epoca}/{len(historial)} | "
              f"MSE {'validación' if n_val else 'entrenamiento'} {mejor:.4f}")

    return {
        "latente": codificar(autoencoder, X),
        "autoencoder": autoencoder,
        "historial": pd.DataFrame(historial),
        "mejor_epoca": mejor_epoca,
        "error_reconstruccion": mejor,
    }


def codificar(autoencoder, X):
    """Lleva X al espacio latente de un autoencoder ya entrenado.

    Parameters
    ----------
    autoencoder : dict
        ``entrenar_autoencoder(...)["autoencoder"]``: un autoencoder, o un dict
        {nombre: autoencoder} si se entrenó con un dict.
    X : array, DataFrame o dict {nombre: matriz}
        Mismas características (y, en un DataFrame, mismos nombres de
        columna) que los datos de entrenamiento. Se estandariza con el
        escalador del entrenamiento. Con autoencoders por capa, un dict con
        las mismas claves.

    Returns
    -------
    array ``(n_muestras, dim_latente)`` o DataFrame (metadatos + ``z_*``);
    con autoencoders por capa, dict {nombre: Z}.
    """
    if "red" not in autoencoder:                    # un autoencoder por capa
        if not isinstance(X, dict):
            raise TypeError("Con autoencoders por capa, X debe ser un dict {nombre: matriz}.")
        faltan = set(autoencoder) - set(X)
        sobran = set(X) - set(autoencoder)
        if faltan or sobran:
            raise ValueError(f"Las claves de X no coinciden con las de los autoencoders "
                             f"(faltan {sorted(faltan)}, sobran {sorted(sobran)}).")
        return {nombre: codificar(autoencoder[nombre], X[nombre]) for nombre in autoencoder}
    if isinstance(X, dict):
        raise TypeError("X es un dict pero el autoencoder es uno solo: pasa una matriz.")

    torch = _importar_torch()
    columnas = autoencoder["columnas"] if isinstance(X, pd.DataFrame) else None
    matriz, meta, cols = _separar(X, columnas)
    if len(cols) != len(autoencoder["columnas"]):
        raise ValueError(f"X tiene {len(cols)} características y el autoencoder espera "
                         f"{len(autoencoder['columnas'])}.")
    if autoencoder["escalador"] is not None:
        matriz = autoencoder["escalador"].transform(matriz).astype(np.float32)

    red = autoencoder["red"]
    red.eval()
    with torch.no_grad():
        Z = red["encoder"](torch.from_numpy(matriz).to(autoencoder["dispositivo"]))
    return _como_salida(Z.cpu().numpy(), meta)
