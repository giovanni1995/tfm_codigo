"""
utils.py — Funciones comunes del pipeline del TFM
"Pronóstico de saturación de PRB en la red LTE de CNT EP (DMQ)".

El notebook pipeline_tfm.ipynb solo llama a estas funciones. Así la limpieza,
la partición, las reglas de alerta y las métricas son las mismas para todos los
modelos (entorno común, apartado 3.3.3).

Contenido
    1. Parámetros del estudio (Tabla 4, reglas de CNT EP, feriados)
    2. Datos: carga, limpieza (Fase 3) y anonimización
    3. Análisis exploratorio
    4. Modelos de referencia: ingenuo estacional, regresión lineal y Prophet
    5. Validación de origen móvil (walk-forward)
    6. Reglas de alerta y episodios
    7. Métricas de error (MAE, RMSE, MASE) y de alertas (Tabla 3)
    8. Gráficas
    9. Objetivos, figuras comparativas y reproducibilidad
   10. Revisión del director (dic. 2026): reglas con nombre, calibración en validación,
       figuras nuevas, explicabilidad de todos los modelos, regímenes y esquema final
"""
from __future__ import annotations

import os
import time
import logging
import warnings

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

warnings.filterwarnings("ignore", category=FutureWarning)

# =============================================================================
# 1. PARÁMETROS DEL ESTUDIO
# =============================================================================
INI = pd.Timestamp("2025-01-01")          # inicio del periodo de estudio
FIN = pd.Timestamp("2026-06-30")          # fin del periodo de estudio
FIN_TRAIN = pd.Timestamp("2025-09-30")    # Tabla 4
FIN_VAL = pd.Timestamp("2025-12-31")      # Tabla 4
CAMBIO_NIVEL = pd.Timestamp("2025-10-14")  # salto detectado en el EDA (apartado 4.2.3)

HORIZONTES = (30, 60)
M_ESTACIONAL = 7                           # periodo semanal (MASE e ingenuo)

# Reglas de alerta usadas en el TFM (apartado 3.3.1): adaptación de las de CNT EP, que fija la roja en el 85 %
UMBRALES = {"DL": {"planificacion": 70, "accion": 80},
            "UL": {"planificacion": 60, "accion": 75}}
DIAS_REGLA = {"planificacion": 30, "accion": 15}
TIPO_DIAS = "días"   # la celda de días laborables del notebook lo cambia a "días laborables"
PENDIENTE_MIN = 5.0                        # p.p. por mes (solo alerta de planificación)
ALERTAS = ("planificacion", "accion")
GRACIA = 7      # días bajo el umbral que no cierran una alerta activa (pendiente de decidir)
NOMBRE_ALERTA = {"planificacion": "Planificación", "accion": "Acción inmediata"}

# Feriados nacionales de Ecuador con el día efectivo de descanso (traslados incluidos).
# Fuente: calendario oficial publicado por el Gobierno (ver notebook); contrastado con
# las caídas de tráfico del propio dataset. El 31/12 no es feriado, pero se comporta como tal.
FERIADOS = pd.DataFrame([
    ("2025-01-01", "Año Nuevo"), ("2025-01-02", "Año Nuevo"), ("2025-01-03", "Año Nuevo"),
    ("2025-03-03", "Carnaval"), ("2025-03-04", "Carnaval"),
    ("2025-04-18", "Viernes Santo"),
    ("2025-05-02", "Día del Trabajo"),
    ("2025-05-23", "Batalla de Pichincha"),
    ("2025-08-11", "Primer Grito de Independencia"),
    ("2025-10-10", "Independencia de Guayaquil"),
    ("2025-11-03", "Independencia de Cuenca"), ("2025-11-04", "Día de Difuntos"),
    ("2025-12-25", "Navidad"), ("2025-12-31", "Fin de año"),
    ("2026-01-01", "Año Nuevo"), ("2026-01-02", "Año Nuevo"),
    ("2026-02-16", "Carnaval"), ("2026-02-17", "Carnaval"),
    ("2026-04-03", "Viernes Santo"),
    ("2026-04-30", "Día del Trabajo"), ("2026-05-01", "Día del Trabajo"),
    ("2026-05-25", "Batalla de Pichincha"),
    ("2026-08-10", "Primer Grito de Independencia"),
    ("2026-10-09", "Independencia de Guayaquil"),
    ("2026-11-02", "Día de Difuntos"), ("2026-11-03", "Independencia de Cuenca"),
    ("2026-12-25", "Navidad"), ("2026-12-31", "Fin de año"),
], columns=["ds", "holiday"]).assign(ds=lambda d: pd.to_datetime(d.ds))

# Colores de las figuras (mismos en todo el capítulo 4)
COL = {"real": "#0b0b0b", "naive": "#8a8983", "lineal": "#eb6834", "prophet": "#2a78d6",
       "xgboost": "#1baa7d", "tcn": "#9b59b6", "patchtst": "#c0392b",
       "DL": "#2a78d6", "UL": "#eb6834", "planificacion": "#eda100", "accion": "#e34948"}
TXT2, GRID = "#52514e", "#e6e5e1"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID,
                     "axes.labelcolor": TXT2, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6})


def origenes(h: int) -> list[pd.Timestamp]:
    """Orígenes del walk-forward: último día de cada mes desde dic. 2025 cuyo horizonte
    completo cae dentro del periodo de prueba (6 orígenes a 30 días, 5 a 60)."""
    todos = pd.date_range(FIN_VAL, FIN, freq="ME")
    return [t for t in todos if t + pd.Timedelta(days=h) <= FIN]


def origenes_validacion(h: int) -> list[pd.Timestamp]:
    """Orígenes dentro del periodo de validación (fin de mes desde el 30/09/2025) cuyo horizonte
    completo cae dentro de la validación: 30/09, 31/10 y 30/11 a 30 días; 30/09 y 31/10 a 60.
    Sirven para tomar decisiones (calibración del umbral) sin mirar nunca la prueba."""
    todos = pd.date_range(FIN_TRAIN, FIN_VAL, freq="ME")
    return [t for t in todos if t + pd.Timedelta(days=h) <= FIN_VAL]


def conjunto(fecha: pd.Timestamp) -> str:
    if fecha <= FIN_TRAIN:
        return "entrenamiento"
    return "validación" if fecha <= FIN_VAL else "prueba"


# =============================================================================
# 2. DATOS
# =============================================================================
COL_DL, COL_UL = "resource_block_utilizing_rate_dl", "resource_block_utilizing_rate_ul"


def cargar_crudo(ruta: str) -> pd.DataFrame:
    """Lee el parquet (o el csv si no hay parquet) exportado del gestor de red."""
    if ruta.endswith(".parquet") and os.path.exists(ruta):
        df = pd.read_parquet(ruta)
    else:
        df = pd.read_csv(ruta.replace(".parquet", ".csv"), low_memory=False)
    df["fecha"] = pd.to_datetime(df["fecha"])
    return df


def describir(df: pd.DataFrame) -> dict:
    """Cifras del apartado 4.2.1."""
    est = df[(df.fecha >= INI) & (df.fecha <= FIN)]
    n_dia = est.groupby("fecha").cellID.nunique()
    faltan = pd.date_range(INI, FIN).difference(n_dia.index)
    return {
        "filas_fichero": len(df),
        "fechas_fichero": f"{df.fecha.min().date()} a {df.fecha.max().date()}",
        "filas_estudio": len(est),
        "dias_con_datos": int(n_dia.size),
        "dias_calendario": len(pd.date_range(INI, FIN)),
        "dias_sin_datos": [str(d.date()) for d in faltan],
        "dias_cobertura_parcial": {str(k.date()): int(v) for k, v in n_dia[n_dia < 0.9 * n_dia.median()].items()},
        "celdas": est.cellID.nunique(),
        "sitios": est.siteID.nunique(),
        "celdas_por_sitio_mediana": float(est.groupby("siteID").cellID.nunique().median()),
        "small_cells": int(es_small(est).groupby(est.cellID).first().sum()),
        "filas_columnas_desplazadas": int(df["CANTON"].isna().sum()) if "CANTON" in df else 0,
    }


def es_small(df: pd.DataFrame) -> pd.Series:
    return df["nombre_eNB"].astype(str).str.upper().str.contains("LAMP|EASYMACRO|SMALL")


def rellenar(W: pd.DataFrame, max_hueco: int = 3, metodo: str = "lineal_semanal") -> pd.DataFrame:
    """Rellena los huecos de hasta `max_hueco` días.
    - "lineal": interpolación lineal entre el día anterior y el siguiente al hueco.
    - "lineal_semanal": media entre la interpolación lineal y el valor del mismo día de la
      semana anterior (si existe). Combina la tendencia local con el ciclo semanal; en la
      comparación de la sección 2 es el método con menor error."""
    lineal = W.interpolate(limit=max_hueco, limit_area="inside")
    if metodo == "lineal":
        return lineal
    hueco = W.isna() & lineal.notna()
    semana = W.shift(7)
    combinado = ((lineal + semana) / 2).where(semana.notna(), lineal)
    return W.where(~hueco, combinado)


def limpiar(df: pd.DataFrame, max_hueco: int = 3, min_dias: int = 183, metodo_relleno: str = "lineal_semanal"):
    """Limpieza de la Fase 3.

    - Faltantes: nulos, PRB = 0, PRB > 100 % y días de avería (tráfico DL = 0 y PRB <= 1,5 %).
    - Huecos de hasta `max_hueco` días: relleno con `rellenar()` (por defecto, interpolación
      lineal combinada con el mismo día de la semana anterior).
    - Se excluyen las celdas con huecos mayores o con menos de `min_dias` días de histórico.
    - Anonimización: cellID -> C0001…, siteID -> S001…

    Devuelve (limpio, celdas, calidad, mapeo):
        limpio  : formato largo [celda, sitio, fecha, prb_dl, prb_ul, es_small] (solo celdas válidas)
        celdas  : una fila por celda con días, hueco máximo, motivo de exclusión
        calidad : recuentos de la Tabla 6
        mapeo   : correspondencia código ↔ identificador real (NO subir a GitHub)
    """
    d = df[(df.fecha >= INI) & (df.fecha <= FIN)].copy()
    dl, ul = d[COL_DL], d[COL_UL]
    averia = (d["DL_Traffic_Volume_MB"] == 0) & (dl > 0) & (dl <= 1.5)
    calidad = {
        "nulos": int((dl.isna() & ul.isna()).sum()),
        "ceros": int((dl == 0).sum()),
        "mayor_100": int((dl > 100).sum()),
        "averias": int(averia.sum()),
    }
    d["prb_dl"] = dl.mask((dl == 0) | (dl > 100) | averia)
    d["prb_ul"] = ul.mask((ul == 0) | (ul > 100) | averia)
    calidad["faltantes"] = int(d.prb_dl.isna().sum())
    calidad["faltantes_pct"] = round(d.prb_dl.isna().mean() * 100, 2)

    fechas = pd.date_range(INI, FIN)
    W = {k: d.pivot_table(index="fecha", columns="cellID", values=f"prb_{k.lower()}", aggfunc="mean")
            .reindex(fechas) for k in ("DL", "UL")}

    filas = []
    for c in W["DL"].columns:
        s = W["DL"][c]
        fv, lv = s.first_valid_index(), s.last_valid_index()
        if fv is None:
            filas.append((c, 0, 999, 0)); continue
        tramo = s.loc[fv:lv].isna().astype(int)
        hueco = int(tramo.groupby((tramo.diff() != 0).cumsum()).sum().max())
        filas.append((c, int(s.loc[fv:lv].notna().sum()), hueco, int(tramo.sum())))
    celdas = pd.DataFrame(filas, columns=["cellID", "dias", "max_hueco", "dias_faltantes"]).set_index("cellID")
    info = d.groupby("cellID").agg(siteID=("siteID", "first"), nombre=("nombre_eNB", "first"))
    celdas = celdas.join(info)
    celdas["es_small"] = celdas.nombre.astype(str).str.upper().str.contains("LAMP|EASYMACRO|SMALL")
    celdas["motivo"] = np.select([celdas.max_hueco > max_hueco, celdas.dias < min_dias],
                                 [f"hueco > {max_hueco} días", f"< {min_dias} días"], "válida")
    validas = celdas.index[celdas.motivo == "válida"]

    calidad.update({
        "celdas_hueco": int((celdas.max_hueco > max_hueco).sum()),
        "celdas_corta": int((celdas.dias < min_dias).sum()),
        "celdas_excluidas": int((celdas.motivo != "válida").sum()),
        "celdas_validas": int(len(validas)),
        "valores_interpolados": int(celdas.loc[validas, "dias_faltantes"].sum()),
        "small_validas": int(celdas.loc[validas, "es_small"].sum()),
        "small_excluidas": int(celdas.loc[celdas.motivo != "válida", "es_small"].sum()),
    })

    # Anonimización
    mapeo = pd.DataFrame({"cellID": sorted(validas)})
    mapeo["celda"] = [f"C{i:04d}" for i in range(1, len(mapeo) + 1)]
    sitios = sorted(celdas.loc[validas, "siteID"].unique())
    cod_sitio = {s: f"S{i:03d}" for i, s in enumerate(sitios, 1)}
    mapeo["siteID"] = celdas.loc[mapeo.cellID, "siteID"].values
    mapeo["sitio"] = mapeo.siteID.map(cod_sitio)
    m = mapeo.set_index("cellID")

    partes = []
    for k in ("DL", "UL"):
        antes = W[k][validas]
        w = rellenar(antes, max_hueco, metodo_relleno)
        partes.append(w.stack().rename(f"prb_{k.lower()}"))
        partes.append((antes.isna() & w.notna()).stack().rename(f"imp_{k.lower()}"))
    limpio = pd.concat(partes, axis=1).reset_index().rename(columns={"level_0": "fecha"})
    limpio = limpio[limpio.prb_dl.notna() | limpio.prb_ul.notna()]
    limpio["celda"] = limpio.cellID.map(m.celda)
    limpio["sitio"] = limpio.cellID.map(m.sitio)
    limpio["es_small"] = limpio.cellID.map(celdas.es_small)
    limpio = limpio[["celda", "sitio", "fecha", "prb_dl", "prb_ul", "imp_dl", "imp_ul", "es_small"]].sort_values(["celda", "fecha"])
    return limpio.reset_index(drop=True), celdas, calidad, mapeo


def matriz(limpio: pd.DataFrame, enlace: str = "DL") -> pd.DataFrame:
    """Formato ancho: filas = días (calendario completo), columnas = celdas."""
    return (limpio.pivot(index="fecha", columns="celda", values=f"prb_{enlace.lower()}")
            .reindex(pd.date_range(INI, FIN)))


def mascara_real(limpio: pd.DataFrame, enlace: str = "DL") -> pd.DataFrame:
    """True donde el valor es una medida real (no interpolada). Sirve para calcular el error
    solo contra datos reales."""
    col = f"imp_{enlace.lower()}"
    if col not in limpio:
        return matriz(limpio, enlace).notna()
    imp = (limpio.pivot(index="fecha", columns="celda", values=col)
           .reindex(pd.date_range(INI, FIN)).fillna(True).astype(bool))
    return ~imp & matriz(limpio, enlace).notna()


def comparar_imputacion(Y: pd.DataFrame, real: pd.DataFrame, n: int = 20000, semilla: int = 42) -> pd.DataFrame:
    """Elige el método de relleno con datos, no a ojo: se ocultan valores reales en huecos
    artificiales de 1, 2 y 3 días, se rellenan con cada método y se mide el error frente al
    valor verdadero (MAE en p.p.)."""
    V, Rm = Y.values, real.reindex_like(Y).fillna(False).values
    T, N = V.shape
    rng = np.random.default_rng(semilla)
    filas = []
    for L in (1, 2, 3):
        t = rng.integers(7, T - L - 1, n)
        j = rng.integers(0, N, n)
        ok = Rm[t - 1, j] & Rm[t + L, j]
        for k in range(L):
            ok &= Rm[t + k, j] & Rm[t + k - 7, j]
        t, j = t[ok], j[ok]
        antes, despues = V[t - 1, j], V[t + L, j]
        for k in range(L):
            verdad = V[t + k, j]
            semana = V[t + k - 7, j]
            lineal = antes + (despues - antes) * (k + 1) / (L + 1)
            metodos = {"Interpolación lineal": lineal, "Último valor (ffill)": antes,
                       "Mismo día semana anterior": semana, "Media lineal + semana anterior": (lineal + semana) / 2}
            for m, est in metodos.items():
                filas.append((L, m, np.abs(est - verdad)))
    out = {}
    for L, m, e in filas:
        out.setdefault((m, L), []).append(e)
    tabla = pd.Series({k: np.concatenate(v).mean() for k, v in out.items()}).unstack()
    tabla.columns = [f"hueco de {c} día{'s' if c > 1 else ''}" for c in tabla.columns]
    tabla["media"] = tabla.mean(axis=1)
    return tabla.sort_values("media").round(3)


# =============================================================================
# 3. ANÁLISIS EXPLORATORIO
# =============================================================================
def resumen_eda(Y: pd.DataFrame, small: pd.Series | None = None) -> dict:
    """Cifras del apartado 4.2.3. `small`: Serie booleana indexada por celda (es small cell)."""
    v = Y.stack()
    med = Y.median()
    sem = v.groupby(v.index.get_level_values(0).dayofweek).mean()
    acf = {k: float(Y.apply(lambda c: c.autocorr(k)).median()) for k in (1, M_ESTACIONAL)}
    diario = Y.mean(axis=1)
    var_fer = []
    for f in FERIADOS.ds[(FERIADOS.ds >= INI) & (FERIADOS.ds <= FIN) & (FERIADOS.holiday != "Fin de año")]:
        ref = diario.reindex([f + pd.Timedelta(days=k) for k in (-14, -7, 7, 14)]).mean()
        var_fer.append((diario.get(f) / ref - 1) * 100)
    crec = {m: (Y.loc[f"2026-{m:02d}"].stack().mean(), Y.loc[f"2025-{m:02d}"].stack().mean()) for m in range(1, 7)}
    return {
        "media": v.mean(), "mediana": v.median(), "p95": v.quantile(.95),
        "celdas_med_<10": int((med < 10).sum()), "celdas_med_>50": int((med > 50).sum()),
        "celdas_med_>70": int((med > 70).sum()),
        "semana": sem.round(2).to_dict(), "acf": acf,
        "feriados_var_media": float(np.nanmean(var_fer)), "feriados_var_rango": (float(np.nanmin(var_fer)), float(np.nanmax(var_fer))),
        "media_mensual_2025_2026": {m: (round(b, 1), round(a, 1)) for m, (a, b) in crec.items()},
        "crecimiento_pp": {m: round(a - b, 2) for m, (a, b) in crec.items()},
        **({"mediana_small": float(med[small[small].index.intersection(med.index)].median()),
            "mediana_macro": float(med[small[~small].index.intersection(med.index)].median())} if small is not None else {}),
    }


def salto_nivel(df_crudo: pd.DataFrame, fecha=CAMBIO_NIVEL) -> pd.DataFrame:
    """Mismo día de la semana antes y después del cambio de nivel (índice 100 = dos semanas previas)."""
    cols = [COL_DL, "DL_Traffic_Volume_MB", "users_max"]
    d = df_crudo[(df_crudo.fecha >= fecha - pd.Timedelta(days=15)) & (df_crudo.fecha <= fecha + pd.Timedelta(days=10))]
    g = d.groupby("fecha")[cols].median()
    base = g.loc[: fecha - pd.Timedelta(days=1)].mean()
    out = (g / base * 100).round(0)
    out.columns = ["PRB DL", "Tráfico DL", "Usuarios máx."]
    return out


def cambio_nivel_por_celda(df_crudo: pd.DataFrame, fecha=CAMBIO_NIVEL) -> dict:
    """Mismas celdas, dos semanas antes y dos después del cambio (sin la semana del feriado
    del 10/10 ni la propia fecha): cuánto sube cada indicador y si la subida del PRB
    acompaña a la de usuarios y tráfico."""
    antes = df_crudo[(df_crudo.fecha >= fecha - pd.Timedelta(days=15)) & (df_crudo.fecha <= fecha - pd.Timedelta(days=2))]
    despues = df_crudo[(df_crudo.fecha >= fecha + pd.Timedelta(days=1)) & (df_crudo.fecha <= fecha + pd.Timedelta(days=14))]
    cols = [COL_DL, COL_UL, "DL_Traffic_Volume_MB", "users_max"]
    r = (despues.groupby("cellID")[cols].median() / antes.groupby("cellID")[cols].median())
    r = r.replace([np.inf, -np.inf], np.nan).dropna()
    mb_pp = lambda d: (d.DL_Traffic_Volume_MB / d[COL_DL]).replace([np.inf, -np.inf], np.nan).median()
    lr = np.log(r)
    return {
        "celdas": len(r),
        "ratio_prb_dl": round(r[COL_DL].median(), 3), "ratio_prb_ul": round(r[COL_UL].median(), 3),
        "ratio_trafico": round(r.DL_Traffic_Volume_MB.median(), 3), "ratio_usuarios": round(r.users_max.median(), 3),
        "pct_celdas_prb_sube_10": round((r[COL_DL] > 1.1).mean() * 100, 1),
        "corr_prb_usuarios": round(lr[COL_DL].corr(lr.users_max), 2),
        "corr_prb_trafico": round(lr[COL_DL].corr(lr.DL_Traffic_Volume_MB), 2),
        "mb_por_punto_prb_antes": round(mb_pp(antes), 0), "mb_por_punto_prb_despues": round(mb_pp(despues), 0),
        "variacion_mb_por_punto_prb_pct": round((mb_pp(despues) / mb_pp(antes) - 1) * 100, 1),
    }


# =============================================================================
# 4. MODELOS DE REFERENCIA
#    Interfaz común: f(Y_hist, h) -> DataFrame (h filas desde t0+1, columnas = celdas)
#    Y_hist: matriz ancha con la historia hasta t0 incluido.
# =============================================================================
def _fechas_futuras(Y_hist, h):
    return pd.date_range(Y_hist.index[-1] + pd.Timedelta(days=1), periods=h)


def naive_estacional(Y_hist: pd.DataFrame, h: int) -> pd.DataFrame:
    """ŷ(t0+k) = y(t0+k-7·⌈k/7⌉): repite la última semana observada."""
    ult = Y_hist.iloc[-M_ESTACIONAL:].values
    reps = int(np.ceil(h / M_ESTACIONAL))
    vals = np.tile(ult, (reps, 1))[:h]
    return pd.DataFrame(vals, index=_fechas_futuras(Y_hist, h), columns=Y_hist.columns)


def _diseno(fechas: pd.DatetimeIndex, t_ini=INI) -> np.ndarray:
    """Variables de la regresión lineal: tendencia, día de la semana, feriado y cambio de nivel."""
    t = (fechas - t_ini).days.values.astype(float)
    dow = np.eye(7)[fechas.dayofweek][:, 1:]                  # lunes = referencia
    fer = fechas.isin(FERIADOS.ds).astype(float)[:, None]
    cambio = (fechas >= CAMBIO_NIVEL).astype(float)[:, None]
    return np.column_stack([t, dow, fer, cambio])


def regresion_lineal(Y_hist: pd.DataFrame, h: int) -> pd.DataFrame:
    """Regresión lineal por celda (scikit-learn), ajustada con toda la historia hasta t0."""
    from sklearn.linear_model import LinearRegression
    fut = _fechas_futuras(Y_hist, h)
    X, Xf = _diseno(Y_hist.index), _diseno(fut)
    if Y_hist.index.min() > CAMBIO_NIVEL or Y_hist.index.max() < CAMBIO_NIVEL:
        X, Xf = X[:, :-1], Xf[:, :-1]
    out = np.full((h, Y_hist.shape[1]), np.nan)
    for j, c in enumerate(Y_hist.columns):
        y = Y_hist[c].values
        ok = ~np.isnan(y)
        if ok.sum() < 2 * M_ESTACIONAL:
            continue
        Xc = X[ok]
        usar = Xc.std(axis=0) > 0                              # p. ej. celda que nace después del cambio
        lr = LinearRegression().fit(Xc[:, usar], y[ok])
        out[:, j] = lr.predict(Xf[:, usar])
    return pd.DataFrame(np.clip(out, 0, 100), index=fut, columns=Y_hist.columns)


def prophet_modelo(Y_hist: pd.DataFrame, h: int, changepoint_prior_scale: float = 0.05,
                   progreso: bool = True) -> pd.DataFrame:
    """Prophet por celda (Taylor & Letham, 2018): tendencia lineal, estacionalidad semanal,
    feriados de Ecuador y un regresor escalón para el cambio de nivel del 14/10/2025."""
    from prophet import Prophet
    for nombre in ("prophet", "cmdstanpy"):
        logging.getLogger(nombre).setLevel(logging.ERROR)
    logging.getLogger("cmdstanpy").disabled = True      # quita los mensajes "Chain [1] …"
    fut = _fechas_futuras(Y_hist, h)
    out = np.full((h, Y_hist.shape[1]), np.nan)
    t_ini = time.time()
    for j, c in enumerate(Y_hist.columns):
        s = Y_hist[c].dropna()
        if len(s) < 2 * M_ESTACIONAL:
            continue
        df = pd.DataFrame({"ds": s.index, "y": s.values})
        df["cambio_nivel"] = (df.ds >= CAMBIO_NIVEL).astype(float)
        usar_cambio = 0 < df.cambio_nivel.mean() < 1
        m = Prophet(yearly_seasonality=False, weekly_seasonality=True, daily_seasonality=False,
                    holidays=FERIADOS, changepoint_prior_scale=changepoint_prior_scale)
        if usar_cambio:
            m.add_regressor("cambio_nivel", standardize=False)
        m.fit(df)
        f = pd.DataFrame({"ds": fut})
        f["cambio_nivel"] = 1.0
        out[:, j] = m.predict(f)["yhat"].values
        if progreso and (j + 1) % 100 == 0:
            print(f"    {j + 1}/{Y_hist.shape[1]} celdas · {time.time() - t_ini:.0f} s")
    return pd.DataFrame(np.clip(out, 0, 100), index=fut, columns=Y_hist.columns)


MODELOS_REFERENCIA = {"naive": naive_estacional, "lineal": regresion_lineal, "prophet": prophet_modelo}


# =============================================================================
# 5. VALIDACIÓN DE ORIGEN MÓVIL (walk-forward)
# =============================================================================
def walk_forward(Y: pd.DataFrame, modelo, nombre: str, enlace: str = "DL",
                 periodo: str = "prueba") -> pd.DataFrame:
    """En cada origen t0 se reentrena con toda la historia hasta t0 (ventana expansiva) y se
    predice el horizonte más largo posible; el horizonte de 30 días son los 30 primeros días
    de esa predicción.

    periodo = "prueba"     → orígenes de prueba (dic. 2025 a may. 2026), los de la evaluación.
    periodo = "validacion" → orígenes de validación (sep. a nov. 2025), para la calibración.

    Devuelve el formato común de predicciones:
        modelo, enlace, celda, origen, fecha, horizonte, y_pred
    """
    lista = origenes if periodo == "prueba" else origenes_validacion
    filas, segundos = [], []
    for t0 in lista(min(HORIZONTES)):
        h_max = max(h for h in HORIZONTES if t0 in lista(h))
        t = time.time()
        P = modelo(Y.loc[:t0], h_max)
        segundos.append(time.time() - t)
        for h in HORIZONTES:
            if t0 not in lista(h):
                continue
            larga = P.iloc[:h].stack().rename("y_pred").reset_index()
            larga.columns = ["fecha", "celda", "y_pred"]
            larga["horizonte"] = h
            filas.append(larga.assign(origen=t0))
        print(f"  {nombre} {enlace} · origen {t0.date()} · {time.time() - t:.1f} s")
    out = pd.concat(filas, ignore_index=True)
    out.insert(0, "enlace", enlace)
    out.insert(0, "modelo", nombre)
    if periodo == "prueba":                       # el coste del 4.7 se mide con los orígenes de prueba
        registrar_tiempo(nombre, enlace, segundos, Y.shape[1])
    return out[["modelo", "enlace", "celda", "origen", "fecha", "horizonte", "y_pred"]]


RUTA_TIEMPOS = os.path.join("resultados", "tiempos.json")


def registrar_tiempo(nombre, enlace, segundos, n_celdas):
    """Guarda el tiempo de entrenamiento + predicción de cada modelo (coste para el 4.7)."""
    import json
    datos = {}
    if os.path.exists(RUTA_TIEMPOS):
        datos = json.load(open(RUTA_TIEMPOS, encoding="utf-8"))
    datos[f"{nombre}_{enlace}"] = {"modelo": nombre, "enlace": enlace, "celdas": int(n_celdas),
                                   "origenes": len(segundos), "segundos_total": round(sum(segundos), 1),
                                   "segundos_por_origen": round(float(np.mean(segundos)), 1)}
    os.makedirs(os.path.dirname(RUTA_TIEMPOS) or ".", exist_ok=True)
    json.dump(datos, open(RUTA_TIEMPOS, "w", encoding="utf-8"), indent=2, ensure_ascii=False)


def tabla_tiempos() -> pd.DataFrame:
    import json
    if not os.path.exists(RUTA_TIEMPOS):
        return pd.DataFrame()
    t = pd.DataFrame(json.load(open(RUTA_TIEMPOS, encoding="utf-8"))).T
    t["minutos_total"] = (t.segundos_total.astype(float) / 60).round(1)
    t["segundos_por_celda_y_origen"] = (t.segundos_por_origen.astype(float) / t.celdas.astype(float)).round(3)
    return t.set_index(["modelo", "enlace"])


def cache(ruta: str, funcion, recalcular: bool = False) -> pd.DataFrame:
    """Si el fichero existe y no se pide recalcular, lo carga; si no, ejecuta y guarda."""
    if os.path.exists(ruta) and not recalcular:
        print(f"  (cargado de {ruta})")
        return pd.read_parquet(ruta)
    df = funcion()
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    df.to_parquet(ruta, index=False)
    return df


# =============================================================================
# 5b. MODELOS PROPUESTOS (apartado 4.4)
#     Misma interfaz que los de referencia: f(Y_hist, h) -> DataFrame (h × celdas)
# =============================================================================
SEMILLA = 42

# ---------------------------------------------------------------- XGBoost
LAGS = (1, 7, 14, 28)
VENTANAS = (7, 14, 30)
CALENDARIO_XGB = ["dia_semana", "feriado", "cambio_nivel"]
# Normalización por el nivel reciente de cada celda (equivalente a la normalización por ventana
# y a RevIN de las redes, Kim et al., 2022): los rezagos, las medias y la variable objetivo se
# expresan como diferencia respecto a la media de los últimos XGB_VENTANA_NIVEL días. Así un mismo
# árbol sirve para celdas al 10 % y al 90 %, y en la predicción recursiva el modelo, cuando duda,
# vuelve al nivel reciente de la celda y no a la media de toda la red.
XGB_NORMALIZAR = True
XGB_VENTANA_NIVEL = 7
XGB_PARAMS = {"n_estimators": 400, "max_depth": 6, "learning_rate": 0.05,
              "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 5}
XGB_DIAS_ENTRENO = None       # None = toda la historia; un número = solo los últimos N días (más rápido)
XGB_PARADA_TEMPRANA = 50      # rondas sin mejorar en los últimos 28 días antes de parar (None = sin parada temprana)
DIAS_VALIDACION_INTERNA = 28


def nombres_xgb(normalizar: bool | None = None) -> list[str]:
    """Nombres de las variables de XGBoost, en el orden en que entran al modelo.
    Con normalización, rezagos y medias llevan el sufijo _rel (diferencia respecto al nivel)
    y el propio nivel entra como una variable más."""
    normalizar = XGB_NORMALIZAR if normalizar is None else normalizar
    if not normalizar:
        return ([f"rezago_{l}" for l in LAGS] + [f"media_{w}" for w in VENTANAS] +
                [f"desv_{w}" for w in VENTANAS] + CALENDARIO_XGB)
    return ([f"rezago_{l}_rel" for l in LAGS] +
            [f"media_{w}_rel" for w in VENTANAS if w != XGB_VENTANA_NIVEL] +
            [f"desv_{w}" for w in VENTANAS] + [f"nivel_{XGB_VENTANA_NIVEL}"] + CALENDARIO_XGB)


VARIABLES_XGB = nombres_xgb()


def _calendario(fechas: pd.DatetimeIndex) -> np.ndarray:
    return np.column_stack([fechas.dayofweek.values,
                            fechas.isin(FERIADOS.ds).astype(float),
                            (fechas >= CAMBIO_NIVEL).astype(float)])


def _relativos(b: dict, nivel):
    """Pasa rezagos y medias a diferencias respecto al nivel. Sirve igual para DataFrames
    (entrenamiento) que para vectores (predicción recursiva)."""
    out = {f"rezago_{l}_rel": b[f"rezago_{l}"] - nivel for l in LAGS}
    out.update({f"media_{w}_rel": b[f"media_{w}"] - nivel for w in VENTANAS if w != XGB_VENTANA_NIVEL})
    out.update({f"desv_{w}": b[f"desv_{w}"] for w in VENTANAS})
    out[f"nivel_{XGB_VENTANA_NIVEL}"] = nivel
    return out


def variables_xgb(Y_hist: pd.DataFrame, dias: int | None = None, normalizar: bool | None = None):
    """Construye la tabla de entrenamiento de XGBoost (Chen & Guestrin, 2016): una fila por
    celda y día, con los rezagos, las medias y desviaciones móviles de los días anteriores
    y las variables de calendario. Devuelve (X, y). Con normalización, y = valor − nivel."""
    normalizar = XGB_NORMALIZAR if normalizar is None else normalizar
    M = Y_hist
    previo = M.shift(1)
    bloques = {f"rezago_{l}": M.shift(l) for l in LAGS}
    for w in VENTANAS:
        bloques[f"media_{w}"] = previo.rolling(w, min_periods=1).mean()
        bloques[f"desv_{w}"] = previo.rolling(w, min_periods=1).std(ddof=0)
    objetivo = M
    if normalizar:
        nivel = bloques[f"media_{XGB_VENTANA_NIVEL}"]
        bloques = _relativos(bloques, nivel)
        objetivo = M - nivel
    if dias is not None:
        objetivo = objetivo.iloc[-dias:]
        bloques = {k: v.iloc[-dias:] for k, v in bloques.items()}
    T, N = objetivo.shape
    cal = _calendario(objetivo.index)
    X = pd.DataFrame({k: v.values.ravel() for k, v in bloques.items()})
    for i, nombre in enumerate(CALENDARIO_XGB):
        X[nombre] = np.repeat(cal[:, i], N)
    y = objetivo.values.ravel()
    clave = "rezago_1_rel" if normalizar else "rezago_1"
    ok = ~np.isnan(y) & X[clave].notna().values
    dia = np.repeat(np.arange(T), N)[ok]
    X = X.loc[ok, nombres_xgb(normalizar)].reset_index(drop=True)
    X.attrs["dia"] = dia - dia.max()          # 0 = último día, -1 = penúltimo… (para la validación interna)
    return X, y[ok]


def _regresor_xgb(params: dict):
    try:
        from xgboost import XGBRegressor
        extra = {"early_stopping_rounds": XGB_PARADA_TEMPRANA, "eval_metric": "mae"} if XGB_PARADA_TEMPRANA else {}
        return XGBRegressor(tree_method="hist", n_jobs=-1, random_state=SEMILLA, **extra, **params)
    except ImportError:          # solo para pruebas sin xgboost instalado
        from sklearn.ensemble import HistGradientBoostingRegressor
        warnings.warn("xgboost no está instalado: se usa HistGradientBoostingRegressor de scikit-learn.")
        return HistGradientBoostingRegressor(max_iter=params.get("n_estimators", 400),
                                             max_depth=params.get("max_depth", 6),
                                             learning_rate=params.get("learning_rate", 0.05),
                                             random_state=SEMILLA)


def entrenar_xgboost(Y_hist: pd.DataFrame, params: dict | None = None, dias: int | None = None,
                     normalizar: bool | None = None):
    """Entrena un único modelo global para todas las celdas. Devuelve (modelo, X)."""
    normalizar = XGB_NORMALIZAR if normalizar is None else normalizar
    X, y = variables_xgb(Y_hist, dias if dias is not None else XGB_DIAS_ENTRENO, normalizar)
    modelo = _regresor_xgb({**XGB_PARAMS, **(params or {})})
    if XGB_PARADA_TEMPRANA and type(modelo).__name__ == "XGBRegressor":
        # Parada temprana: los últimos 28 días de la historia sirven para decidir cuándo dejar de
        # añadir árboles (equivalente al EarlyStopping de las redes neuronales). Nunca son datos de prueba.
        val = X.attrs["dia"] > -DIAS_VALIDACION_INTERNA
        modelo.fit(X[~val], y[~val], eval_set=[(X[val], y[val])], verbose=False)
    else:
        modelo.fit(X, y)
    modelo.normalizar_tfm = normalizar        # la predicción recursiva necesita saber cómo se entrenó
    return modelo, X


def predecir_recursivo(modelo, Y_hist: pd.DataFrame, h: int) -> pd.DataFrame:
    """Predicción recursiva: cada día predicho se usa como entrada para predecir el siguiente."""
    normalizar = getattr(modelo, "normalizar_tfm", False)
    nombres = nombres_xgb(normalizar)
    fut = _fechas_futuras(Y_hist, h)
    cal = _calendario(fut)
    memoria = max(max(LAGS), max(VENTANAS))
    buf = np.vstack([Y_hist.values[-memoria:], np.full((h, Y_hist.shape[1]), np.nan)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)       # celdas sin datos en una ventana
        for k in range(h):
            t = memoria + k
            b = {f"rezago_{l}": buf[t - l] for l in LAGS}
            for w in VENTANAS:
                b[f"media_{w}"] = np.nanmean(buf[t - w:t], axis=0)
                b[f"desv_{w}"] = np.nanstd(buf[t - w:t], axis=0)
            nivel = 0.0
            if normalizar:
                nivel = b[f"media_{XGB_VENTANA_NIVEL}"]
                b = _relativos(b, nivel)
            for i, nombre in enumerate(CALENDARIO_XGB):
                b[nombre] = np.full(buf.shape[1], cal[k, i])
            X = pd.DataFrame({n: b[n] for n in nombres})
            buf[t] = np.clip(nivel + modelo.predict(X), 0, 100)
    return pd.DataFrame(buf[memoria:], index=fut, columns=Y_hist.columns)


def xgboost_modelo(Y_hist: pd.DataFrame, h: int, params: dict | None = None,
                   normalizar: bool | None = None) -> pd.DataFrame:
    modelo, _ = entrenar_xgboost(Y_hist, params, normalizar=normalizar)
    return predecir_recursivo(modelo, Y_hist, h)


ORIGENES_VALIDACION = [pd.Timestamp("2025-10-31"), pd.Timestamp("2025-11-30")]   # dentro de la validación


def _mae_validacion(funcion, Y, real, h=30) -> float:
    """MAE medio en los orígenes de validación (solo valores reales)."""
    errores = []
    for t0 in ORIGENES_VALIDACION:
        P = funcion(Y.loc[:t0], h)
        R = Y.loc[P.index, P.columns].where(real.loc[P.index, P.columns])
        errores.append(np.nanmean(np.abs(P.values - R.values)))
    return float(np.mean(errores))


def optimizar_xgboost(Y, real, n_trials: int = 20, dias: int | None = None,
                      normalizar: bool | None = None) -> dict:
    """Busca los hiperparámetros de XGBoost con Optuna (Akiba et al., 2019) minimizando el MAE
    a 30 días en los orígenes de validación. Nunca usa datos del periodo de prueba.
    Cada prueba entrena con la misma historia que el modelo final (dias=None → XGB_DIAS_ENTRENO),
    para que los hiperparámetros elegidos sean los que de verdad se van a usar."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objetivo(trial):
        p = {"n_estimators": trial.suggest_int("n_estimators", 100, 800, step=50),
             "max_depth": trial.suggest_int("max_depth", 3, 10),
             "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
             "subsample": trial.suggest_float("subsample", 0.6, 1.0),
             "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
             "min_child_weight": trial.suggest_int("min_child_weight", 1, 20)}
        f = lambda Yh, hh: predecir_recursivo(entrenar_xgboost(Yh, p, dias, normalizar)[0], Yh, hh)
        return _mae_validacion(f, Y, real)

    estudio = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEMILLA))
    estudio.optimize(objetivo, n_trials=n_trials, show_progress_bar=False)
    print(f"  Mejor MAE de validación: {estudio.best_value:.3f} con {estudio.best_params}")
    return estudio.best_params


def validar_xgboost(Y, real, params_sin_normalizar: dict, params_normalizado: dict, h: int = 30,
                    zona: float = 60, devolver_predicciones: bool = False):
    """Compara, SOLO en los orígenes de validación (31/10 y 30/11/2025), la primera versión de
    XGBoost (valores absolutos) con la versión final (normalizada por el nivel de los últimos 7
    días). Devuelve MAE, MAE y sesgo en la zona alta (valor real >= `zona` %) y nº de valores.
    Justifica el diseño del modelo sin mirar el periodo de prueba (apartado 4.4.1, C33).
    Con devolver_predicciones=True devuelve también las predicciones, para la figura."""
    configuraciones = {"Sin normalizar (versión anterior)": (params_sin_normalizar, False),
                       "Normalizado (versión final)": (params_normalizado, True)}
    filas, preds = [], {}
    for nombre, (p, normalizar) in configuraciones.items():
        for t0 in ORIGENES_VALIDACION:
            Yh = Y.loc[:t0]
            P = predecir_recursivo(entrenar_xgboost(Yh, p, normalizar=normalizar)[0], Yh, h)
            preds[(nombre, t0)] = P
            R = Y.loc[P.index, P.columns].where(real.loc[P.index, P.columns]).values
            e = P.values - R
            z = R >= zona
            filas.append({"versión": nombre, "origen": t0.date(),
                          "suma_ae": np.nansum(np.abs(e)), "n": int(np.isfinite(e).sum()),
                          "suma_ae_z": np.nansum(np.abs(e[z])), "suma_e_z": np.nansum(e[z]),
                          "n_z": int(np.isfinite(e[z]).sum())})
    d = pd.DataFrame(filas).groupby("versión", sort=False).sum(numeric_only=True)
    tabla = pd.DataFrame({"MAE": d.suma_ae / d.n,
                          f"MAE_zona_{zona:.0f}": d.suma_ae_z / d.n_z,
                          f"sesgo_zona_{zona:.0f}": d.suma_e_z / d.n_z,
                          "n_valores": d.n}).round(3)
    return (tabla, preds) if devolver_predicciones else tabla


def shap_xgboost(modelo, X: pd.DataFrame, n: int = 5000, ruta=None):
    """Importancia de cada variable según los valores SHAP (Lundberg & Lee, 2017)."""
    import shap
    Xs = X.sample(min(n, len(X)), random_state=SEMILLA)
    valores = shap.TreeExplainer(modelo).shap_values(Xs)
    imp = pd.Series(np.abs(valores).mean(axis=0), index=Xs.columns).sort_values()
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    ax.barh(imp.index, imp.values, color=COL["xgboost"], height=.6)
    ax.set_xlabel("Valor SHAP medio absoluto (p.p. de PRB)")
    ax.grid(axis="y", visible=False)
    if ruta:
        guardar(fig, ruta)
        plt.figure()
        shap.summary_plot(valores, Xs, show=False, plot_size=(6.5, 4.2))
        guardar(plt.gcf(), ruta.replace(".png", "_detalle.png"))
    return imp.sort_values(ascending=False)


# ---------------------------------------------------------------- TCN y PatchTST
NEURAL_PARAMS = {
    "tcn": {"input_size": 56, "max_steps": 500, "learning_rate": 1e-3},
    "patchtst": {"input_size": 56, "patch_len": 7, "stride": 7, "max_steps": 500, "learning_rate": 1e-3, "dropout": 0.2},
}
# Técnicas de regularización y entrenamiento (como EarlyStopping y ReduceLROnPlateau en Keras):
NEURAL_ENTRENAMIENTO = {"early_stop_patience_steps": 5,   # parar si la validación no mejora en 5 comprobaciones
                        "val_check_steps": 50,             # comprobar la validación cada 50 pasos
                        "num_lr_decays": 3}                # reducir la tasa de aprendizaje 3 veces durante el entrenamiento


def neural_modelo(arquitectura: str, params: dict | None = None):
    """Devuelve f(Y_hist, h) para TCN (Bai et al., 2018) o PatchTST (Nie et al., 2023) con
    neuralforecast. Modelo global: se entrena con todas las celdas a la vez. Cada ventana de
    entrada se normaliza por separado (scaler_type='standard'), así que no se usa información
    del futuro para normalizar."""
    def f(Y_hist: pd.DataFrame, h: int) -> pd.DataFrame:
        nf, df = ajustar_neural(arquitectura, params, Y_hist, h)
        return predecir_neural(nf, df, Y_hist, h)
    return f


def ajustar_neural(arquitectura: str, params: dict | None, Y_hist: pd.DataFrame, h: int):
    """Entrena TCN o PatchTST con la historia hasta t0 y devuelve (nf, df), donde df es la serie
    en formato largo de neuralforecast. Lo usan neural_modelo y la explicabilidad (C50)."""
    from neuralforecast import NeuralForecast
    from neuralforecast.models import TCN, PatchTST
    logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
    logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
    df = (Y_hist.stack().rename("y").reset_index()
          .rename(columns={"level_0": "ds", "fecha": "ds", "celda": "unique_id"}))
    df.columns = ["ds", "unique_id", "y"]
    df = df.dropna(subset=["y"])[["unique_id", "ds", "y"]]
    p = {**NEURAL_PARAMS[arquitectura], **(params or {})}
    clase = {"tcn": TCN, "patchtst": PatchTST}[arquitectura]
    base = dict(h=h, scaler_type="standard", random_seed=SEMILLA, start_padding_enabled=True,
                enable_progress_bar=False, enable_model_summary=False, **p)
    try:
        modelo = clase(**base, **NEURAL_ENTRENAMIENTO)
        usar_validacion = True
    except TypeError:          # versión de neuralforecast sin alguno de estos argumentos
        warnings.warn("neuralforecast no admite parada temprana/decaimiento: se entrena sin ellos.")
        modelo, usar_validacion = clase(**base), False
    # Celdas que entraron en servicio durante el periodo (p. ej., oct. 2025) tienen poca historia:
    # el modelo global se entrena solo con las celdas que tienen al menos una ventana de entrada
    # más los días de validación interna, y después se predicen todas las celdas (a las cortas
    # se les rellena el inicio de la ventana con start_padding_enabled).
    largo = df.groupby("unique_id").size()
    minimo = p["input_size"] + (h if usar_validacion else 0)
    df_fit = df[df["unique_id"].isin(largo[largo >= minimo].index)]
    if hasattr(modelo, "trainer_kwargs") and isinstance(modelo.trainer_kwargs, dict):
        modelo.trainer_kwargs.pop("start_padding_enabled", None)
    nf = NeuralForecast(models=[modelo], freq="D")
    if usar_validacion:
        nf.fit(df=df_fit, val_size=h)  # los últimos h días de la historia, solo para la parada temprana
    else:
        nf.fit(df=df_fit)
    return nf, df


def predecir_neural(nf, df: pd.DataFrame, Y_hist: pd.DataFrame, h: int) -> pd.DataFrame:
    """Predice los h días siguientes al final de df con un modelo ya entrenado."""
    fc = nf.predict(df=df)
    if "unique_id" not in fc.columns:
        fc = fc.reset_index()
    col = [c for c in fc.columns if c not in ("unique_id", "ds", "index")][0]
    P = fc.pivot(index="ds", columns="unique_id", values=col)
    return P.reindex(index=_fechas_futuras(Y_hist, h), columns=Y_hist.columns).clip(0, 100)


def optimizar_neural(arquitectura: str, Y, real, n_trials: int = 6) -> dict:
    """Optuna para TCN o PatchTST: tamaño de la ventana de entrada, tasa de aprendizaje y
    número de pasos de entrenamiento, minimizando el MAE de validación."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objetivo(trial):
        p = {"input_size": trial.suggest_categorical("input_size", [28, 56, 84]),
             "learning_rate": trial.suggest_float("learning_rate", 1e-4, 3e-3, log=True),
             "max_steps": trial.suggest_categorical("max_steps", [300, 600, 1000])}
        if arquitectura == "patchtst":
            p["dropout"] = trial.suggest_float("dropout", 0.0, 0.4)
        return _mae_validacion(neural_modelo(arquitectura, p), Y, real)

    estudio = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEMILLA))
    estudio.optimize(objetivo, n_trials=n_trials, show_progress_bar=False)
    print(f"  {arquitectura}: mejor MAE de validación {estudio.best_value:.3f} con {estudio.best_params}")
    return estudio.best_params


def parametros(ruta: str, funcion_optimizar, optimizar: bool, por_defecto: dict) -> dict:
    """Carga los hiperparámetros guardados. Si no existen (por ejemplo, en una ejecución desde
    cero) o se pide expresamente, los busca con Optuna en la validación y los guarda.
    `por_defecto` solo se usa si no se puede optimizar (funcion_optimizar = None)."""
    import json
    if os.path.exists(ruta) and not optimizar:
        p = json.load(open(ruta, encoding="utf-8"))
        print(f"  Hiperparámetros cargados de {ruta}: {p}")
        return p
    if funcion_optimizar is None:
        print(f"  Se usan los hiperparámetros por defecto: {por_defecto}")
        return dict(por_defecto)
    print(f"  Buscando hiperparámetros con Optuna (se guardarán en {ruta})…")
    p = funcion_optimizar()
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    json.dump(p, open(ruta, "w", encoding="utf-8"), indent=2)
    return p


MODELOS = ("naive", "lineal", "prophet", "xgboost", "tcn", "patchtst", "combinacion")
NOMBRE_MODELO = {"naive": "Ingenuo estacional", "lineal": "Regresión lineal", "prophet": "Prophet",
                 "xgboost": "XGBoost", "tcn": "TCN", "patchtst": "PatchTST", "combinacion": "Combinación"}
COL["combinacion"] = "#00a3a3"


def combinar(pred: pd.DataFrame, modelos, nombre="combinacion") -> pd.DataFrame:
    """Combinación de pronósticos: media simple de las predicciones de varios modelos en las
    mismas celdas, orígenes y fechas. Combinar métodos distintos suele reducir el error
    (Makridakis et al., 2020)."""
    sub = pred[pred.modelo.isin(modelos)]
    clave = ["enlace", "celda", "origen", "fecha", "horizonte"]
    n = sub.groupby(clave).modelo.nunique()
    out = sub.groupby(clave).y_pred.mean()[n == len(set(modelos))].reset_index()
    out.insert(0, "modelo", nombre)
    return out[["modelo"] + clave + ["y_pred"]]


# =============================================================================
# 6. REGLAS DE ALERTA Y EPISODIOS
# =============================================================================
def alerta_activa(V: np.ndarray, umbral: float, dias: int, pendiente: bool, gracia: int | None = None) -> np.ndarray:
    """Estado de alerta día a día para una matriz (días × celdas).

    La regla se cumple el día t si los `dias` últimos valores superan el umbral y,
    en la alerta de planificación, la pendiente de la recta ajustada a esos días
    supera PENDIENTE_MIN p.p./mes. Una vez activada, la alerta sigue activa mientras
    la celda no pase más de `gracia` días seguidos bajo el umbral. Así, una bajada de uno
    o dos días no cierra la alerta ni genera un episodio nuevo al recuperarse.
    """
    gracia = GRACIA if gracia is None else gracia
    T, N = V.shape
    sobre = np.nan_to_num(V, nan=-1) > umbral
    racha = np.zeros((T, N), dtype=int)
    for t in range(T):
        racha[t] = (racha[t - 1] + 1) * sobre[t] if t else sobre[t]
    regla = racha >= dias
    if pendiente:
        regla &= pendiente_movil(V, dias) * 30 > PENDIENTE_MIN
    activa = np.zeros((T, N), dtype=bool)
    bajo = np.zeros(N, dtype=int)                 # días seguidos bajo el umbral estando en alerta
    for t in range(T):
        previa = activa[t - 1] if t else np.zeros(N, dtype=bool)
        bajo = np.where(previa & ~sobre[t], bajo + 1, 0)
        activa[t] = (previa & (sobre[t] | (bajo <= gracia))) | regla[t]
    return activa


def pendiente_movil(V: np.ndarray, n: int) -> np.ndarray:
    """Pendiente (p.p./día) de la recta de mínimos cuadrados sobre los n últimos días."""
    T = V.shape[0]
    Y = np.nan_to_num(V)
    t = np.arange(T, dtype=float)[:, None]
    def acum(a):
        c = np.cumsum(a, axis=0)
        s = c.copy(); s[n:] = c[n:] - c[:-n]; s[:n - 1] = np.nan
        return s
    sy, sty = acum(Y), acum(t * Y)
    st, stt = acum(np.broadcast_to(t, Y.shape)), acum(np.broadcast_to(t * t, Y.shape))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (n * sty - st * sy) / (n * stt - st ** 2)


def episodios(Y: pd.DataFrame, enlace: str = "DL") -> pd.DataFrame:
    """Episodios reales de cada alerta: un episodio por racha, fechado el día en que se activa."""
    filas = []
    for a in ALERTAS:
        act = alerta_activa(Y.values, UMBRALES[enlace][a], DIAS_REGLA[a], a == "planificacion")
        inicio = act & ~np.vstack([np.zeros((1, act.shape[1]), bool), act[:-1]])
        for t, j in zip(*np.nonzero(inicio)):
            filas.append((enlace, a, Y.columns[j], Y.index[t]))
    E = pd.DataFrame(filas, columns=["enlace", "alerta", "celda", "fecha"])
    E["fecha"] = pd.to_datetime(E["fecha"])
    E["conjunto"] = E.fecha.map(conjunto)
    return E


def tabla_episodios(E: pd.DataFrame) -> pd.DataFrame:
    t = (E.groupby(["enlace", "alerta", "conjunto"]).agg(ep=("celda", "size"), celdas=("celda", "nunique"))
         .reset_index())
    t["valor"] = t.ep.astype(str) + " (" + t.celdas.astype(str) + ")"
    out = t.pivot_table(index=["enlace", "alerta"], columns="conjunto", values="valor", aggfunc="first").fillna("0")
    return out.reindex(columns=["entrenamiento", "validación", "prueba"]).fillna("0")


# =============================================================================
# 7. MÉTRICAS
# =============================================================================
def _errores(pred: pd.DataFrame, Y: pd.DataFrame, real: pd.DataFrame | None = None) -> pd.DataFrame:
    """Une predicciones y valores reales. Si se da `real`, descarta los valores interpolados."""
    Yr = Y if real is None else Y.where(real.reindex_like(Y).fillna(False))
    obs = Yr.stack().rename("y").reset_index()
    obs.columns = ["fecha", "celda", "y"]
    d = pred.merge(obs, on=["fecha", "celda"], how="inner").dropna(subset=["y", "y_pred"])
    d["ae"] = (d.y - d.y_pred).abs()
    return d


def metricas_error(pred: pd.DataFrame, Y: pd.DataFrame, real: pd.DataFrame | None = None,
                   zona: float = 60) -> pd.DataFrame:
    """MAE, RMSE (p.p.) y MASE (escala: error del ingenuo estacional en la historia hasta t0),
    calculados solo contra valores reales si se pasa `real`. MAE_zona: MAE de los días en que
    la utilización real es >= `zona` %, donde se juegan las alertas."""
    d = _errores(pred, Y, real)
    d["se"] = (d.y - d.y_pred) ** 2
    escalas = []
    for t0 in d.origen.unique():
        H = Y.loc[:t0]
        esc = (H - H.shift(M_ESTACIONAL)).abs().mean()
        escalas.append(pd.DataFrame({"celda": esc.index, "origen": t0, "escala": esc.values}))
    d = d.merge(pd.concat(escalas), on=["celda", "origen"], how="left")
    g = d.groupby(["modelo", "enlace", "horizonte", "origen", "celda"]).agg(mae=("ae", "mean"), escala=("escala", "first"))
    g["mase"] = g.mae / g.escala.replace(0, np.nan)
    res = d.groupby(["modelo", "enlace", "horizonte"]).agg(MAE=("ae", "mean"), RMSE=("se", lambda s: np.sqrt(s.mean())))
    res["MASE"] = g.groupby(["modelo", "enlace", "horizonte"]).mase.mean()
    z = d[d.y >= zona]
    res[f"MAE_zona_{zona:.0f}"] = z.groupby(["modelo", "enlace", "horizonte"]).ae.mean()
    res[f"sesgo_zona_{zona:.0f}"] = (z.y_pred - z.y).groupby([z.modelo, z.enlace, z.horizonte]).mean()
    res["n_valores"] = d.groupby(["modelo", "enlace", "horizonte"]).size()
    return res.round(3)


def error_por_grupo(pred, Y, real, grupo: pd.Series, nombre="grupo") -> pd.DataFrame:
    """MAE por grupo de celdas (p. ej. small cells frente a macroceldas)."""
    d = _errores(pred, Y, real)
    d[nombre] = d.celda.map(grupo)
    return d.groupby(["modelo", "horizonte", nombre]).ae.mean().unstack().round(3)


def error_por_dia(pred, Y, real) -> pd.DataFrame:
    """MAE según cuántos días por delante se predice (1…60). Muestra cómo crece el error con el horizonte."""
    d = _errores(pred[pred.horizonte == pred.horizonte.max()], Y, real)
    d["dias_adelante"] = (d.fecha - d.origen).dt.days
    return d.groupby(["dias_adelante", "modelo"]).ae.mean().unstack()


def fig_error_por_dia(tabla: pd.DataFrame, ruta=None):
    fig, ax = plt.subplots(figsize=(6.8, 3.0))
    for m in _orden(tabla.columns):
        s = tabla[m].rolling(7, min_periods=1, center=True).mean()
        ax.plot(s.index, s.values, color=COL[m], lw=1.6 if m != "naive" else 1.1, label=NOMBRE_MODELO[m])
    ax.set_xlabel("Días por delante del origen"); ax.set_ylabel("MAE (p.p.), media móvil de 7 días")
    ax.legend(frameon=False, fontsize=7.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    if ruta: guardar(fig, ruta)
    return fig


def peores_celdas(pred, Y, real, modelo, horizonte=30, n=10) -> pd.DataFrame:
    """Celdas en las que el modelo se equivoca más, con su carga media: sirve para explicar
    los fallos en la discusión (como el análisis de errores por clase en clasificación)."""
    d = _errores(pred[(pred.modelo == modelo) & (pred.horizonte == horizonte)], Y, real)
    g = d.groupby("celda").agg(MAE=("ae", "mean"), PRB_real_medio=("y", "mean"),
                               sesgo=("y_pred", "mean"))
    g["sesgo"] = g.sesgo - g.PRB_real_medio
    return g.sort_values("MAE", ascending=False).head(n).round(2)


def comparar_con_referencia(pred, Y, real, referencia="prophet", horizonte=30) -> pd.DataFrame:
    """Prueba de rangos con signo de Wilcoxon (Wilcoxon, 1945) sobre el MAE por celda:
    ¿el modelo mejora de forma significativa a la referencia en las mismas celdas?"""
    from scipy.stats import wilcoxon
    d = _errores(pred[pred.horizonte == horizonte], Y, real)
    m = d.groupby(["celda", "modelo"]).ae.mean().unstack().dropna()
    filas = []
    for mod in m.columns:
        if mod == referencia:
            continue
        dif = m[mod] - m[referencia]
        p = wilcoxon(m[mod], m[referencia]).pvalue if (dif != 0).any() else 1.0
        filas.append({"modelo": mod, "referencia": referencia, "celdas": len(m),
                      "MAE_medio_modelo": m[mod].mean(), "MAE_medio_referencia": m[referencia].mean(),
                      "diferencia_mediana": dif.median(), "pct_celdas_mejor": (dif < 0).mean() * 100,
                      "p_valor": p, "significativo_5pct": p < 0.05})
    return pd.DataFrame(filas).set_index("modelo").round(4)


def casos_alerta(pred: pd.DataFrame, Y: pd.DataFrame, enlace: str = "DL") -> pd.DataFrame:
    """Aplica el criterio de acierto del 3.3.1 a cada (modelo, horizonte, origen, celda, alerta).

    Solo cuentan las celdas que no están ya en alerta en t0. La regla se aplica a
    'historia real hasta t0 + datos reales' y a 'historia real hasta t0 + predicción'.
    """
    filas = []
    for (modelo, h, t0), g in pred[pred.enlace == enlace].groupby(["modelo", "horizonte", "origen"]):
        P = g.pivot(index="fecha", columns="celda", values="y_pred")
        celdas = [c for c in P.columns if c in Y.columns]
        H = Y.loc[:t0, celdas]
        R = Y.loc[t0 + pd.Timedelta(days=1): t0 + pd.Timedelta(days=h), celdas]
        P = P.reindex(index=R.index, columns=celdas)
        Vr, Vp = np.vstack([H.values, R.values]), np.vstack([H.values, P.values])
        i0 = len(H) - 1
        for a in ALERTAS:
            u, n, pend = UMBRALES[enlace][a], DIAS_REGLA[a], a == "planificacion"
            Ar, Ap = alerta_activa(Vr, u, n, pend), alerta_activa(Vp, u, n, pend)
            elegibles = ~Ar[i0]
            fr = np.where(Ar[i0 + 1:].any(0), Ar[i0 + 1:].argmax(0) + 1, -1)
            fp = np.where(Ap[i0 + 1:].any(0), Ap[i0 + 1:].argmax(0) + 1, -1)
            for j in np.nonzero(elegibles & ((fr > 0) | (fp > 0)))[0]:
                filas.append((modelo, enlace, h, t0, celdas[j], a,
                              t0 + pd.Timedelta(days=int(fr[j])) if fr[j] > 0 else pd.NaT,
                              t0 + pd.Timedelta(days=int(fp[j])) if fp[j] > 0 else pd.NaT))
    C = pd.DataFrame(filas, columns=["modelo", "enlace", "horizonte", "origen", "celda", "alerta",
                                     "fecha_real", "fecha_pred"])
    C["tipo"] = np.select([C.fecha_real.notna() & C.fecha_pred.notna(), C.fecha_pred.notna()],
                          ["acierto", "falsa_alarma"], "no_detectado")
    return C


def metricas_alertas(C: pd.DataFrame) -> pd.DataFrame:
    """Las cinco métricas de la Tabla 3."""
    def f(g):
        tp, fp, fn = (g.tipo == "acierto").sum(), (g.tipo == "falsa_alarma").sum(), (g.tipo == "no_detectado").sum()
        sens = tp / (tp + fn) if tp + fn else np.nan
        prec = tp / (tp + fp) if tp + fp else np.nan
        ac = g[g.tipo == "acierto"]
        return pd.Series({
            "eventos_reales": tp + fn, "aciertos": tp, "falsas_alarmas": fp, "no_detectados": fn,
            "sensibilidad": sens, "precision": prec,
            "F1": 2 * sens * prec / (sens + prec) if sens and prec else np.nan,
            "anticipacion_media_dias": (ac.fecha_real - ac.origen).dt.days.mean(),
            "desfase_medio_dias": (ac.fecha_pred - ac.fecha_real).dt.days.mean(),
        })
    return C.groupby(["modelo", "enlace", "horizonte", "alerta"]).apply(f, include_groups=False).round(3)


# =============================================================================
# 8. GRÁFICAS
# =============================================================================
def guardar(fig, ruta):
    if os.path.dirname(ruta):
        os.makedirs(os.path.dirname(ruta), exist_ok=True)
    fig.savefig(ruta, dpi=300, bbox_inches="tight", facecolor="white")


def fig_distribucion(Y, ruta=None):
    med = Y.median()
    fig, ax = plt.subplots(figsize=(5.6, 2.8))
    ax.hist(med.values, bins=np.arange(0, 101, 5), color=COL["DL"], edgecolor="white", linewidth=1)
    for u in (UMBRALES["DL"]["planificacion"], UMBRALES["DL"]["accion"]):
        ax.axvline(u, color=TXT2, lw=.9, ls="--")
        ax.text(u + 1, ax.get_ylim()[1] * .9, f"{u} %", color=TXT2, fontsize=8)
    ax.set_xlabel("Mediana de la utilización diaria de PRB DL por celda (%)"); ax.set_ylabel("Número de celdas")
    if ruta: guardar(fig, ruta)
    return fig


def fig_serie_media(Y_dl, Y_ul, ruta=None):
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    for Y, k in ((Y_dl, "DL"), (Y_ul, "UL")):
        s = Y.mean(axis=1)
        ax.plot(s.index, s.values, color=COL[k], lw=1.3, label=f"PRB {k}")
    ytop = max(Y_dl.mean(axis=1).max(), 30) * 1.12
    for f, lab, y in ((INI, "Entrenamiento", .985), (FIN_TRAIN + pd.Timedelta(days=1), "Validación", .90),
                      (FIN_VAL + pd.Timedelta(days=1), "Prueba", .985)):
        ax.axvline(f, color=TXT2, lw=.8, ls=":"); ax.text(f + pd.Timedelta(days=4), ytop * y, lab, color=TXT2, fontsize=8, va="top")
    ax.annotate("14/10/2025", xy=(CAMBIO_NIVEL, Y_dl.mean(axis=1).loc[CAMBIO_NIVEL]), xytext=(CAMBIO_NIVEL - pd.Timedelta(days=70), ytop * .78),
                fontsize=8, color=TXT2, arrowprops=dict(arrowstyle="->", color=TXT2, lw=.8))
    ax.set_ylim(0, ytop); ax.set_ylabel("Utilización media de PRB (%)"); ax.legend(loc="lower right", frameon=False)
    if ruta: guardar(fig, ruta)
    return fig


def fig_semana(Y, ruta=None):
    v = Y.stack(); sem = v.groupby(v.index.get_level_values(0).dayofweek).mean()
    fig, ax = plt.subplots(figsize=(5.0, 2.6))
    ax.bar(["Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom"], sem.values, color=COL["DL"], width=.6)
    for i, x in enumerate(sem.values):
        ax.text(i, x + .4, f"{x:.1f}".replace(".", ","), ha="center", fontsize=8)
    ax.set_ylabel("PRB DL medio (%)"); ax.set_ylim(0, sem.max() * 1.15); ax.grid(axis="x", visible=False)
    if ruta: guardar(fig, ruta)
    return fig


def fig_episodios_mes(E, ruta=None):
    T = E[(E.conjunto == "prueba") & (E.enlace == "DL")]
    mes = T.groupby([T.fecha.dt.month, "alerta"]).size().unstack(fill_value=0).reindex(range(1, 7), fill_value=0)
    fig, ax = plt.subplots(figsize=(5.6, 2.8)); w = .38; x = np.arange(6)
    etiquetas = [(a, f"{NOMBRE_ALERTA[a]} (>{UMBRALES['DL'][a]} %, {DIAS_REGLA[a]} {TIPO_DIAS})") for a in ALERTAS]
    for k, (a, lab) in enumerate(etiquetas):
        ax.bar(x + (k - .5) * (w + .02), mes.get(a, pd.Series(0, index=mes.index)).values, w, color=COL[a], label=lab)
    ax.set_xticks(x, ["Ene", "Feb", "Mar", "Abr", "May", "Jun"]); ax.set_ylabel("Episodios nuevos (DL)")
    ax.grid(axis="x", visible=False); ax.legend(frameon=False, fontsize=8, loc="upper left"); ax.set_ylim(0, mes.values.max() * 1.35)
    if ruta: guardar(fig, ruta)
    return fig


def fig_alarma(Y, pred, celda, origen, horizonte=30, enlace="DL", alerta="accion",
               modelos=("naive", "lineal", "prophet"), dias_hist=14, ruta=None):
    """Gráfica de la alarma: cuándo predice cada modelo la alerta frente a cuándo ocurre.
    La leyenda indica, para cada modelo, la fecha en que activaría la alerta y su desfase.
    Muestra solo las dos últimas semanas de historia y el horizonte de prueba (C49), con la
    leyenda a la derecha, fuera del gráfico."""
    origen = pd.Timestamp(origen)
    u, n, pend = UMBRALES[enlace][alerta], DIAS_REGLA[alerta], alerta == "planificacion"
    H = Y.loc[:origen, [celda]]
    R = Y.loc[origen + pd.Timedelta(days=1): origen + pd.Timedelta(days=horizonte), [celda]]
    i0 = len(H) - 1

    def fecha_alerta(futuro):
        A = alerta_activa(np.vstack([H.values, futuro.reshape(-1, 1)]), u, n, pend)[i0 + 1:, 0]
        return R.index[A.argmax()] if A.any() else None

    fig, ax = plt.subplots(figsize=(9.6, 3.6))
    hh = H.iloc[-dias_hist:]
    fr = fecha_alerta(R[celda].values)
    ax.plot(hh.index, hh[celda], color=COL["real"], lw=1.2, label="Histórico real")
    etiqueta_real = "Real (no visto por los modelos)" + (f" · alerta {fr:%d/%m}, {(fr - origen).days} días tras t₀" if fr is not None else " · sin alerta")
    ax.plot(R.index, R[celda], color=COL["real"], lw=1.2, ls="--", label=etiqueta_real)
    ax.axhline(u, color=COL[alerta], lw=1, ls=":")
    ax.text(hh.index[0], u + 1, f"Umbral {u} % ({NOMBRE_ALERTA[alerta].lower()})", color=COL[alerta], fontsize=8, va="bottom")
    ax.axvline(origen, color=TXT2, lw=.8)
    ax.text(origen, 0.02, " origen (t₀)", color=TXT2, fontsize=8, va="bottom", transform=ax.get_xaxis_transform())
    if fr is not None:
        ax.axvline(fr, color=COL["real"], lw=1.6)
    for mod in modelos:
        g = pred[(pred.modelo == mod) & (pred.enlace == enlace) & (pred.celda == celda) &
                 (pred.origen == origen) & (pred.horizonte == horizonte)].set_index("fecha").y_pred.reindex(R.index)
        if g.isna().all():
            continue
        fp = fecha_alerta(g.values)
        nombre = NOMBRE_MODELO.get(mod, mod)
        if fp is not None:
            ax.axvline(fp, color=COL[mod], lw=1, ls="-.")
            nombre += f" · alerta {fp:%d/%m}" + (f" ({(fp - fr).days:+d} días)" if fr is not None else " (falsa alarma)")
        else:
            nombre += " · sin alerta" + (" (no detectada)" if fr is not None else "")
        ax.plot(g.index, g.values, color=COL[mod], lw=1.4, label=nombre)
    valores = np.concatenate([hh[celda].values, R[celda].values])
    abajo = max(0, np.floor((np.nanmin(valores) - 15) / 10) * 10)
    ax.set_ylim(abajo, 105); ax.set_ylabel(f"Utilización de PRB {enlace} (%)")
    ax.set_xlim(hh.index[0], R.index[-1] + pd.Timedelta(days=1))
    ax.axvspan(origen, R.index[-1] + pd.Timedelta(days=1), color="#f1f0ec", zorder=0, lw=0)
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    ax.legend(frameon=False, fontsize=7.5, loc="center left", bbox_to_anchor=(1.01, 0.5))
    if ruta: guardar(fig, ruta)
    return fig


def elegir_ejemplos(C: pd.DataFrame, Y: pd.DataFrame, modelo: str, horizonte: int = 30,
                    alerta: str = "accion", enlace: str = "DL", max_racha: int = 3, n: int = 5) -> pd.DataFrame:
    """Casos ilustrativos para la gráfica de la alarma: eventos reales en celdas que, en t0,
    llevan como mucho `max_racha` días seguidos sobre el umbral, de modo que la alerta
    depende de lo que el modelo prediga y no de una racha que ya estaba en marcha."""
    u = UMBRALES[enlace][alerta]
    c = C[(C.modelo == modelo) & (C.horizonte == horizonte) & (C.alerta == alerta) & C.fecha_real.notna()].copy()
    def racha(t0, cel):
        v = Y.loc[:t0, cel].values[::-1] > u
        return int(np.argmin(v)) if not v.all() else len(v)
    c["racha_en_t0"] = [racha(t0, cel) for t0, cel in zip(c.origen, c.celda)]
    c["anticipacion"] = (c.fecha_real - c.origen).dt.days
    c = c[c.racha_en_t0 <= max_racha]
    return c.sort_values(["tipo", "anticipacion"], ascending=[True, False]).head(n)



# =============================================================================
# 9. OBJETIVOS, FIGURAS COMPARATIVAS Y REPRODUCIBILIDAD
# =============================================================================
METAS = {"reduccion_mae_vs_prophet": 15.0, "sensibilidad": 0.80, "precision": 0.70, "anticipacion_dias": 15.0}


def cumplimiento_objetivos(tabla_error: pd.DataFrame, casos: pd.DataFrame, referencia="prophet",
                           enlace="DL") -> pd.DataFrame:
    """Comprueba, modelo a modelo, las metas del OE3 (MAE a 30 días ≥ 15 % menor que Prophet)
    y del OE4 (sensibilidad ≥ 80 %, precisión ≥ 70 % y anticipación media ≥ 15 días, con las dos
    alertas juntas). Es la tabla de la que sale la respuesta a cada objetivo en el capítulo 5."""
    te = tabla_error.reset_index()
    te = te[te.enlace == enlace]
    mae_ref = te[(te.modelo == referencia) & (te.horizonte == 30)].MAE
    filas = []
    for mod in [m for m in MODELOS if m in te.modelo.unique()]:
        mae = te[(te.modelo == mod) & (te.horizonte == 30)].MAE
        red = (1 - mae.iloc[0] / mae_ref.iloc[0]) * 100 if len(mae) and len(mae_ref) else np.nan
        for h in HORIZONTES:
            c = casos[(casos.modelo == mod) & (casos.horizonte == h) & (casos.enlace == enlace)]
            tp, fp, fn = (c.tipo == "acierto").sum(), (c.tipo == "falsa_alarma").sum(), (c.tipo == "no_detectado").sum()
            sens = tp / (tp + fn) if tp + fn else np.nan
            prec = tp / (tp + fp) if tp + fp else np.nan
            ac = c[c.tipo == "acierto"]
            ant = (ac.fecha_real - ac.origen).dt.days.mean()
            filas.append({
                "modelo": NOMBRE_MODELO.get(mod, mod), "horizonte": h,
                "OE3_reduccion_MAE_vs_prophet_%": round(red, 1) if h == 30 and mod != referencia else np.nan,
                "OE3_cumple": (red >= METAS["reduccion_mae_vs_prophet"]) if h == 30 and mod != referencia else None,
                "OE4_sensibilidad": round(sens, 3), "OE4_precision": round(prec, 3),
                "OE4_anticipacion_dias": round(ant, 1) if pd.notna(ant) else np.nan,
                "OE4_cumple": bool(sens >= METAS["sensibilidad"] and prec >= METAS["precision"]
                                   and ant >= METAS["anticipacion_dias"]) if pd.notna(sens) and pd.notna(prec) and pd.notna(ant) else False,
            })
    return pd.DataFrame(filas).set_index(["modelo", "horizonte"])


def _orden(modelos):
    return [m for m in MODELOS if m in set(modelos)]


def fig_error_modelos(tabla_error: pd.DataFrame, enlace="DL", ruta=None):
    """MAE por modelo y horizonte, con el MAE en la zona de alerta como segunda referencia."""
    te = tabla_error.reset_index()
    te = te[te.enlace == enlace]
    mods = _orden(te.modelo.unique())
    zona = [c for c in te.columns if c.startswith("MAE_zona")][0]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=False)
    for ax, col, tit in ((axes[0], "MAE", "Todos los días"), (axes[1], zona, "Días con PRB real ≥ 60 %")):
        x = np.arange(len(mods)); w = .38
        for k, h in enumerate(HORIZONTES):
            v = [te[(te.modelo == m) & (te.horizonte == h)][col].mean() for m in mods]
            ax.bar(x + (k - .5) * (w + .02), v, w, color=COL["DL"] if h == 30 else "#9fc3ee", label=f"{h} días")
        ax.set_xticks(x, [NOMBRE_MODELO[m].replace(" ", "\n", 1) for m in mods], fontsize=7.5)
        ax.set_title(tit, fontsize=9, color=TXT2); ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("MAE (p.p.)")
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=8, ncol=2,
               loc="upper center", bbox_to_anchor=(0.5, 0.02))
    fig.tight_layout()
    if ruta: guardar(fig, ruta)
    return fig


def fig_alertas_modelos(tabla_alertas: pd.DataFrame, horizonte=30, ruta=None):
    """Sensibilidad y precisión de cada modelo para las dos alertas."""
    ta = tabla_alertas.reset_index()
    ta = ta[ta.horizonte == horizonte]
    mods = _orden(ta.modelo.unique())
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for ax, a in zip(axes, ALERTAS):
        x = np.arange(len(mods)); w = .38
        for k, (met, col) in enumerate((("sensibilidad", COL[a]), ("precision", "#bcbab3"))):
            v = [ta[(ta.modelo == m) & (ta.alerta == a)][met].mean() for m in mods]
            ax.bar(x + (k - .5) * (w + .02), v, w, color=col, label=met.capitalize().replace("Precision", "Precisión"))
        ax.axhline(METAS["sensibilidad"], color=COL[a], lw=.8, ls=":")
        ax.axhline(METAS["precision"], color=TXT2, lw=.8, ls=":")
        ax.set_xticks(x, [NOMBRE_MODELO[m].replace(" ", "\n", 1) for m in mods], fontsize=7.5)
        ax.set_title(NOMBRE_ALERTA[a], fontsize=9, color=TXT2); ax.set_ylim(0, 1.05); ax.grid(axis="x", visible=False)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=8, ncol=2,
               loc="upper center", bbox_to_anchor=(0.5, 0.02))
    fig.tight_layout()
    if ruta: guardar(fig, ruta)
    return fig


def versiones() -> pd.Series:
    """Versiones de Python y de las librerías usadas (para el Anexo A y la reproducibilidad)."""
    import sys, importlib
    v = {"python": sys.version.split()[0]}
    for lib in ("pandas", "numpy", "sklearn", "prophet", "xgboost", "optuna", "shap", "neuralforecast",
                "torch", "mlflow", "matplotlib", "scipy"):
        try:
            v[lib] = importlib.import_module(lib).__version__
        except Exception:
            v[lib] = "no instalado"
    return pd.Series(v, name="versión")


def registrar_mlflow(tabla_error: pd.DataFrame, tabla_alertas: pd.DataFrame, params: dict,
                     experimento="TFM_PRB_CNT", ruta_bd="mlflow.db"):
    """Registra en MLflow (Zaharia et al., 2018) los hiperparámetros y las métricas de cada modelo.
    Usa una base de datos SQLite local (mlflow.db), que es el almacenamiento recomendado en las
    versiones actuales de MLflow. Para consultarlo: `mlflow ui --backend-store-uri sqlite:///mlflow.db`."""
    try:
        import mlflow
    except ImportError:
        print("MLflow no está instalado: se omite el registro.")
        return
    try:
        from pathlib import Path
        uri = "sqlite:///" + Path(ruta_bd).resolve().as_posix()
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment(experimento)
        te, ta = tabla_error.reset_index(), tabla_alertas.reset_index()
        for mod in te.modelo.unique():
            with mlflow.start_run(run_name=str(mod)):
                p = {"modelo": str(mod), "gracia_dias": GRACIA}
                p.update({k: v for k, v in ((params or {}).get(mod) or {}).items()})
                mlflow.log_params({k: str(v) for k, v in p.items()})
                for r in te[te.modelo == mod].itertuples():
                    for met in ("MAE", "RMSE", "MASE"):
                        val = getattr(r, met)
                        if pd.notna(val):
                            mlflow.log_metric(f"{met}_{r.enlace}_{r.horizonte}d", float(val))
                for r in ta[ta.modelo == mod].itertuples():
                    for met in ("sensibilidad", "precision", "F1", "anticipacion_media_dias"):
                        val = getattr(r, met)
                        if pd.notna(val):
                            mlflow.log_metric(f"{met}_{r.alerta}_{r.horizonte}d", float(val))
        print(f"Registrado en MLflow (experimento '{experimento}', base de datos {ruta_bd}).")
        print(f"Para verlo: mlflow ui --backend-store-uri {uri}")
    except Exception as ex:          # el registro es auxiliar: nunca debe parar el notebook
        print(f"No se pudo registrar en MLflow ({type(ex).__name__}: {ex}). Los resultados ya están guardados en resultados/.")


# =============================================================================
# 10. REVISIÓN DEL DIRECTOR (diciembre de 2026)
#     Reglas de alerta con nombre (C20), calibración del umbral en validación (C57-C59),
#     figuras nuevas (C21, C33, C47, C49, C56), explicabilidad de todos los modelos (C50),
#     error por régimen de carga (C54) y esquema final del conjunto de datos (C22).
# =============================================================================

# ---------------------------------------------------------------- 10.1 Reglas de alerta con nombre
alerta_activa_naturales = alerta_activa          # regla original: cuentan todos los días


def _laborables(T: int) -> np.ndarray:
    """True en los días laborables (lunes a viernes que no son feriado). Las matrices que reciben
    las reglas empiezan siempre el primer día del estudio (INI), por eso basta con T."""
    fechas = pd.date_range(INI, periods=T, freq="D")
    return np.asarray((fechas.day_of_week < 5) & ~fechas.isin(FERIADOS.ds))


def _pendiente_laborables(V: np.ndarray, n: int, lab: np.ndarray) -> np.ndarray:
    """Pendiente (p.p./día) de la recta de mínimos cuadrados sobre los n últimos días laborables,
    usando la fecha real de cada día como eje x."""
    T, N = V.shape
    idx = np.nonzero(lab)[0]
    Yl = np.nan_to_num(V[idx])
    t = idx.astype(float)[:, None]

    def acum(a):
        c = np.cumsum(a, axis=0).astype(float)
        s = c.copy()
        s[n:] = c[n:] - c[:-n]
        s[:n - 1] = np.nan
        return s

    sy, sty = acum(Yl), acum(t * Yl)
    st, stt = acum(np.broadcast_to(t, Yl.shape)), acum(np.broadcast_to(t * t, Yl.shape))
    with np.errstate(invalid="ignore", divide="ignore"):
        b = (n * sty - st * sy) / (n * stt - st ** 2)
    out = np.full((T, N), np.nan)
    out[idx] = b
    return out


def alerta_activa_laborables(V: np.ndarray, umbral: float, dias: int, pendiente: bool,
                             gracia: int | None = None) -> np.ndarray:
    """Igual que alerta_activa, pero los fines de semana y feriados son neutros: no cuentan para
    la racha ni la interrumpen (la carga de referencia se mide en días laborables, ITU-T E.500)."""
    gracia = GRACIA if gracia is None else gracia
    T, N = V.shape
    lab = _laborables(T)
    sobre = np.nan_to_num(V, nan=-1) > umbral
    racha = np.zeros((T, N), dtype=int)
    for t in range(T):
        previa = racha[t - 1] if t else np.zeros(N, dtype=int)
        racha[t] = np.where(sobre[t], previa + 1, 0) if lab[t] else previa
    regla = (racha >= dias) & lab[:, None]
    if pendiente:
        regla &= _pendiente_laborables(V, dias, lab) * 30 > PENDIENTE_MIN
    activa = np.zeros((T, N), dtype=bool)
    bajo = np.zeros(N, dtype=int)
    for t in range(T):
        previa = activa[t - 1] if t else np.zeros(N, dtype=bool)
        if lab[t]:
            bajo = np.where(previa & ~sobre[t], bajo + 1, 0)
            activa[t] = (previa & (sobre[t] | (bajo <= gracia))) | regla[t]
        else:
            activa[t] = previa
    return activa


# Las tres reglas que compara el trabajo (apartado 4.2.4). Solo cambia la alerta del enlace DL.
REGLAS = {
    "RL-80": {"nombre": "RL-80 · días laborables, roja 80 % (regla del trabajo)",
              "laborables": True, "accion": 80, "dias": {"planificacion": 22, "accion": 11}},
    "RN-80": {"nombre": "RN-80 · días naturales, roja 80 %",
              "laborables": False, "accion": 80, "dias": {"planificacion": 30, "accion": 15}},
    "CNT-85": {"nombre": "CNT-85 · regla original de CNT EP: días naturales, roja 85 %",
               "laborables": False, "accion": 85, "dias": {"planificacion": 30, "accion": 15}},
}
REGLA_ACTUAL = "RN-80"


def usar_regla(clave: str = "RL-80", verbose: bool = True):
    """Activa una de las reglas de REGLAS en todo el módulo: umbral de la roja (DL), número de
    días de cada alerta y forma de contarlos. Todas las funciones de alertas la usan."""
    global REGLA_ACTUAL, alerta_activa, TIPO_DIAS
    r = REGLAS[clave]
    UMBRALES["DL"]["accion"] = r["accion"]
    DIAS_REGLA.clear(); DIAS_REGLA.update(r["dias"])
    alerta_activa = alerta_activa_laborables if r["laborables"] else alerta_activa_naturales
    TIPO_DIAS = "días laborables" if r["laborables"] else "días"
    REGLA_ACTUAL = clave
    if verbose:
        print(f"Regla activa: {r['nombre']}")
        for a in ALERTAS:
            extra = " y pendiente > 5 p.p./mes" if a == "planificacion" else ""
            print(f"  {NOMBRE_ALERTA[a]}: > {UMBRALES['DL'][a]} % durante {DIAS_REGLA[a]} {TIPO_DIAS}{extra}")


def sensibilidad_regla(pred: pd.DataFrame, Y: pd.DataFrame, enlace: str = "DL",
                       reglas=("RL-80", "RN-80", "CNT-85")):
    """Repite el etiquetado de episodios y la detección de alertas con cada regla, sin cambiar
    las predicciones (apartado 4.2.4, Tabla de episodios por regla). Devuelve (episodios, alertas)."""
    actual = REGLA_ACTUAL
    filas_ep, filas_al = [], []
    try:
        for k in reglas:
            usar_regla(k, verbose=False)
            E = episodios(Y, enlace)
            t = tabla_episodios(E).reset_index()
            t.insert(0, "regla", k)
            filas_ep.append(t)
            m = metricas_alertas(casos_alerta(pred, Y, enlace)).reset_index()
            m.insert(0, "regla", k)
            filas_al.append(m)
            print(f"  {REGLAS[k]['nombre']}: hecho")
    finally:
        usar_regla(actual, verbose=False)
    ep = pd.concat(filas_ep, ignore_index=True)
    ep.columns.name = None
    return ep, pd.concat(filas_al, ignore_index=True)


# ---------------------------------------------------------------- 10.2 Calibración del umbral (C57-C59)
DELTAS_CAL = (-4, -2, 0, 2, 4, 6, 8, 10)     # margen δ sumado a la curva predicha (p.p.)
TIPOS_CASO = ["acierto", "falsa_alarma", "no_detectado"]


def casos_por_delta(pred: pd.DataFrame, Y: pd.DataFrame, enlace: str = "DL", deltas=DELTAS_CAL) -> pd.DataFrame:
    """Casos de alerta de cada modelo al sumar a su predicción cada margen δ: ŷ' = ŷ + δ.
    Sumar δ a la predicción equivale a comparar la predicción original con el umbral u − δ."""
    partes = []
    for d in deltas:
        Pd = pred.assign(y_pred=(pred.y_pred + d).clip(0, 100))
        partes.append(casos_alerta(Pd, Y, enlace).assign(delta=d))
        print(f"    δ = {d:+d} p.p.: casos calculados")
    C = pd.concat(partes, ignore_index=True)
    C["origen"], C["fecha_real"] = pd.to_datetime(C["origen"]), pd.to_datetime(C["fecha_real"])
    return C


def _metricas_conteo(tp, fp, fn, dias):
    sens = tp / (tp + fn) if tp + fn else np.nan
    prec = tp / (tp + fp) if tp + fp else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return sens, prec, f1, (dias / tp if tp else np.nan)


def resumen_por_delta(C: pd.DataFrame, pred: pd.DataFrame, enlace: str = "DL") -> pd.DataFrame:
    """Aciertos, falsas alarmas, no detectadas y métricas por modelo, horizonte, alerta y δ,
    sumando todos los orígenes (con ceros donde no hay casos)."""
    claves = ["modelo", "horizonte", "alerta", "delta"]
    combos = pred[pred.enlace == enlace][["modelo", "horizonte"]].drop_duplicates()
    deltas = sorted(C.delta.unique())
    idx = pd.MultiIndex.from_tuples([(m, h, a, d) for m, h in combos.itertuples(index=False)
                                     for a in ALERTAS for d in deltas], names=claves)
    cnt = (C.groupby(claves).tipo.value_counts().unstack(fill_value=0)
             .reindex(columns=TIPOS_CASO, fill_value=0).reindex(idx, fill_value=0))
    cnt["dias_ant"] = (C[C.tipo == "acierto"].assign(dias=lambda x: (x.fecha_real - x.origen).dt.days)
                       .groupby(claves).dias.sum().reindex(idx, fill_value=0))
    cnt = cnt.reset_index()
    cnt.columns.name = None
    res = [_metricas_conteo(*v) for v in cnt[TIPOS_CASO + ["dias_ant"]].to_numpy(dtype=float)]
    cnt[["sensibilidad", "precision", "F1", "anticipacion_dias"]] = pd.DataFrame(res, index=cnt.index)
    cnt["origenes"] = cnt.apply(lambda r: pred[(pred.modelo == r.modelo) & (pred.horizonte == r.horizonte)
                                               & (pred.enlace == enlace)].origen.nunique(), axis=1)
    return cnt


def elegir_delta(curva: pd.DataFrame) -> pd.DataFrame:
    """Para cada modelo, horizonte y alerta, el δ con mayor F1 (criterio del apartado 3.3.1).
    En caso de empate, el más cercano a 0 (la corrección más pequeña)."""
    filas = []
    for (m, h, a), g in curva.groupby(["modelo", "horizonte", "alerta"]):
        g = g.assign(_f1=g.F1.fillna(0).round(6), _abs=g.delta.abs())
        mejor = g.sort_values(["_f1", "_abs", "delta"], ascending=[False, True, True]).iloc[0]
        filas.append({"modelo": m, "horizonte": h, "alerta": a, "delta": int(mejor.delta),
                      "F1_validacion": mejor.F1, "sensibilidad_validacion": mejor.sensibilidad,
                      "precision_validacion": mejor.precision})
    return pd.DataFrame(filas)


def calibrar_umbral(pred_val: pd.DataFrame, pred_prueba: pd.DataFrame, Y: pd.DataFrame,
                    enlace: str = "DL", deltas=DELTAS_CAL) -> dict:
    """Calibración del umbral de decisión SIN fuga de información (C59):
    1. En los orígenes de VALIDACIÓN se prueban todos los δ y se elige, para cada modelo,
       horizonte y alerta, el que da mayor F1 (curva sensibilidad-precisión de validación).
    2. Ese δ se aplica FIJO a todos los orígenes de PRUEBA y se compara con no calibrar (δ = 0).
    La prueba no interviene en ninguna decisión."""
    pv, pp = pred_val[pred_val.enlace == enlace], pred_prueba[pred_prueba.enlace == enlace]
    print("  Validación (elección de δ):")
    curva_val = resumen_por_delta(casos_por_delta(pv, Y, enlace, deltas), pv, enlace)
    elegidos = elegir_delta(curva_val)
    print("  Prueba (δ fijo):")
    usar = sorted(set(elegidos.delta) | {0})
    curva_prueba = resumen_por_delta(casos_por_delta(pp, Y, enlace, usar), pp, enlace)
    filas = []
    for r in elegidos.itertuples(index=False):
        base = curva_prueba[(curva_prueba.modelo == r.modelo) & (curva_prueba.horizonte == r.horizonte)
                            & (curva_prueba.alerta == r.alerta)]
        if base.empty:
            continue
        for version, d in (("Sin calibrar", 0), ("Calibrado", r.delta)):
            x = base[base.delta == d].iloc[0]
            metas = [x.sensibilidad >= METAS["sensibilidad"], x.precision >= METAS["precision"],
                     x.anticipacion_dias >= METAS["anticipacion_dias"]]
            filas.append({"Alerta": NOMBRE_ALERTA[r.alerta], "Horizonte": r.horizonte,
                          "Modelo": NOMBRE_MODELO.get(r.modelo, r.modelo), "Versión": version,
                          "δ (p.p.)": d, "Orígenes de prueba": int(x.origenes),
                          "Anticipadas / reales": f"{int(x.acierto)} / {int(x.acierto + x.no_detectado)}",
                          "Falsas alarmas": int(x.falsa_alarma), "Sensibilidad": x.sensibilidad,
                          "Precisión": x.precision, "F1": x.F1, "Anticipación (días)": x.anticipacion_dias,
                          "Metas OE4 cumplidas": f"{sum(bool(v) for v in metas)} de 3"})
    tabla = pd.DataFrame(filas)
    tabla["Versión"] = pd.Categorical(tabla["Versión"], ["Sin calibrar", "Calibrado"])
    tabla = tabla.set_index(["Alerta", "Horizonte", "Modelo", "Versión"]).sort_index()
    return {"curva_validacion": curva_val, "deltas": elegidos, "curva_prueba": curva_prueba, "tabla": tabla}


def fig_curva_calibracion(curva: pd.DataFrame, elegidos: pd.DataFrame | None = None,
                          titulo_periodo: str = "validación", ruta=None):
    """Curva sensibilidad-precisión al variar δ, por alerta y horizonte. El círculo vacío marca
    δ = 0 (sin calibrar) y el rombo, el δ elegido en validación."""
    fig, axes = plt.subplots(2, 2, figsize=(9, 7.4), sharex=True, sharey=True)
    for i, a in enumerate(("accion", "planificacion")):
        for j, h in enumerate(HORIZONTES):
            ax = axes[i, j]
            ax.add_patch(plt.Rectangle((METAS["sensibilidad"], METAS["precision"]), 1 - METAS["sensibilidad"],
                                       1 - METAS["precision"], color="#2e7d32", alpha=0.10, lw=0))
            ax.plot(METAS["sensibilidad"], METAS["precision"], marker="*", ms=11, color="#2e7d32")
            ax.annotate("Meta OE4", (METAS["sensibilidad"], METAS["precision"]), xytext=(4, -13),
                        textcoords="offset points", fontsize=8, color="#2e7d32")
            sub = curva[(curva.alerta == a) & (curva.horizonte == h)]
            for m in _orden(sub.modelo.unique()):
                s = sub[sub.modelo == m].sort_values("delta")
                ax.plot(s.sensibilidad, s.precision, marker="o", ms=3, lw=1.3, color=COL.get(m), label=NOMBRE_MODELO[m])
                s0 = s[s.delta == 0]
                ax.scatter(s0.sensibilidad, s0.precision, s=55, facecolors="none", edgecolors=COL.get(m), lw=1.2)
                if elegidos is not None:
                    e = elegidos[(elegidos.modelo == m) & (elegidos.horizonte == h) & (elegidos.alerta == a)]
                    if len(e):
                        se = s[s.delta == int(e.delta.iloc[0])]
                        ax.scatter(se.sensibilidad, se.precision, s=45, marker="D", color=COL.get(m), zorder=5)
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            ax.set_title(f"{NOMBRE_ALERTA[a]} · {h} días", fontsize=10)
            if i == 1: ax.set_xlabel("Sensibilidad")
            if j == 0: ax.set_ylabel("Precisión")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    manejadores, nombres = axes[0, 0].get_legend_handles_labels()
    fig.legend(manejadores, nombres, frameon=False, fontsize=8, ncol=len(nombres), loc="lower center",
               bbox_to_anchor=(0.5, 0.03))
    fig.text(0.5, 0.0, f"Periodo de {titulo_periodo}. Cada punto es un margen δ (de {min(curva.delta):+d} a "
             f"{max(curva.delta):+d} p.p.); círculo vacío: sin calibrar (δ = 0); rombo: δ elegido.",
             ha="center", fontsize=8, color=TXT2)
    if ruta: guardar(fig, ruta)
    return fig


# ---------------------------------------------------------------- 10.3 Figuras nuevas
def fig_normalizacion_xgb(Y: pd.DataFrame, real: pd.DataFrame, preds: dict, origen=None, celda=None,
                          zona: float = 60, dias_hist: int = 21, ruta=None):
    """C33: en una celda cargada del periodo de validación, la serie real frente a XGBoost sin
    normalizar y normalizado. Si no se indica celda, se toma la de mayor carga real media en el
    horizonte (criterio objetivo, no la que mejor queda)."""
    origen = pd.Timestamp(origen) if origen is not None else ORIGENES_VALIDACION[-1]
    sin = preds[("Sin normalizar (versión anterior)", origen)]
    con = preds[("Normalizado (versión final)", origen)]
    R = Y.loc[sin.index, sin.columns]
    if celda is None:
        celda = R.mean().idxmax()
    H = Y.loc[:origen, celda].iloc[-dias_hist:]
    fig, ax = plt.subplots(figsize=(8.6, 3.4))
    ax.plot(H.index, H.values, color=COL["real"], lw=1.2, label="Histórico real")
    ax.plot(R.index, R[celda].values, color=COL["real"], lw=1.2, ls="--", label="Real (no visto por el modelo)")
    ax.plot(sin.index, sin[celda].values, color="#bcbab3", lw=1.6,
            label=f"XGBoost sin normalizar · MAE {np.nanmean(np.abs(sin[celda] - R[celda])):.1f}".replace(".", ","))
    ax.plot(con.index, con[celda].values, color=COL["xgboost"], lw=1.6,
            label=f"XGBoost normalizado · MAE {np.nanmean(np.abs(con[celda] - R[celda])):.1f}".replace(".", ","))
    ax.axvline(origen, color=TXT2, lw=.8)
    ax.text(origen, 0.02, " origen (t₀)", color=TXT2, fontsize=8, transform=ax.get_xaxis_transform())
    ax.axvspan(origen, R.index[-1], color="#f1f0ec", zorder=0, lw=0)
    ax.set_ylabel("Utilización de PRB DL (%)")
    ax.set_title(f"Celda {celda} · origen {origen:%d/%m/%Y} (validación)", fontsize=9, color=TXT2)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    ax.legend(frameon=False, fontsize=7.5, loc="center left", bbox_to_anchor=(1.01, 0.5))
    if ruta: guardar(fig, ruta)
    return fig, celda


def fig_regla_caso(Y: pd.DataFrame, celdas, ini="2025-09-15", fin="2025-11-30", enlace="DL", ruta=None):
    """C21: compara la regla de días naturales (RN-80) con la de días laborables (RL-80) en las
    celdas de un sitio. Sombrea fines de semana y feriados y marca dónde salta la alerta roja."""
    celdas = [c for c in celdas if c in Y.columns]
    if not celdas:
        print("Ninguna de las celdas indicadas está en el conjunto de datos.")
        return None
    u = REGLAS["RL-80"]["accion"]
    V = Y[celdas].values
    A_lab = alerta_activa_laborables(V, u, REGLAS["RL-80"]["dias"]["accion"], False)
    A_nat = alerta_activa_naturales(V, u, REGLAS["RN-80"]["dias"]["accion"], False)
    ini, fin = pd.Timestamp(ini), pd.Timestamp(fin)
    fechas = Y.index
    ventana = (fechas >= ini) & (fechas <= fin)
    lab = _laborables(len(fechas))
    fig, axes = plt.subplots(len(celdas), 1, figsize=(8.6, 2.5 * len(celdas)), sharex=True, squeeze=False)
    for k, c in enumerate(celdas):
        ax = axes[k, 0]
        for t in np.nonzero(ventana & ~lab)[0]:
            ax.axvspan(fechas[t] - pd.Timedelta(hours=12), fechas[t] + pd.Timedelta(hours=12), color="#eceae4", lw=0, zorder=0)
        ax.plot(fechas[ventana], V[ventana, k], color=COL["real"], lw=1.2, marker="o", ms=2.5)
        ax.axhline(u, color=COL["accion"], lw=1, ls=":")
        for A, etiqueta, col, y in ((A_nat, "RN-80 (días naturales)", "#8a8983", 0.08),
                                    (A_lab, "RL-80 (días laborables)", COL["accion"], 0.16)):
            inicio = A[:, k] & ~np.concatenate([[False], A[:-1, k]])
            ts = [fechas[t] for t in np.nonzero(inicio)[0] if ini <= fechas[t] <= fin]
            txt = f"{etiqueta}: alerta roja el {ts[0]:%d/%m}" if ts else f"{etiqueta}: sin alerta roja"
            for t in ts:
                ax.axvline(t, color=col, lw=1.6)
            ax.text(0.01, y, txt, transform=ax.transAxes, fontsize=8, color=col)
        ax.set_ylabel(f"{c} · PRB {enlace} (%)"); ax.set_ylim(0, 105)
    axes[-1, 0].xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    fig.text(0.5, -0.01, f"Sombreado: fines de semana y feriados. Línea de puntos: umbral de la alerta roja ({u} %).",
             ha="center", fontsize=8, color=TXT2)
    fig.tight_layout()
    if ruta: guardar(fig, ruta)
    return fig


def fig_real_vs_predicho(pred: pd.DataFrame, Y: pd.DataFrame, modelos, horizonte: int = 30,
                         pred_val: pd.DataFrame | None = None, ruta=None):
    """C47: utilización media de todas las celdas, real frente a predicha, día a día. Arriba, la
    prueba (un tramo por origen, a 30 días); abajo, el origen del 30/09/2025 de validación, que
    predice octubre sin conocer el salto del 14/10 (muestra cómo fallan los modelos ante el cambio)."""
    paneles = [("Prueba (orígenes a fin de mes, 30 días)", pred)]
    if pred_val is not None:
        pv = pred_val[pred_val.origen == pred_val.origen.min()]
        paneles.append((f"Validación · origen {pd.Timestamp(pv.origen.min()):%d/%m/%Y}", pv))
    fig, axes = plt.subplots(len(paneles), 1, figsize=(9.2, 3.2 * len(paneles)), squeeze=False)
    for ax, (titulo, P) in zip(axes[:, 0], paneles):
        P = P[(P.horizonte == horizonte) & (P.enlace == "DL")]
        celdas = sorted(set(P.celda) & set(Y.columns))
        fechas = pd.DatetimeIndex(sorted(P.fecha.unique()))
        ini = fechas.min() - pd.Timedelta(days=14)
        real = Y.loc[ini:fechas.max(), celdas].mean(axis=1)
        ax.plot(real.index, real.values, color=COL["real"], lw=1.6, label="Real")
        for m in _orden(modelos):
            s = P[P.modelo == m].groupby("fecha").y_pred.mean()
            if len(s):
                ax.plot(s.index, s.values, color=COL.get(m), lw=1.1, label=NOMBRE_MODELO.get(m, m))
        for t0 in sorted(P.origen.unique()):
            ax.axvline(pd.Timestamp(t0), color=TXT2, lw=.6, ls=":")
        if ini <= CAMBIO_NIVEL <= fechas.max():
            ax.axvline(CAMBIO_NIVEL, color=COL["accion"], lw=1, ls="--")
            ax.text(CAMBIO_NIVEL, 0.97, " 14/10/2025", color=COL["accion"], fontsize=8, va="top",
                    transform=ax.get_xaxis_transform())
        ax.set_title(titulo, fontsize=9, color=TXT2); ax.set_ylabel("PRB DL medio (%)")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    axes[0, 0].legend(frameon=False, fontsize=7.5, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    if ruta: guardar(fig, ruta)
    return fig


def tabla_sesgo(pred: pd.DataFrame, Y: pd.DataFrame, real: pd.DataFrame, horizonte: int = 30,
                zona: float = 60) -> pd.DataFrame:
    """C56: error con signo (predicho − real) cuando la carga real es >= zona: media, mediana,
    % de días infravalorados y % de días en que el error basta para no cruzar el umbral de la roja."""
    d = _errores(pred[pred.horizonte == horizonte], Y, real)
    z = d[d.y >= zona].assign(e=lambda x: x.y_pred - x.y)
    u = UMBRALES["DL"]["accion"]
    t = z.groupby("modelo").agg(n_valores=("e", "size"), sesgo_medio=("e", "mean"), sesgo_mediano=("e", "median"),
                                pct_infravalorados=("e", lambda s: (s < 0).mean() * 100))
    sobre = z[z.y > u]
    t[f"pct_real_>{u}_y_pred_<={u}"] = sobre.groupby("modelo").apply(
        lambda g: (g.y_pred <= u).mean() * 100, include_groups=False)
    return t.reindex(_orden(t.index)).round(2)


def fig_sesgo(pred: pd.DataFrame, Y: pd.DataFrame, real: pd.DataFrame, horizonte: int = 30,
              zona: float = 60, ruta=None):
    """C56: distribución del error con signo en la zona de carga alta. Los valores negativos son
    días en que el modelo predice menos carga de la real (y por eso no cruza el umbral)."""
    d = _errores(pred[pred.horizonte == horizonte], Y, real)
    z = d[d.y >= zona].assign(e=lambda x: x.y_pred - x.y)
    mods = _orden(z.modelo.unique())
    datos = [z[z.modelo == m].e.values for m in mods]
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    bp = ax.boxplot(datos, showfliers=False, widths=.55, patch_artist=True, medianprops=dict(color="white", lw=1.4))
    for caja, m in zip(bp["boxes"], mods):
        caja.set(facecolor=COL.get(m), edgecolor=COL.get(m), alpha=.85)
    ax.scatter(range(1, len(mods) + 1), [x.mean() for x in datos], color=COL["real"], marker="D", s=18, zorder=5,
               label="Media (sesgo)")
    ax.axhline(0, color=TXT2, lw=.9)
    ax.set_xticks(range(1, len(mods) + 1), [NOMBRE_MODELO[m].replace(" ", "\n", 1) for m in mods], fontsize=7.5)
    ax.set_ylabel(f"Predicho − real (p.p.)\ncuando el real ≥ {zona:.0f} %")
    ax.grid(axis="x", visible=False); ax.legend(frameon=False, fontsize=8, loc="lower right")
    if ruta: guardar(fig, ruta)
    return fig


# ---------------------------------------------------------------- 10.4 Explicabilidad de todos los modelos (C50)
def prophet_componentes(Y_hist: pd.DataFrame, celda: str, changepoint_prior_scale: float = 0.05) -> pd.DataFrame:
    """Ajusta Prophet en una celda (igual que prophet_modelo) y devuelve sus componentes sobre la
    historia: tendencia, estacionalidad semanal, efecto de los feriados y escalón del cambio de nivel."""
    from prophet import Prophet
    for nombre in ("prophet", "cmdstanpy"):
        logging.getLogger(nombre).setLevel(logging.ERROR)
    s = Y_hist[celda].dropna()
    df = pd.DataFrame({"ds": s.index, "y": s.values})
    df["cambio_nivel"] = (df.ds >= CAMBIO_NIVEL).astype(float)
    usar_cambio = 0 < df.cambio_nivel.mean() < 1
    m = Prophet(yearly_seasonality=False, weekly_seasonality=True, daily_seasonality=False,
                holidays=FERIADOS, changepoint_prior_scale=changepoint_prior_scale)
    if usar_cambio:
        m.add_regressor("cambio_nivel", standardize=False)
    m.fit(df)
    f = m.predict(df[["ds", "cambio_nivel"]])
    out = pd.DataFrame({"real": s.values, "ajuste": f.yhat.values, "tendencia": f.trend.values,
                        "semanal": f.weekly.values, "feriados": f["holidays"].values if "holidays" in f else 0.0,
                        "cambio_nivel": f["cambio_nivel"].values if usar_cambio else 0.0}, index=s.index)
    out.attrs["puntos_cambio"] = list(m.changepoints[np.abs(np.nanmean(m.params["delta"], axis=0)) > 0.01])
    return out


def fig_prophet_componentes(comp: pd.DataFrame, celda: str, ruta=None):
    fig, axes = plt.subplots(4, 1, figsize=(8.2, 7.2), sharex=True)
    axes[0].plot(comp.index, comp.real, color="#bcbab3", lw=.8, label="Real")
    axes[0].plot(comp.index, comp.ajuste, color=COL["prophet"], lw=1.2, label="Ajuste de Prophet")
    axes[0].legend(frameon=False, fontsize=7.5); axes[0].set_ylabel("PRB DL (%)")
    axes[1].plot(comp.index, comp.tendencia + comp.cambio_nivel, color=COL["prophet"], lw=1.4)
    for t in comp.attrs.get("puntos_cambio", []):
        axes[1].axvline(t, color=TXT2, lw=.5, ls=":")
    axes[1].set_ylabel("Tendencia + escalón\n(p.p.)")
    sem = comp.semanal.groupby(comp.index.dayofweek).mean()
    axes[2].plot(comp.index, comp.semanal, color=COL["prophet"], lw=.8)
    axes[2].set_ylabel("Semanal (p.p.)")
    axes[3].bar(comp.index, comp.feriados, color=COL["planificacion"], width=1)
    axes[3].set_ylabel("Feriados (p.p.)")
    axes[3].xaxis.set_major_formatter(mdates.DateFormatter("%m/%Y"))
    fig.suptitle(f"Componentes de Prophet · celda {celda}", fontsize=10, color=TXT2)
    fig.tight_layout()
    if ruta: guardar(fig, ruta)
    return fig, sem


def coeficientes_regresion(Y_hist: pd.DataFrame) -> pd.DataFrame:
    """Coeficientes de la regresión lineal de cada celda (misma especificación que regresion_lineal):
    tendencia en p.p. al mes, efecto de cada día respecto al lunes, feriado y escalón de octubre."""
    from sklearn.linear_model import LinearRegression
    nombres = ["tendencia_pp_mes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo",
               "feriado", "escalón_14oct"]
    X = _diseno(Y_hist.index)
    filas = {}
    for c in Y_hist.columns:
        y = Y_hist[c].values
        ok = ~np.isnan(y)
        if ok.sum() < 2 * M_ESTACIONAL:
            continue
        Xc = X[ok]
        usar = Xc.std(axis=0) > 0
        lr = LinearRegression().fit(Xc[:, usar], y[ok])
        coef = np.full(X.shape[1], np.nan)
        coef[usar] = lr.coef_
        coef[0] *= 30                     # p.p./día → p.p./mes
        filas[c] = coef
    return pd.DataFrame.from_dict(filas, orient="index", columns=nombres)


def fig_coeficientes_regresion(coefs: pd.DataFrame, ruta=None):
    fig, ax = plt.subplots(figsize=(7.6, 3.2))
    cols = list(coefs.columns)
    datos = [coefs[c].dropna().values for c in cols]
    bp = ax.boxplot(datos, showfliers=False, widths=.55, patch_artist=True, medianprops=dict(color="white", lw=1.4))
    for caja in bp["boxes"]:
        caja.set(facecolor=COL["lineal"], edgecolor=COL["lineal"], alpha=.85)
    ax.axhline(0, color=TXT2, lw=.9)
    ax.set_xticks(range(1, len(cols) + 1), [c.replace("_pp_mes", "\n(p.p./mes)").replace("_", " ") for c in cols], fontsize=7.5)
    ax.set_ylabel("Coeficiente (p.p. de PRB)"); ax.grid(axis="x", visible=False)
    if ruta: guardar(fig, ruta)
    return fig


def importancia_ventana_neural(arquitectura: str, params: dict | None, Y: pd.DataFrame, real: pd.DataFrame,
                               t0=None, h: int = 30, bloque: int = 7) -> pd.Series:
    """C50 para TCN y PatchTST: importancia por oclusión de la ventana de entrada. Se entrena el
    modelo con la historia hasta t0 (último origen de validación, sin tocar la prueba) y, bloque a
    bloque de `bloque` días, se sustituyen los valores de entrada por la media de la ventana de
    cada celda. La importancia es cuánto sube el MAE de los h días siguientes al ocultar ese bloque."""
    t0 = pd.Timestamp(t0) if t0 is not None else ORIGENES_VALIDACION[-1]
    p = {**NEURAL_PARAMS[arquitectura], **(params or {})}
    Yh = Y.loc[:t0]
    nf, df = ajustar_neural(arquitectura, params, Yh, h)
    fut = _fechas_futuras(Yh, h)
    R = Y.loc[fut].where(real.loc[fut])

    def mae(P):
        return float(np.nanmean(np.abs(P.values - R[P.columns].values)))

    base = mae(predecir_neural(nf, df, Yh, h))
    n = int(p["input_size"])
    ini_ventana = t0 - pd.Timedelta(days=n - 1)
    media = df[df.ds >= ini_ventana].groupby("unique_id").y.mean()
    imp = {}
    for k in range(int(np.ceil(n / bloque))):
        hasta = t0 - pd.Timedelta(days=k * bloque)
        desde = max(ini_ventana, hasta - pd.Timedelta(days=bloque - 1))
        d2 = df.copy()
        m = (d2.ds >= desde) & (d2.ds <= hasta)
        d2.loc[m, "y"] = d2.loc[m, "unique_id"].map(media).values
        imp[f"{k * bloque + 1}-{min((k + 1) * bloque, n)}"] = mae(predecir_neural(nf, d2, Yh, h)) - base
        print(f"    {arquitectura}: bloque de días {k * bloque + 1}-{min((k + 1) * bloque, n)} antes del origen")
    s = pd.Series(imp, name=arquitectura)
    s.index.name = "días antes del origen"
    s.attrs["mae_base"] = base
    return s


def fig_importancia_redes(imp: dict, ruta=None):
    fig, axes = plt.subplots(1, len(imp), figsize=(4.0 * len(imp), 3.0), squeeze=False)
    for ax, (arq, s) in zip(axes[0], imp.items()):
        ax.bar(range(len(s)), s.values, color=COL.get(arq), width=.65)
        ax.set_xticks(range(len(s)), s.index, fontsize=7, rotation=45)
        ax.set_title(f"{NOMBRE_MODELO[arq]} · MAE sin ocultar {s.attrs.get('mae_base', np.nan):.2f}".replace(".", ","),
                     fontsize=9, color=TXT2)
        ax.set_xlabel("Bloque oculto (días antes del origen)")
        ax.grid(axis="x", visible=False)
    axes[0, 0].set_ylabel("Aumento del MAE (p.p.)")
    fig.tight_layout()
    if ruta: guardar(fig, ruta)
    return fig


# ---------------------------------------------------------------- 10.5 Error por régimen de carga (C54)
def grupos_regimen(Y: pd.DataFrame, small: pd.Series | None = None) -> pd.DataFrame:
    """Clasifica cada celda con información anterior a la prueba (hasta el 31/12/2025):
    carga media en la validación, tipo de celda, subida en el cambio de nivel de octubre y
    tendencia de 2025."""
    val = Y.loc[FIN_TRAIN + pd.Timedelta(days=1):FIN_VAL]
    carga = pd.cut(val.mean(), [-np.inf, 30, 60, np.inf], labels=["< 30 %", "30-60 %", "> 60 %"])
    antes = Y.loc[CAMBIO_NIVEL - pd.Timedelta(days=14):CAMBIO_NIVEL - pd.Timedelta(days=1)].mean()
    despues = Y.loc[CAMBIO_NIVEL:CAMBIO_NIVEL + pd.Timedelta(days=13)].mean()
    subida = (despues / antes.replace(0, np.nan) - 1) * 100
    hist = Y.loc[:FIN_VAL]
    t = np.arange(len(hist), dtype=float)
    pend = {}
    for c in hist.columns:
        y = hist[c].values; ok = ~np.isnan(y)
        pend[c] = np.polyfit(t[ok], y[ok], 1)[0] * 30 if ok.sum() > 30 else np.nan
    pend = pd.Series(pend)
    g = pd.DataFrame({
        "carga_media_validacion": carga.astype(str),
        "subida_octubre": np.where(subida > 20, "sube > 20 %", "sube ≤ 20 %"),
        "tendencia_2025": np.where(pend > 1, "creciente (> 1 p.p./mes)", "estable o decreciente"),
    }, index=Y.columns)
    if small is not None:
        g["tipo"] = small.reindex(Y.columns).map({True: "small cell", False: "macrocelda"})
    g.attrs["subida_pct"], g.attrs["pendiente"] = subida, pend
    return g


def error_por_regimen(pred: pd.DataFrame, Y: pd.DataFrame, real: pd.DataFrame, grupos: pd.DataFrame,
                      horizonte: int = 30) -> pd.DataFrame:
    """MAE de cada modelo en cada grupo de celdas, para cada criterio de grupos_regimen."""
    d = _errores(pred[pred.horizonte == horizonte], Y, real)
    partes = []
    for crit in grupos.columns:
        d["grupo"] = d.celda.map(grupos[crit])
        t = d.groupby(["grupo", "modelo"]).ae.mean().unstack()
        t = t[_orden(t.columns)]
        t.insert(0, "celdas", grupos[crit].value_counts().reindex(t.index))
        t.index = pd.MultiIndex.from_product([[crit], t.index], names=["criterio", "grupo"])
        partes.append(t)
    return pd.concat(partes).round(3)


def fig_error_regimen(tabla: pd.DataFrame, criterio: str = "carga_media_validacion", ruta=None):
    t = tabla.xs(criterio, level="criterio").drop(columns="celdas")
    orden = [g for g in ["< 30 %", "30-60 %", "> 60 %"] if g in t.index] or list(t.index)
    t = t.reindex(orden)
    mods = list(t.columns)
    fig, ax = plt.subplots(figsize=(7.4, 3.0))
    x = np.arange(len(t)); w = .8 / len(mods)
    for k, m in enumerate(mods):
        ax.bar(x + (k - (len(mods) - 1) / 2) * w, t[m].values, w, color=COL.get(m), label=NOMBRE_MODELO.get(m, m))
    n = tabla.xs(criterio, level="criterio").celdas.reindex(orden)
    ax.set_xticks(x, [f"{g}\n({int(c)} celdas)" for g, c in zip(orden, n)], fontsize=8)
    ax.set_ylabel("MAE a 30 días (p.p.)"); ax.set_xlabel("Carga media de la celda en la validación")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=7.5, loc="center left", bbox_to_anchor=(1.01, 0.5))
    if ruta: guardar(fig, ruta)
    return fig


def celdas_prophet_peor(pred: pd.DataFrame, Y: pd.DataFrame, real: pd.DataFrame, grupos: pd.DataFrame,
                        horizonte: int = 30, n: int = 20) -> pd.DataFrame:
    """Celdas en las que Prophet es claramente peor que el mejor de los demás modelos (sin contar el
    ingenuo): diferencia de MAE a 30 días y características de la celda."""
    d = _errores(pred[pred.horizonte == horizonte], Y, real)
    m = d.groupby(["celda", "modelo"]).ae.mean().unstack()
    otros = [c for c in m.columns if c not in ("prophet", "naive")]
    out = pd.DataFrame({"MAE_prophet": m["prophet"], "MAE_mejor_otro": m[otros].min(axis=1),
                        "mejor_otro": m[otros].idxmin(axis=1).map(NOMBRE_MODELO)})
    out["diferencia"] = out.MAE_prophet - out.MAE_mejor_otro
    out["PRB_real_medio"] = d.groupby("celda").y.mean()
    out = out.join(grupos)
    out["subida_octubre_pct"] = grupos.attrs["subida_pct"].reindex(out.index)
    return out.sort_values("diferencia", ascending=False).head(n).round(2)


# ---------------------------------------------------------------- 10.6 Esquema final del conjunto de datos (C22)
def esquema_final(Y: pd.DataFrame, real: pd.DataFrame, E: pd.DataFrame, enlace: str = "DL") -> pd.DataFrame:
    """Tabla resumen del conjunto de datos tal como entra a los modelos: por conjunto, fechas,
    días, celdas, valores reales y rellenados, etiquetas (episodios con la regla activa) y orígenes."""
    filas = []
    for nombre, ini, fin, orig in (("Entrenamiento", INI, FIN_TRAIN, None),
                                   ("Validación", FIN_TRAIN + pd.Timedelta(days=1), FIN_VAL, origenes_validacion),
                                   ("Prueba", FIN_VAL + pd.Timedelta(days=1), FIN, origenes)):
        y, r = Y.loc[ini:fin], real.loc[ini:fin]
        e = E[(E.enlace == enlace) & (E.conjunto == conjunto(fin))]
        fila = {"Conjunto": nombre, "Fechas": f"{ini:%d/%m/%Y} a {fin:%d/%m/%Y}", "Días": len(y),
                "Celdas con datos": int(y.notna().any().sum()),
                "Valores reales": int(r.values.sum()), "Valores rellenados": int((y.notna() & ~r).values.sum()),
                "Episodios planificación": int((e.alerta == "planificacion").sum()),
                "Episodios acción inmediata": int((e.alerta == "accion").sum()),
                "Celdas con algún episodio": int(e.celda.nunique()),
                "Uso": {"Entrenamiento": "Ajuste de los modelos",
                        "Validación": "Hiperparámetros (Optuna) y calibración del umbral",
                        "Prueba": "Evaluación final (origen móvil)"}[nombre]}
        for h in HORIZONTES:
            fila[f"Orígenes a {h} días"] = len(orig(h)) if orig else 0
        filas.append(fila)
    return pd.DataFrame(filas).set_index("Conjunto")
