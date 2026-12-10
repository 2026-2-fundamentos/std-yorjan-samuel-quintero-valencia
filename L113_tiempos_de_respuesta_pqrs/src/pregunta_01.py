import os

import numpy as np
import pandas as pd


def pregunta_01() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Una entidad pública recibe peticiones, quejas, reclamos y sugerencias
    (PQRS) por dos canales, la página web y las cartas, y la ley le da 15 días
    hábiles para responder cada una. Su tarea es medir si la entidad cumple
    ese plazo.

    Los archivos `data/historical_requests_web.csv.gz` y
    `data/historical_requests_letter.csv.gz` tienen una fila por solicitud
    recibida entre 2016 y 2021 por cada canal, con su identificador
    (`record_id`), la fecha de entrada (`in_date`), el día de la semana de
    entrada (`day_name`) y la fecha de respuesta (`out_date`). Si `out_date`
    está vacía, la solicitud todavía no ha sido respondida.

    Tenga en cuenta lo siguiente:

    - Algunas solicitudes aparecen repetidas: elimine las filas idénticas
      dentro de cada canal, para contar cada solicitud una sola vez. Las
      filas sin `record_id` son solicitudes válidas.
    - Llame `letter` al canal de las cartas y `web` al de la página web.
    - Los días hábiles de respuesta son los días de lunes a viernes
      posteriores a la fecha de entrada, hasta la fecha de respuesta
      incluida. Por ejemplo, una solicitud que entra un viernes y se responde
      el lunes siguiente tardó 1 día hábil. No considere los festivos.
    - Los días calendario de respuesta son la diferencia entre la fecha de
      respuesta y la de entrada.
    - Una solicitud cumple el plazo si fue respondida en 15 días hábiles o
      menos. Una solicitud pendiente no ha cumplido el plazo.
    - `on_time_rate` es la proporción de solicitudes que cumplen el plazo,
      sobre el total de solicitudes, incluidas las pendientes.
    - Las medianas de días se calculan solamente con las solicitudes
      respondidas.

    Genere tres archivos en `submission/`, sin el índice de Pandas y con las
    columnas en el orden indicado:

    1. `channel_summary.csv`, con una fila por canal, en orden alfabético:
       `channel`, `requests`, `answered`, `pending`,
       `median_business_days` y `on_time_rate`.

    2. `yearly_summary.csv`, con una fila por año de entrada y canal,
       ordenada por año y luego por canal: `year`, `channel`, `requests`,
       `pending` y `on_time_rate`.

    3. `entry_day_summary.csv`, con una fila por día de entrada, de lunes a
       domingo, con los dos canales juntos: `day_name`, `requests`,
       `median_calendar_days` y `median_business_days`.

    Observe en el tercer archivo cómo cambia la lectura del tiempo de
    respuesta según se cuenten días calendario o días hábiles.

    La función también debe retornar las tres tablas, en el mismo orden.

    Ejemplo del formato de `channel_summary.csv`:

        channel,requests,answered,pending,median_business_days,on_time_rate
        letter,28138,...
        ...
    """

    canales = []
    for canal in ["letter", "web"]:
        datos = pd.read_csv(f"data/historical_requests_{canal}.csv.gz")
        # Filas idénticas dentro del canal (las filas sin record_id se conservan)
        datos = datos.drop_duplicates()
        datos["channel"] = canal
        canales.append(datos)
    df = pd.concat(canales, ignore_index=True)

    df["in_date"] = pd.to_datetime(df["in_date"], format="%Y-%m-%d")
    df["out_date"] = pd.to_datetime(df["out_date"], format="%Y-%m-%d")
    df["year"] = df["in_date"].dt.year
    df["answered"] = df["out_date"].notna()

    # Días calendario: diferencia entre fechas
    df["calendar_days"] = (df["out_date"] - df["in_date"]).dt.days

    # Días hábiles: lunes a viernes posteriores a la entrada, hasta la
    # respuesta incluida -> busday_count cuenta el intervalo [inicio, fin)
    respondidas = df["answered"]
    inicio = (df.loc[respondidas, "in_date"] + pd.Timedelta(days=1)).values.astype("datetime64[D]")
    fin = (df.loc[respondidas, "out_date"] + pd.Timedelta(days=1)).values.astype("datetime64[D]")
    df["business_days"] = np.nan
    df.loc[respondidas, "business_days"] = np.busday_count(inicio, fin)

    # Cumple el plazo: respondida en 15 días hábiles o menos (pendiente = no cumple)
    df["on_time"] = df["answered"] & (df["business_days"] <= 15)

    # 1. Resumen por canal
    resumen_canal = (
        df.groupby("channel")
        .agg(
            requests=("channel", "size"),
            answered=("answered", "sum"),
            median_business_days=("business_days", "median"),
            on_time_rate=("on_time", "mean"),
        )
        .reset_index()
        .sort_values("channel")
    )
    resumen_canal["pending"] = resumen_canal["requests"] - resumen_canal["answered"]
    resumen_canal["answered"] = resumen_canal["answered"].astype(int)
    resumen_canal["on_time_rate"] = resumen_canal["on_time_rate"].round(4)
    resumen_canal = resumen_canal[
        ["channel", "requests", "answered", "pending", "median_business_days", "on_time_rate"]
    ].reset_index(drop=True)

    # 2. Resumen por año de entrada y canal
    resumen_anual = (
        df.groupby(["year", "channel"])
        .agg(
            requests=("channel", "size"),
            answered=("answered", "sum"),
            on_time_rate=("on_time", "mean"),
        )
        .reset_index()
        .sort_values(["year", "channel"])
    )
    resumen_anual["pending"] = (resumen_anual["requests"] - resumen_anual["answered"]).astype(int)
    resumen_anual["on_time_rate"] = resumen_anual["on_time_rate"].round(4)
    resumen_anual = resumen_anual[
        ["year", "channel", "requests", "pending", "on_time_rate"]
    ].reset_index(drop=True)

    # 3. Resumen por día de entrada (ambos canales juntos), de lunes a domingo
    orden_dias = [
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
    ]
    resumen_dias = (
        df.groupby("day_name")
        .agg(
            requests=("day_name", "size"),
            median_calendar_days=("calendar_days", "median"),
            median_business_days=("business_days", "median"),
        )
        .reindex(orden_dias)
        .reset_index()
    )
    resumen_dias = resumen_dias[
        ["day_name", "requests", "median_calendar_days", "median_business_days"]
    ]

    os.makedirs("submission", exist_ok=True)
    resumen_canal.to_csv("submission/channel_summary.csv", index=False)
    resumen_anual.to_csv("submission/yearly_summary.csv", index=False)
    resumen_dias.to_csv("submission/entry_day_summary.csv", index=False)

    return resumen_canal, resumen_anual, resumen_dias
