import os

import matplotlib

matplotlib.use("Agg")  # permite guardar la figura sin abrir ventanas

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


def build_cohort_analysis() -> pd.DataFrame:
    """
    Una tienda quiere saber si sus clientes vuelven a comprar después de su
    primera compra. Para responder, agrupe a los clientes en cohortes según
    el mes de su primera compra y mida, mes a mes, qué proporción de cada
    cohorte vuelve a comprar. Use `data/sales.csv.gz`, que tiene una fila por
    orden con su cliente (`CustomerID`) y su fecha (`OrderDate`).

    Use estas definiciones:

    - `cohort_month`: el mes de la primera compra del cliente, escrito como
      `AAAA-MM`.
    - `period_index`: los meses transcurridos desde `cohort_month`; es 0 en el
      mes de la primera compra, 1 en el mes siguiente, y así sucesivamente.
    - `active_customers`: la cantidad de clientes distintos de la cohorte que
      compraron en ese período.
    - `cohort_size`: la cantidad de clientes de la cohorte, es decir, sus
      clientes activos en el período 0.
    - `retention_rate`: `active_customers` sobre `cohort_size`.

    Genere dos archivos en `submission/`:

    1. `cohort_retention.csv`, sin el índice de Pandas, con las columnas
       `cohort_month`, `period_index`, `active_customers`, `cohort_size` y
       `retention_rate`, y una fila por cada combinación cohorte–período
       observada, ordenadas por cohorte y período.

    2. `cohort_retention_heatmap.png`, un mapa de calor de `retention_rate`
       con una fila por cohorte (eje vertical) y una columna por período
       (eje horizontal). Muestre los valores como porcentajes. Los períodos
       que todavía no se pueden observar para una cohorte no significan
       retención cero: déjelos vacíos en el mapa.

    La función también debe retornar la tabla de retención.

    Ejemplo del formato de `cohort_retention.csv`:

        cohort_month,period_index,active_customers,cohort_size,retention_rate
        2022-01,0,100,100,1.0
        2022-01,1,26,100,0.26
        ...
    """

    df = pd.read_csv("data/sales.csv.gz", parse_dates=["OrderDate"])

    # Mes de cada orden y mes de la primera compra de cada cliente
    df["order_period"] = df["OrderDate"].dt.to_period("M")
    df["cohort_period"] = df.groupby("CustomerID")["order_period"].transform("min")

    # Meses transcurridos desde la primera compra
    df["period_index"] = (
        (df["order_period"].dt.year - df["cohort_period"].dt.year) * 12
        + (df["order_period"].dt.month - df["cohort_period"].dt.month)
    )
    df["cohort_month"] = df["cohort_period"].astype(str)

    cohortes = (
        df.groupby(["cohort_month", "period_index"])["CustomerID"]
        .nunique()
        .reset_index(name="active_customers")
    )

    tamanos = (
        cohortes[cohortes["period_index"] == 0]
        .set_index("cohort_month")["active_customers"]
    )
    cohortes["cohort_size"] = cohortes["cohort_month"].map(tamanos)
    cohortes["retention_rate"] = cohortes["active_customers"] / cohortes["cohort_size"]

    cohortes = cohortes.sort_values(["cohort_month", "period_index"]).reset_index(drop=True)
    cohortes = cohortes[
        ["cohort_month", "period_index", "active_customers", "cohort_size", "retention_rate"]
    ]

    os.makedirs("submission", exist_ok=True)
    cohortes.to_csv("submission/cohort_retention.csv", index=False)

    # Mapa de calor: las celdas no observadas quedan como NaN (vacías)
    matriz = cohortes.pivot(
        index="cohort_month", columns="period_index", values="retention_rate"
    )
    valores = np.ma.masked_invalid(matriz.values.astype(float))

    fig, ax = plt.subplots(figsize=(10, 6))
    mapa = plt.get_cmap("Blues").with_extremes(bad="white")
    imagen = ax.imshow(valores, cmap=mapa, vmin=0, vmax=1, aspect="auto")

    for i in range(matriz.shape[0]):
        for j in range(matriz.shape[1]):
            valor = matriz.values[i, j]
            if not np.isnan(valor):
                ax.text(
                    j,
                    i,
                    f"{valor:.0%}",
                    ha="center",
                    va="center",
                    color="white" if valor > 0.5 else "black",
                    fontsize=9,
                )

    ax.set_xticks(range(matriz.shape[1]))
    ax.set_xticklabels(matriz.columns)
    ax.set_yticks(range(matriz.shape[0]))
    ax.set_yticklabels(matriz.index)
    ax.set_xlabel("Meses desde la primera compra (period_index)")
    ax.set_ylabel("Cohorte (mes de la primera compra)")
    ax.set_title("Retención de clientes por cohorte")
    barra = fig.colorbar(imagen, ax=ax)
    barra.ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))

    fig.tight_layout()
    fig.savefig("submission/cohort_retention_heatmap.png", dpi=150)
    plt.close(fig)

    return cohortes
