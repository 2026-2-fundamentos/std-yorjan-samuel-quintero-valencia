import os

import pandas as pd


def _rango_descuento(descuento):
    if descuento == 0:
        return "0%"
    if descuento <= 0.05:
        return "1%-5%"
    if descuento <= 0.10:
        return "6%-10%"
    return "más de 10%"


def _resumir(grupo):
    ventas = grupo["Sales"].sum()
    utilidad = grupo["Profit"].sum()
    perdidas = grupo.loc[grupo["Profit"] < 0, "Profit"]
    return pd.Series(
        {
            "lines": len(grupo),
            "orders": grupo["Order ID"].nunique(),
            "sales": round(ventas, 4),
            "profit": round(utilidad, 4),
            "profit_margin": round(utilidad / ventas, 4),
            "loss_lines": len(perdidas),
            "loss_line_rate": round(len(perdidas) / len(grupo), 4),
            "lost_profit": round(-perdidas.sum(), 4),
        }
    )



def pregunta_01() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Una cadena de suministros de oficina vende mucho, pero la gerencia
    sospecha que parte de esas ventas no deja utilidad. El archivo
    `data/superstore_orders.csv.gz` tiene una fila por línea de pedido, con
    el número de pedido (`Order ID`), las ventas (`Sales`), la utilidad
    (`Profit`), el descuento aplicado (`Discount`, como proporción), el
    segmento del cliente (`Customer Segment`) y la categoría del producto
    (`Product Category`). Una utilidad negativa significa que la línea se
    vendió con pérdida.

    Use estas definiciones:

    - Margen (`profit_margin`): utilidad sobre ventas.
    - Línea con pérdida: una línea cuya utilidad es negativa.
    - `loss_line_rate`: la proporción de líneas con pérdida.
    - `lost_profit`: la suma de las pérdidas de las líneas con pérdida,
      escrita como número positivo.
    - Rango de descuento (`discount_band`): `0%` si no hubo descuento,
      `1%-5%` si fue mayor que 0 y hasta 5 %, `6%-10%` si fue mayor que 5 % y
      hasta 10 %, y `más de 10%` en otro caso.

    Genere tres archivos en `submission/`, sin el índice de Pandas y con las
    columnas en el orden indicado:

    1. `profitability_summary.csv`, con una sola fila: `lines` (cantidad de
       líneas), `orders` (pedidos distintos), `sales`, `profit`,
       `profit_margin`, `loss_lines` (cantidad de líneas con pérdida),
       `loss_line_rate` y `lost_profit`.

    2. `discount_summary.csv`, con una fila por rango de descuento, en el
       orden en que se definieron arriba: `discount_band`, `lines`, `sales`,
       `profit`, `profit_margin`, `loss_line_rate` y `lost_profit`.

    3. `priority_segments.csv`, con los cinco segmentos segmento–categoría
       que más utilidad pierden: `Customer Segment`, `Product Category`,
       `lines`, `sales`, `profit`, `profit_margin` y `lost_profit`. Considere
       solamente segmentos con al menos 100 líneas y ordénelos por
       `lost_profit` de mayor a menor.

    La función también debe retornar las tres tablas, en el mismo orden.

    Ejemplo del formato de `discount_summary.csv`:

        discount_band,lines,sales,profit,profit_margin,loss_line_rate,...
        0%,166,170539.05,29472.3789,0.1728,0.488,...
        ...
    """

    df = pd.read_csv(
        "data/superstore_orders.csv.gz",
        sep=";",
        decimal=",",
        encoding="utf-8-sig",
    )

    # 1. Resumen general (una sola fila)
    resumen = _resumir(df).to_frame().T
    resumen = resumen[
        [
            "lines",
            "orders",
            "sales",
            "profit",
            "profit_margin",
            "loss_lines",
            "loss_line_rate",
            "lost_profit",
        ]
    ]
    for columna in ["lines", "orders", "loss_lines"]:
        resumen[columna] = resumen[columna].astype(int)

    # 2. Resumen por rango de descuento, en el orden definido
    orden_rangos = ["0%", "1%-5%", "6%-10%", "más de 10%"]
    df["discount_band"] = df["Discount"].apply(_rango_descuento)
    descuentos = pd.DataFrame(
        [
            {"discount_band": rango, **_resumir(df[df["discount_band"] == rango]).to_dict()}
            for rango in orden_rangos
            if (df["discount_band"] == rango).any()
        ]
    )
    descuentos["lines"] = descuentos["lines"].astype(int)
    descuentos = descuentos[
        [
            "discount_band",
            "lines",
            "sales",
            "profit",
            "profit_margin",
            "loss_line_rate",
            "lost_profit",
        ]
    ]

    # 3. Segmentos segmento–categoría que más utilidad pierden
    filas = []
    for (segmento, categoria), grupo in df.groupby(["Customer Segment", "Product Category"]):
        fila = {"Customer Segment": segmento, "Product Category": categoria}
        fila.update(_resumir(grupo).to_dict())
        filas.append(fila)
    segmentos = pd.DataFrame(filas)
    segmentos["lines"] = segmentos["lines"].astype(int)
    segmentos = segmentos[segmentos["lines"] >= 100]
    segmentos = segmentos.sort_values("lost_profit", ascending=False).head(5)
    segmentos = segmentos[
        [
            "Customer Segment",
            "Product Category",
            "lines",
            "sales",
            "profit",
            "profit_margin",
            "lost_profit",
        ]
    ].reset_index(drop=True)

    os.makedirs("submission", exist_ok=True)
    resumen.to_csv("submission/profitability_summary.csv", index=False)
    descuentos.to_csv("submission/discount_summary.csv", index=False)
    segmentos.to_csv("submission/priority_segments.csv", index=False)

    return resumen, descuentos, segmentos
