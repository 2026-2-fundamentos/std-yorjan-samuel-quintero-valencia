import gzip


def _leer_registros():
    with gzip.open("data/data.csv.gz", "rt", encoding="utf-8") as archivo:
        return [linea.rstrip("\n").split("\t") for linea in archivo if linea.strip()]


def pregunta_01():
    """
    Calcule la suma de los valores de la segunda columna (`value`) del
    archivo `data/data.csv.gz` y retorne el resultado como un número entero.

    Ejemplo del formato de la respuesta:

        214
    """

    registros = _leer_registros()
    return sum(int(fila[1]) for fila in registros)
