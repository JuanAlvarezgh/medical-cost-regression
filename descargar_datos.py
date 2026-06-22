"""Descarga el Medical Cost Personal Dataset a datos/costos.csv."""
from pathlib import Path
from urllib.request import urlopen

URL = "https://raw.githubusercontent.com/stedy/Machine-Learning-with-R-datasets/master/insurance.csv"
DESTINO = Path("datos/costos.csv")


def descargar():
    DESTINO.parent.mkdir(parents=True, exist_ok=True)
    print("Descargando dataset de costos medicos...")
    with urlopen(URL, timeout=60) as r:  # noqa: S310
        DESTINO.write_bytes(r.read())
    print(f"Guardado en {DESTINO}")


if __name__ == "__main__":
    descargar()
