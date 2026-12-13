"""Reporte de Data Drift con Evidently.

Compara el dataset histórico (referencia, el mismo con que se entrenó el
modelo) contra un lote "de producción" simulado con corrimientos plausibles,
guarda un reporte HTML en monitoring/reports/ e imprime las variables con
drift.

Uso (desde la raíz del repo, con los datos descargados con `dvc pull`):
    python -m pip install -r requirements-monitoring.txt
    python monitoring/drift_report.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset


RAIZ = Path(__file__).resolve().parents[1]
DATOS_REFERENCIA = RAIZ / "data" / "raw" / "customer_churn_historical.csv"
CARPETA_REPORTES = RAIZ / "monitoring" / "reports"
REPORTE_HTML = CARPETA_REPORTES / "drift_report.html"

COLUMNAS_NUMERICAS = ["tenure", "MonthlyCharges", "TotalCharges"]
SEMILLA = 42
TAMANO_LOTE = 1000


def cargar_referencia():
    if not DATOS_REFERENCIA.exists():
        raise SystemExit(
            f"No se encontró {DATOS_REFERENCIA}. Ejecutá `dvc pull` antes de generar el reporte."
        )
    datos = pd.read_csv(DATOS_REFERENCIA)
    # En producción no se conoce el target: se comparan solo las variables de entrada.
    return datos.drop(columns=["customerID", "Churn"])


def simular_lote_produccion(referencia):
    """Lote simulado: más contratos mes a mes, clientes más nuevos y cargos mensuales mayores."""
    rng = np.random.default_rng(SEMILLA)
    lote = referencia.sample(n=TAMANO_LOTE, random_state=SEMILLA).reset_index(drop=True)

    # 1) 30 % de los contratos anuales o bianuales pasan a mes a mes.
    con_contrato_largo = lote["Contract"] != "Month-to-month"
    pasan = con_contrato_largo & (rng.random(len(lote)) < 0.30)
    lote.loc[pasan, "Contract"] = "Month-to-month"

    # 2) Antigüedad menor: ~40 % menos meses en promedio.
    lote["tenure"] = (lote["tenure"] * rng.uniform(0.4, 0.8, len(lote))).round().astype("int64")

    # 3) Cargos mensuales ~15 % mayores (por ejemplo, un aumento de precios).
    lote["MonthlyCharges"] = (lote["MonthlyCharges"] * rng.uniform(1.10, 1.20, len(lote))).round(2)

    # TotalCharges coherente con los nuevos valores; nulo para clientes sin antigüedad,
    # igual que en el histórico.
    lote["TotalCharges"] = (lote["tenure"] * lote["MonthlyCharges"]).round(2)
    lote.loc[lote["tenure"] == 0, "TotalCharges"] = np.nan

    return lote


def columnas_con_drift(snapshot):
    """Devuelve [(columna, método, valor, umbral, hay_drift)] a partir del snapshot."""
    resultados = []
    for metrica in snapshot.dict()["metrics"]:
        config = metrica["config"]
        if not config["type"].endswith(":ValueDrift"):
            continue
        valor, umbral, metodo = metrica["value"], config["threshold"], config["method"]
        # Tests estadísticos: drift si p-valor < umbral. Distancias: drift si valor >= umbral.
        hay_drift = valor < umbral if "p_value" in metodo else valor >= umbral
        resultados.append((config["column"], metodo, valor, umbral, hay_drift))
    return resultados


def main():
    referencia = cargar_referencia()
    produccion = simular_lote_produccion(referencia)

    definicion = DataDefinition(
        numerical_columns=COLUMNAS_NUMERICAS,
        categorical_columns=[c for c in referencia.columns if c not in COLUMNAS_NUMERICAS],
    )
    snapshot = Report([DataDriftPreset()]).run(
        current_data=Dataset.from_pandas(produccion, data_definition=definicion),
        reference_data=Dataset.from_pandas(referencia, data_definition=definicion),
    )

    CARPETA_REPORTES.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(REPORTE_HTML))

    resultados = columnas_con_drift(snapshot)
    con_drift = [r for r in resultados if r[4]]

    print(f"Referencia: {len(referencia)} filas | Producción simulada: {len(produccion)} filas")
    print(f"Variables con drift: {len(con_drift)} de {len(resultados)}")
    for columna, metodo, valor, umbral, _ in sorted(con_drift, key=lambda r: -r[2]):
        print(f"  - {columna}: {metodo} = {valor:.3f} (umbral {umbral})")
    print(f"Reporte HTML: {REPORTE_HTML.relative_to(RAIZ)}")


if __name__ == "__main__":
    main()
