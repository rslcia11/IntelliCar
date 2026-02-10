import pandas as pd
import numpy as np
import xgboost as xgb
import pickle
from sklearn.model_selection import KFold
import warnings

warnings.filterwarnings("ignore")

FILE_PATH = "patiotuerca2023-02-10.csv"
MODEL_PATH = "modelo_final.pkl"
ENCODER_PATH = "mappings_modelo.pkl"


def train_and_save_production_model():
    print("Entrenando modelo...")
    df = pd.read_csv(FILE_PATH)

    df["Año"] = pd.to_numeric(df["Año"], errors="coerce")
    df["Kilómetraje"] = pd.to_numeric(df["Kilómetraje"], errors="coerce")
    df["Precio"] = pd.to_numeric(df["Precio"], errors="coerce")
    df = df.dropna(subset=["Precio", "Año", "Kilómetraje", "Marca", "Modelo"])

    df["Marca"] = df["Marca"].astype(str).str.lower().str.strip()
    df["Modelo"] = df["Modelo"].astype(str).str.lower().str.strip()

    mappings = df.groupby("Modelo")["Precio"].mean().to_dict()
    global_mean = df["Precio"].mean()

    df["Modelo_Enc"] = df["Modelo"].map(mappings).fillna(global_mean)
    df["Antiguedad"] = 2024 - df["Año"]

    X = df[["Antiguedad", "Kilómetraje", "Modelo_Enc"]]
    y = np.log1p(df["Precio"])

    constraints = (-1, -1, 1)

    model = xgb.XGBRegressor(
        n_estimators=1000,
        learning_rate=0.03,
        max_depth=5,
        monotone_constraints=constraints,
        n_jobs=-1,
        random_state=42,
    )

    model.fit(X, y)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)

    with open(ENCODER_PATH, "wb") as f:
        pickle.dump(
            {
                "mappings": mappings,
                "global_mean": global_mean,
                "marcas": sorted(df["Marca"].unique()),
            },
            f,
        )

    print(f"Modelo guardado en {MODEL_PATH}")


def run_internal_tests():
    print("\n--- PRUEBAS ---")
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    with open(ENCODER_PATH, "rb") as f:
        meta = pickle.load(f)

    def predict_price(marca, modelo, anio, km):
        modelo = modelo.lower().strip()
        mod_enc = meta["mappings"].get(modelo, meta["global_mean"])
        antiguedad = 2024 - anio

        input_data = pd.DataFrame(
            [[antiguedad, km, mod_enc]],
            columns=["Antiguedad", "Kilómetraje", "Modelo_Enc"],
        )

        pred_log = model.predict(input_data)
        return np.expm1(pred_log)[0]

    p1 = predict_price("chevrolet", "sail", 2018, 50000)
    print(f"Test 1: ${p1 * 1000:.0f}")

    p2 = predict_price("chevrolet", "sail", 2018, 150000)
    print(f"Test 2: ${p2 * 1000:.0f} (Dif: -${(p1 - p2) * 1000:.0f})")

    p3 = predict_price("chevrolet", "sail", 2010, 50000)
    print(f"Test 3: ${p3 * 1000:.0f}")


if __name__ == "__main__":
    train_and_save_production_model()
    run_internal_tests()
