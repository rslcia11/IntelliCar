import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import KFold, train_test_split
from sklearn.metrics import mean_absolute_error
import warnings

warnings.filterwarnings("ignore")

FILE_PATH = "patiotuerca2023-02-10.csv"
TARGET_COL = "Precio"


def ultimate_analysis():
    print("Analizando...")
    df = pd.read_csv(FILE_PATH)

    df["Año"] = pd.to_numeric(df["Año"], errors="coerce")
    df["Kilómetraje"] = pd.to_numeric(df["Kilómetraje"], errors="coerce")
    df[TARGET_COL] = pd.to_numeric(df[TARGET_COL], errors="coerce")
    df = df.dropna(subset=[TARGET_COL, "Año", "Kilómetraje", "Marca", "Modelo"])

    df["KM_Bin"] = (df["Kilómetraje"] // 5000) * 5000

    groups = df.groupby(["Marca", "Modelo", "Año", "KM_Bin"])[TARGET_COL]
    group_stats = groups.agg(["count", "std", "mean"])
    group_stats = group_stats[group_stats["count"] > 1]

    print(f"Grupos identicos: {len(group_stats)}")

    df["Antiguedad"] = 2024 - df["Año"]
    df["KM_per_Year"] = df["Kilómetraje"] / (df["Antiguedad"] + 1)

    df["Modelo_Enc"] = 0.0
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    for tr_idx, val_idx in kf.split(df):
        m_map = df.iloc[tr_idx].groupby("Modelo")[TARGET_COL].mean()
        df.iloc[val_idx, df.columns.get_loc("Modelo_Enc")] = df.iloc[val_idx][
            "Modelo"
        ].map(m_map)
    df["Modelo_Enc"].fillna(df[TARGET_COL].mean(), inplace=True)

    df["BrandYear"] = df["Marca"] + "_" + df["Año"].astype(str)
    df["BrandYear_Enc"] = 0.0
    for tr_idx, val_idx in kf.split(df):
        by_map = df.iloc[tr_idx].groupby("BrandYear")[TARGET_COL].mean()
        df.iloc[val_idx, df.columns.get_loc("BrandYear_Enc")] = df.iloc[val_idx][
            "BrandYear"
        ].map(by_map)
    df["BrandYear_Enc"].fillna(df[TARGET_COL].mean(), inplace=True)

    X = df[["Antiguedad", "Kilómetraje", "KM_per_Year", "Modelo_Enc", "BrandYear_Enc"]]
    y = np.log1p(df[TARGET_COL])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42
    )

    model = xgb.XGBRegressor(
        n_estimators=3000,
        learning_rate=0.015,
        max_depth=8,
        subsample=0.85,
        colsample_bytree=0.85,
        n_jobs=-1,
        random_state=42,
        objective="reg:absoluteerror",
    )

    model.fit(X_train, y_train)

    preds = np.expm1(model.predict(X_test))
    actuals = np.expm1(y_test)
    mae = mean_absolute_error(actuals, preds)

    print(f"MAE: {mae:.4f}")


if __name__ == "__main__":
    ultimate_analysis()
