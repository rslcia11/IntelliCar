import pandas as pd
import pickle
import warnings

warnings.filterwarnings("ignore")

FILE_PATH = "patiotuerca2023-02-10.csv"
META_PATH = "ui_metadata.pkl"


def generate_ui_metadata():
    print("Generando metadatos para la UI...")
    df = pd.read_csv(FILE_PATH)

    df["Año"] = pd.to_numeric(df["Año"], errors="coerce")
    df["Precio"] = pd.to_numeric(df["Precio"], errors="coerce")
    df = df.dropna(subset=["Precio", "Año", "Marca", "Modelo"])

    df["Marca"] = df["Marca"].astype(str).str.lower().str.strip()
    df["Modelo"] = df["Modelo"].astype(str).str.lower().str.strip()
    df["Subtipo"] = (
        df.iloc[:, 7].astype(str).str.lower().str.strip()
    )  # Usamos iloc por el encoding

    # Mapeo de Marca -> Modelos únicos
    brand_model_map = {}
    for brand in df["Marca"].unique():
        brand_model_map[brand] = sorted(df[df["Marca"] == brand]["Modelo"].unique())

    # Mapeo de Modelo -> Subtipo mas frecuente (para autocompletado)
    model_subtipo_map = (
        df.groupby("Modelo")["Subtipo"]
        .agg(lambda x: x.value_counts().index[0])
        .to_dict()
    )

    # Mapeo de precios para encoding
    mappings = df.groupby("Modelo")["Precio"].mean().to_dict()
    global_mean = df["Precio"].mean()

    # Guardar version ligera del dataset para busqueda por presupuesto
    search_df = df[["Marca", "Modelo", "Año", "Kilómetraje", "Precio"]].copy()
    search_df["Subtipo"] = df.iloc[:, 7]  # Nombre original para mostrar
    # Limpiamos para visualizacion
    search_df["Marca"] = search_df["Marca"].str.title()
    search_df["Modelo"] = search_df["Modelo"].str.title()

    with open(META_PATH, "wb") as f:
        pickle.dump(
            {
                "brand_model_map": brand_model_map,
                "mappings": mappings,
                "global_mean": global_mean,
                "brands": sorted(df["Marca"].unique()),
                "subtipos": sorted(df["Subtipo"].unique()),
                "model_subtipo_map": model_subtipo_map,
                "search_df": search_df,
            },
            f,
        )

    print(f"Metadatos, subtipos y dataset de busqueda guardados en {META_PATH}")


if __name__ == "__main__":
    generate_ui_metadata()
