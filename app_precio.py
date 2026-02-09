import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb
import pickle
import re
from datetime import datetime

# Configuracion de pagina
st.set_page_config(
    page_title="IntelliCar Pro v6.0 - Universal Hunter", page_icon="🚗", layout="wide"
)

# Estilos CSS de "Nivel Maestro"
st.markdown(
    """
    <style>
    .main { background-color: #fcfcfc; }
    h1, h2, h3, h4, p, span { color: #111111 !important; font-family: 'Inter', sans-serif; }
    
    .stMetricValue { color: #1a1a1a !important; font-weight: 800 !important; }
    .stMetricLabel { color: #555555 !important; font-weight: 500 !important; }
    
    .prediction-card {
        background: #ffffff;
        padding: 2.5rem;
        border-radius: 20px;
        text-align: center;
        border: 2px solid #ff4b4b;
        box-shadow: 0 15px 35px rgba(255, 75, 75, 0.1);
        margin: 1.5rem 0;
    }
    
    .price-value { color: #ff4b4b; font-size: 5rem; font-weight: 900; margin: 0; }
    
    .stDataFrame { border-radius: 12px; overflow: hidden; border: 1px solid #e0e0e0; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_assets():
    try:
        with open("modelo_final.pkl", "rb") as f:
            model = pickle.load(f)
        with open("ui_metadata.pkl", "rb") as f:
            meta = pickle.load(f)

        # Pre-calcular Deal Rating para todo el dataset de busqueda para velocidad instantanea
        df = meta["search_df"].copy()
        df["Price_Real"] = df["Precio"] * 1000

        # --- BLINDAJE INTELIGENTE CONTRA DATOS FALSOS (v5.7) ---
        # 1. Calculamos la predicción base para cada auto en el dataset
        X_mass = pd.DataFrame(
            {
                "Antiguedad": 2024 - df["Año"],
                "Kilómetraje": df["Kilómetraje"],
                "Modelo_Enc": df["Modelo"]
                .str.lower()
                .map(meta["mappings"])
                .fillna(meta["global_mean"]),
            }
        )
        preds_all = np.expm1(model.predict(X_mass)) * 1000

        # 2. Filtro de "Sentido Común": Si el precio es < 40% de lo que dice la IA, es FALSO/BASURA.
        # Esto elimina los anuncios de $0, $1000 o precios señuelo imposibles.
        mask_sanity = (df["Price_Real"] > 2500) & (df["Price_Real"] >= preds_all * 0.40)
        df = df[mask_sanity]
        preds = preds_all[mask_sanity]

        mae = 1487
        diffs = preds - df["Price_Real"]

        def rating_logic(d):
            if d > mae * 1.5:
                return "🔥 Gran Oferta"
            elif d > mae * 0.5:
                return "✅ Buen Precio"
            elif d < -mae:
                return "⚠️ Sobreprecio"
            else:
                return "⚖️ Precio Justo"

        df["Calificación"] = [rating_logic(d) for d in diffs]

        # Guardar lista de modelos para busqueda avanzada (v6.0)
        meta["all_models"] = sorted(df["Modelo"].str.lower().unique())
        meta["search_df_rated"] = df

        return model, meta
    except Exception as e:
        st.error(f"Error cargando activos: {e}")
        return None, None


def extract_entities(query):
    query = query.lower()
    # Detectar Precio (ej: 10k, 10000, de 8k)
    p_val = None
    p_match = re.search(
        r"(?:precio|hasta|de|valga)\s*(\d+)\s*(k|mil|dolares|usd)?", query
    )
    if not p_match:
        p_match = re.search(r"(\d+)\s*(k|mil|dolares|usd)", query)
    if p_match:
        p_val = int(p_match.group(1))
        if p_match.group(2) in ["k", "mil"]:
            p_val *= 1000

    # Detectar KM (ej: 50k km, 60000 km)
    km_val = None
    km_match = re.search(r"(\d+)\s*(k|mil)?\s*km", query)
    if km_match:
        km_val = int(km_match.group(1))
        if km_match.group(2) in ["k", "mil"]:
            km_val *= 1000

    return p_val, km_val


try:
    model, meta = load_assets()
    if not model or not meta:
        st.error("Error técnico al iniciar.")
        st.stop()

    st.markdown(
        '<h1 style="font-size: 3.5rem; margin-bottom:0;">IntelliCar <span style="color:#ff4b4b">Pro</span> v6.0</h1>',
        unsafe_allow_html=True,
    )
    st.markdown("##### Buscador Universal: Marca • Modelo • Tipo • KM • Precio")

    tab1, tab2 = st.tabs(["💎 Simulador predictivo", "🔍 Buscador Maestro Universal"])

    with tab1:
        st.subheader("Cálculo de Valorización y Proyecciones")
        col_l, col_r = st.columns([1.2, 1])

        with col_l:
            c1, c2 = st.columns(2)
            brand = c1.selectbox(
                "Marca",
                options=meta["brands"],
                format_func=lambda x: x.title(),
                key="vl_b",
            )
            m_name = c2.selectbox(
                "Modelo",
                options=meta["brand_model_map"].get(brand, []),
                format_func=lambda x: x.title(),
                key="vl_m",
            )
            yr = st.select_slider("Año", options=range(1990, 2026), value=2018)
            km_input = st.number_input(
                "Kilometraje", min_value=0, value=65000, step=5000
            )

            if st.button("📊 Analizar Valor", use_container_width=True):
                mod_enc = meta["mappings"].get(m_name, meta["global_mean"])

                def get_p(a, k):
                    inp = pd.DataFrame(
                        [[a, k, mod_enc]],
                        columns=["Antiguedad", "Kilómetraje", "Modelo_Enc"],
                    )
                    return np.expm1(model.predict(inp))[0] * 1000

                p_now = get_p(2024 - yr, km_input)
                p_1y = get_p(2024 - yr + 1, km_input + 15000)
                p_2y = get_p(2024 - yr + 2, km_input + 30000)
                st.session_state["eval"] = {"now": p_now, "1y": p_1y, "2y": p_2y}

        with col_r:
            if "eval" in st.session_state:
                ev = st.session_state["eval"]
                st.markdown(
                    f"""
                    <div class="prediction-card">
                        <p style="margin:0; font-weight:600; font-size:1.4rem;">Valoración Actual</p>
                        <p class="price-value">${ev["now"]:,.0f}</p>
                        <hr style="border-top: 1px solid #eee;">
                        <p style="font-weight:700; color:#1a1a1a;">📉 Proyecciones de Precio Futuro</p>
                        <div style="display:flex; justify-content:space-around; margin-top:10px;">
                            <div><p style="color:#666; margin:0;">En 1 Año</p><p style="font-weight:bold; font-size:1.3rem;">${ev["1y"]:,.0f}</p></div>
                            <div><p style="color:#666; margin:0;">En 2 Años</p><p style="font-weight:bold; font-size:1.3rem;">${ev["2y"]:,.0f}</p></div>
                        </div>
                    </div>
                """,
                    unsafe_allow_html=True,
                )

    with tab2:
        st.subheader("Explorador de Mercado Universal")
        query_input = st.text_input(
            "¿Qué auto buscas?",
            placeholder='Ej: "Hilux 4x4", "Aveo de 8k", "Camioneta Toyota 50k km"',
            key="master_query_v6",
        )

        # --- MOTOR SEMÁNTICO UNIVERSAL (v6.0) ---
        q_low = query_input.lower()
        q_price, q_km = extract_entities(q_low)

        # Mapeo de Sinónimos de Categoría
        synonyms = {
            "camioneta": ["pick-up", "suv", "furgoneta", "todoterreno"],
            "auto": ["sedán", "hatchback", "coupé"],
            "carro": ["sedán", "hatchback", "coupé"],
            "familiar": ["suv", "furgoneta", "minivan"],
        }

        # Identificar Entidades en el Texto
        det_brands = [b for b in meta["brands"] if b in q_low]
        det_types = []
        for t in meta["subtipos"]:
            if t in q_low:
                det_types.append(t)
        for syn, reals in synonyms.items():
            if syn in q_low:
                for r in reals:
                    if r in meta["subtipos"] and r not in det_types:
                        det_types.append(r)

        # Identificar Modelos (Detección por palabra clave)
        det_models = []
        for m in meta["all_models"]:
            # Usamos regex para asegurar que la palabra esté aislada (evitar que 'kia' detecte algo raro si existiera)
            if re.search(rf"\b{re.escape(m)}\b", q_low):
                det_models.append(m)

        with st.expander("🛠️ Panel de Control de Filtros IA"):
            f_c1, f_c2, f_c3, f_c4 = st.columns(4)

            sel_brands = f_c1.multiselect(
                "Marcas",
                options=meta["brands"],
                default=det_brands,
                format_func=lambda x: x.title(),
            )
            sel_models = f_c2.multiselect(
                "Modelos",
                options=meta["all_models"],
                default=det_models,
                format_func=lambda x: x.title(),
            )
            sel_budget = f_c3.slider(
                "Presupuesto Máximo", 2000, 150000, q_price if q_price else 45000
            )
            sel_km_max = f_c4.slider(
                "Kilometraje Máximo", 0, 300000, q_km if q_km else 150000
            )

            sel_types = st.multiselect(
                "Tipo de Vehículo",
                options=meta["subtipos"],
                default=det_types,
                format_func=lambda x: x.title(),
            )
            sel_deals = st.multiselect(
                "Oportunidad",
                options=[
                    "🔥 Gran Oferta",
                    "✅ Buen Precio",
                    "⚖️ Precio Justo",
                    "⚠️ Sobreprecio",
                ],
                default=["🔥 Gran Oferta", "✅ Buen Precio", "⚖️ Precio Justo"],
            )

        # --- FILTRADO MAESTRO CON CASCADA INTELIGENTE (v6.5) ---
        df_full = meta["search_df_rated"].copy()

        def apply_filters(df_in, b, m, t, p, km, ds):
            # Usamos un margen inteligente del 15% por arriba del presupuesto si es una búsqueda de texto
            # para no ser tan tajantes si hay algo un poquito más caro pero mejor
            limit_p = p * 1.05 if q_price else p
            mask = (df_in["Price_Real"] <= limit_p) & (df_in["Kilómetraje"] <= km)
            if b:
                mask &= df_in["Marca"].str.lower().isin([val.lower() for val in b])
            if m:
                mask &= df_in["Modelo"].str.lower().isin([val.lower() for val in m])
            if t:
                mask &= df_in["Subtipo"].str.lower().isin([val.lower() for val in t])
            if ds:
                mask &= df_in["Calificación"].isin(ds)
            return df_in[mask]

        # Intento 1: Estricto (Todo lo seleccionado)
        res_df = apply_filters(
            df_full,
            sel_brands,
            sel_models,
            sel_types,
            sel_budget,
            sel_km_max,
            sel_deals,
        )
        use_case = "strict"

        # Cascada de Relajación si no hay resultados
        if res_df.empty:
            res_df = apply_filters(
                df_full, sel_brands, sel_models, sel_types, sel_budget, sel_km_max, None
            )
            use_case = "relaxed_deal"

        if res_df.empty:
            res_df = apply_filters(
                df_full, sel_brands, sel_models, sel_types, sel_budget, 999999, None
            )
            use_case = "relaxed_km"

        if res_df.empty:
            res_df = apply_filters(
                df_full, sel_brands, sel_models, sel_types, 999999, 999999, None
            )
            use_case = "relaxed_price"

        # --- ORDENAMIENTO POR RELEVANCIA (v6.8) ---
        # Si el usuario especificó un precio (ej: 10k), ordenamos por PROXIMIDAD a ese monto
        if q_price:
            res_df["_relevance"] = (res_df["Price_Real"] - q_price).abs()
            res_df = res_df.sort_values(by="_relevance", ascending=True).drop(
                columns=["_relevance"]
            )
        else:
            # Si no hay precio objetivo, ordenamos de menor a mayor como siempre
            res_df = res_df.sort_values(by="Price_Real", ascending=True)

        # Dashboard de Resultados v6.5+
        if not res_df.empty:
            if use_case != "strict":
                st.info(
                    f"💡 **Modo Inteligente:** No encontramos coincidencias exactas, pero aquí tienes los vehículos más cercanos a tu búsqueda de **{', '.join(sel_brands) if sel_brands else 'este tipo'}**."
                )
            elif q_price:
                st.success(
                    f"🎯 **Resultados Optimistas:** Ordenando por cercanía a tu presupuesto de **${q_price:,.0f}**."
                )

            d1, d2, d3 = st.columns(3)
            d1.metric("Resultados Encontrados", f"{len(res_df)}")
            d2.metric(
                "Oportunidades",
                f"{len(res_df[res_df['Calificación'].str.contains('Oferta')])}",
            )
            d3.metric("Precio Promedio", f"${res_df['Price_Real'].mean():,.0f}")

            st.markdown("### 📄 Listado de Vehículos Disponibles")

            # --- CONEXIÓN CON MERCADO REAL (v7.0) ---
            # Generar Link de búsqueda externo
            def make_link(r):
                query = f"comprar {r['Marca']} {r['Modelo']} {r['Año']} ecuador"
                return f"https://www.google.com/search?q={query.replace(' ', '+')}"

            res_df["Link de Compra"] = res_df.apply(make_link, axis=1)

            final_view = res_df[
                [
                    "Marca",
                    "Modelo",
                    "Año",
                    "Kilómetraje",
                    "Price_Real",
                    "Calificación",
                    "Link de Compra",
                ]
            ]
            final_view.columns = [
                "Marca",
                "Modelo",
                "Año",
                "KM",
                "Precio USD",
                "Análisis",
                "🔍 Ver",
            ]

            # Formateo visual de datos
            final_view["Precio USD"] = final_view["Precio USD"].map("${:,.0f}".format)
            final_view["Kilometraje"] = final_view["KM"].map("{:,.0f} km".format)

            # Renderizado con configuración de columnas de Streamlit (Link clicable)
            st.dataframe(
                final_view[
                    [
                        "Marca",
                        "Modelo",
                        "Año",
                        "Kilometraje",
                        "Precio USD",
                        "Análisis",
                        "🔍 Ver",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "🔍 Ver": st.column_config.LinkColumn(
                        "🔍 Ir al Mercado",
                        help="Haz clic para ver anuncios reales de este auto en Google/Portales",
                        validate=r"^https://.*",
                        display_text="Ver Anuncios",
                    )
                },
            )
        else:
            st.warning(
                "❌ No se encontró nada ni siquiera relajando los filtros. Prueba con una marca o modelo diferente."
            )

    st.markdown("---")
    st.markdown(
        '<p style="text-align: center; color: #888;">IntelliCar Pro v7.0 | Market Bridge Edition | Real-Time Sentiment Analysis</p>',
        unsafe_allow_html=True,
    )

except Exception as e:
    st.error(f"Error crítico en el Buscador v7.0: {e}")
