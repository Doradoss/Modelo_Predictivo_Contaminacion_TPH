import streamlit as st
import pandas as pd
import numpy as np
import pickle

# ---------------------------
# 0. Funciones para cargar artefactos
# ---------------------------

@st.cache_resource
def cargar_modelo():
    with open("rf_gridsearch_final.sav", "rb") as f:
        modelo = pickle.load(f)
    return modelo

@st.cache_resource
def cargar_scaler():
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    return scaler

@st.cache_resource
def cargar_ohe():
    with open("ohe.pkl", "rb") as f:
        ohe = pickle.load(f)
    return ohe


# ---------------------------
# 1. Transformación: reproducir el 2.4 NUEVO
# ---------------------------

def transformar(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    df_raw debe tener las columnas en crudo:
    ['F1 (C6-C10)_num',
     'metal_Pb','metal_As','metal_Cr','metal_Ni','metal_Hg',
     'este','norte','altitud','anio',
     'componente ambiental','unidad de medida']
    """

    scaler = cargar_scaler()
    ohe = cargar_ohe()

    # --- 1. Numéricas en el mismo orden que el 2.4 ---
    # num_base que se usó para X_num_log en el 2.4
    num_base = [
        "F1 (C6-C10)_num",
        "TPH_num",              # no la pedimos al usuario, irá como 0.0
        "este", "norte", "altitud",
        "anio",
        "metal_Pb", "metal_As", "metal_Cr", "metal_Ni", "metal_Hg"
    ]

    # Creamos un df_num con una fila y esas columnas
    df_num = pd.DataFrame(columns=num_base)

    df_num.loc[0, "F1 (C6-C10)_num"] = df_raw.loc[0, "F1 (C6-C10)_num"]
    df_num.loc[0, "TPH_num"]         = 0.0  # no se usa en el modelo, pero el scaler lo espera
    df_num.loc[0, "este"]            = df_raw.loc[0, "este"]
    df_num.loc[0, "norte"]           = df_raw.loc[0, "norte"]
    df_num.loc[0, "altitud"]         = df_raw.loc[0, "altitud"]
    df_num.loc[0, "anio"]            = df_raw.loc[0, "anio"]
    df_num.loc[0, "metal_Pb"]        = df_raw.loc[0, "metal_Pb"]
    df_num.loc[0, "metal_As"]        = df_raw.loc[0, "metal_As"]
    df_num.loc[0, "metal_Cr"]        = df_raw.loc[0, "metal_Cr"]
    df_num.loc[0, "metal_Ni"]        = df_raw.loc[0, "metal_Ni"]
    df_num.loc[0, "metal_Hg"]        = df_raw.loc[0, "metal_Hg"]

    # --- 2. Aplicar log1p a las mismas columnas que en el 2.4 ---
    log_candidates = [
        "F1 (C6-C10)_num",
        "TPH_num",
        "metal_Pb", "metal_As", "metal_Cr", "metal_Ni", "metal_Hg"
    ]

    df_num_log = df_num.copy()
    for c in log_candidates:
        df_num_log[c] = np.log1p(np.clip(df_num_log[c].astype(float), a_min=0, a_max=None))

    # --- 3. Escalar con el RobustScaler original ---
    num_scaled = scaler.transform(df_num_log[num_base])

    num_cols_scaled = [
        c + "_log1p" if c in log_candidates else c
        for c in num_base
    ]
    df_num_scaled = pd.DataFrame(num_scaled, columns=num_cols_scaled, index=[0])

    # --- 4. One-Hot Encoding con el mismo OHE del 2.4 ---
    df_cat = pd.DataFrame({
        "componente ambiental": [df_raw.loc[0, "componente ambiental"]],
        "unidad de medida":     [df_raw.loc[0, "unidad de medida"]]
    })

    ohe_matrix = ohe.transform(df_cat)
    ohe_cols = ohe.get_feature_names_out()
    df_ohe = pd.DataFrame(ohe_matrix, columns=ohe_cols, index=[0])

    # --- 5. Unir numéricas escaladas + OHE (igual que X2_log1p_scaled) ---
    X_all = pd.concat([df_num_scaled, df_ohe], axis=1)

    # --- 6. Seleccionar SOLO las features que usó el RandomForest optimizado ---
    # Numéricas que sí entraron al modelo
    num_features_model = [
        "F1 (C6-C10)_num_log1p",
        "este",
        "norte",
        "altitud",
        "anio",
        "metal_Pb_log1p",
        "metal_As_log1p",
        "metal_Cr_log1p",
        "metal_Ni_log1p",
        "metal_Hg_log1p"
    ]

    num_cols_model = [c for c in num_features_model if c in X_all.columns]

    # Categóricas usadas en el modelo (todas las dummies de componente y unidad)
    cat_cols_model = [
        c for c in X_all.columns
        if c.startswith("componente ambiental_") or c.startswith("unidad de medida_")
    ]

    feature_cols = num_cols_model + cat_cols_model

    X_pred = X_all[feature_cols].copy()
    return X_pred


# ---------------------------
# 2. Función de predicción
# ---------------------------

def prediccion(datos_dict):
    """
    datos_dict:
    {
      'F1 (C6-C10)_num': ...,
      'metal_Pb': ..., 'metal_As': ..., 'metal_Cr': ..., 'metal_Ni': ..., 'metal_Hg': ...,
      'este': ..., 'norte': ..., 'altitud': ..., 'anio': ...,
      'componente ambiental': ...,
      'unidad de medida': ...
    }
    """
    modelo = cargar_modelo()

    df_base = pd.DataFrame([datos_dict])

    X_pred = transformar(df_base)

    y_prob = modelo.predict_proba(X_pred)[:, 1][0]
    y_pred = modelo.predict(X_pred)[0]

    return y_pred, y_prob, df_base, X_pred


# ---------------------------
# 3. Interfaz Streamlit
# ---------------------------

def main():
    st.title("Predicción de contaminación por TPH en Loreto")
    st.write(
        "Modelo: **Random Forest optimizado con GridSearch** "
        "(F1, metales pesados, coordenadas, año, componente ambiental y unidad de medida)."
    )

    st.markdown("### Datos de entrada")

    col1, col2 = st.columns(2)

    with col1:
        F1 = st.number_input("F1 (C6–C10) [mg/kg]", min_value=0.0, value=50.0, step=1.0)
        Pb = st.number_input("Plomo (Pb) [mg/kg]", min_value=0.0, value=30.0, step=1.0)
        As = st.number_input("Arsénico (As) [mg/kg]", min_value=0.0, value=10.0, step=1.0)
        Cr = st.number_input("Cromo (Cr) [mg/kg]", min_value=0.0, value=5.0, step=1.0)
        Ni = st.number_input("Níquel (Ni) [mg/kg]", min_value=0.0, value=5.0, step=1.0)
        Hg = st.number_input("Mercurio (Hg) [mg/kg]", min_value=0.0, value=0.1, step=0.01)

    with col2:
        este    = st.number_input("Coordenada Este (UTM)", value=500000.0, step=10.0)
        norte   = st.number_input("Coordenada Norte (UTM)", value=9000000.0, step=10.0)
        altitud = st.number_input("Altitud [msnm]", value=400.0, step=10.0)
        anio    = st.number_input("Año de muestreo", min_value=2000, max_value=2100, value=2024, step=1)

        componente = st.selectbox(
            "Componente ambiental",
            ["suelo", "sedimento"],
            index=1
        )

        unidad_medida = st.text_input(
            "Unidad de medida reportada",
            value="mg/kg",
            help="Debe coincidir, idealmente, con las unidades de tus datos originales (ej. mg/kg)."
        )

    if st.button("Calcular probabilidad de contaminación"):
        datos = {
            "F1 (C6-C10)_num": F1,
            "metal_Pb": Pb,
            "metal_As": As,
            "metal_Cr": Cr,
            "metal_Ni": Ni,
            "metal_Hg": Hg,
            "este": este,
            "norte": norte,
            "altitud": altitud,
            "anio": anio,
            "componente ambiental": componente,
            "unidad de medida": unidad_medida
        }

        y_pred, y_prob, df_base, X_pred = prediccion(datos)

        st.subheader("Resultado del modelo")
        st.write(f"**Probabilidad de estar contaminado:** {y_prob:.2%}")

        if y_pred == 1:
            st.error("El modelo clasifica este punto como **CONTAMINADO**.")
        else:
            st.success("El modelo clasifica este punto como **NO contaminado**.")

        with st.expander("Ver detalles de los datos usados"):
            st.markdown("**Datos ingresados (crudos):**")
            st.dataframe(df_base)
            st.markdown("**Vector que ve el modelo (tras log1p + scaler + OHE):**")
            st.dataframe(X_pred)


if __name__ == "__main__":
    main()
