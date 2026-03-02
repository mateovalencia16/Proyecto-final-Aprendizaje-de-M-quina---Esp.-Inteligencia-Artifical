import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import kagglehub
import umap.umap_ as umap
from sklearn.preprocessing import OrdinalEncoder, MinMaxScaler
from sklearn.cluster import KMeans
import warnings

# Librerías para el Agente de IA
from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent
from langchain_openai import ChatOpenAI

warnings.filterwarnings('ignore')

# 1. CONFIGURACIÓN DE LA PÁGINA
st.set_page_config(page_title="Análisis de Compras y Segmentación", layout="wide", page_icon="🛒")

st.title("🛒 Análisis de Comportamiento de Compra y Segmentación")
st.markdown("Este proyecto interactivo implementa un pipeline completo de Machine Learning para segmentar clientes utilizando **K-Means**, reducción de dimensionalidad con **UMAP** y un **Agente de IA** para consultas dinámicas.")

# 2. FUNCIONES CACHEADAS
@st.cache_data
def load_data():
    path = kagglehub.dataset_download("thedrzee/customer-behaviour-and-shopping-analysis-dataset")
    file_path = f'{path}/shopping_behavior_updated.csv'
    return pd.read_csv(file_path)

@st.cache_data
def preprocess_data(df):
    df_copy = df.copy()
    if 'Customer ID' in df_copy.columns:
        df_copy = df_copy.drop(columns=['Customer ID'])
        
    columnas_categoricas = df_copy.select_dtypes(include=['object']).columns
    
    encoder = OrdinalEncoder()
    df_copy[columnas_categoricas] = encoder.fit_transform(df_copy[columnas_categoricas])
    
    scaler = MinMaxScaler()
    df_scaled = pd.DataFrame(scaler.fit_transform(df_copy), columns=df_copy.columns)
    
    return df_scaled

@st.cache_data
def apply_models(df_scaled):
    kmeans = KMeans(n_clusters=4, random_state=42)
    clusters = kmeans.fit_predict(df_scaled)
    df_scaled['Cluster'] = clusters
    
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=42)
    umap_aplicado = reducer.fit_transform(df_scaled.drop(columns=['Cluster']))
    
    df_scaled['UMAP_x'] = umap_aplicado[:, 0]
    df_scaled['UMAP_y'] = umap_aplicado[:, 1]
    
    return df_scaled

# 3. EJECUCIÓN PRINCIPAL
with st.spinner("Cargando base de datos, entrenando modelos y proyectando UMAP..."):
    df_original = load_data()
    df_scaled = preprocess_data(df_original)
    df_final = apply_models(df_scaled)

# ==========================================
# 4. NAVEGACIÓN LATERAL (Reemplaza los Tabs)
# ==========================================
st.sidebar.title("Navegación del Proyecto")
st.sidebar.markdown("Selecciona la sección que deseas explorar:")

menu = st.sidebar.radio(
    "Ir a:",
    [
        "📊 Exploración de Datos", 
        "⚙️ Preprocesamiento", 
        "🤖 Clustering (K-Means)", 
        "📈 Correlación y UMAP", 
        "🔍 Correlación por Cluster",
        "💬 Agente IA"
    ]
)

st.sidebar.divider()
st.sidebar.info("Proyecto Final: Inteligencia Artificial y Aprendizaje de Máquina.")

# ==========================================
# 5. CONTENIDO DE LAS SECCIONES
# ==========================================

if menu == "📊 Exploración de Datos":
    st.header("Exploración del Dataset Original")
    num_filas = st.slider("Número de Filas a visualizar:", min_value=1, max_value=len(df_original), value=5)
    st.dataframe(df_original.head(num_filas), use_container_width=True)

elif menu == "⚙️ Preprocesamiento":
    st.header("Preprocesamiento del Espacio de Características")
    st.markdown("Se aplicó **Codificación Ordinal** a variables categóricas y **MinMaxScaler** a todo el conjunto para un cálculo de distancias equitativo.")
    st.dataframe(df_final.drop(columns=['Cluster', 'UMAP_x', 'UMAP_y']).head(15), use_container_width=True)

elif menu == "🤖 Clustering (K-Means)":
    st.header("Segmentación de Audiencias (Aprendizaje No Supervisado)")
    col1, col2 = st.columns(2)
    with col1:
        st.info("**Cluster 0: Los Caza-Ofertas Ocasionales**\n\nHombres sin suscripción que maximizan usando descuentos y códigos.")
        st.success("**Cluster 1: Las Compradoras Tradicionales**\n\nMujeres sin suscripción que no usan descuentos ni códigos.")
    with col2:
        st.warning("**Cluster 2: Los Suscriptores Inteligentes (VIPs)**\n\nHombres con suscripción activa que aprovechan descuentos.")
        st.error("**Cluster 3: Los Compradores Directos**\n\nHombres sin suscripción que pagan el precio completo.")
    st.dataframe(df_final.head(10), use_container_width=True)

elif menu == "📈 Correlación y UMAP":
    st.header("Análisis Visual General")
    st.subheader("Topología UMAP")
    fig_umap, ax_umap = plt.subplots(figsize=(10, 6))
    sns.scatterplot(data=df_final, x='UMAP_x', y='UMAP_y', hue='Cluster', palette='tab10', s=60, alpha=0.8, ax=ax_umap)
    plt.title("Proyección UMAP en Espacio 2D")
    st.pyplot(fig_umap)
    
    st.divider()
    st.subheader("Matriz de Correlación General")
    fig_corr, ax_corr = plt.subplots(figsize=(25, 20))
    corr_global = df_final.drop(columns=['Cluster', 'UMAP_x', 'UMAP_y']).corr()
    sns.heatmap(corr_global, annot=True, cmap='coolwarm', fmt='.2f', annot_kws={"size": 10}, ax=ax_corr)
    st.pyplot(fig_corr)

elif menu == "🔍 Correlación por Cluster":
    st.header("Análisis de Correlación Individual por Cluster")
    for cluster_id in range(4):
        st.subheader(f"Matriz de Correlación: Cluster {cluster_id}")
        datos_cluster = df_final[df_final['Cluster'] == cluster_id].drop(columns=['Cluster', 'UMAP_x', 'UMAP_y'])
        corr_cluster = datos_cluster.corr()
        fig, ax = plt.subplots(figsize=(12, 10))
        sns.heatmap(corr_cluster, annot=True, fmt=".2f", cmap='coolwarm', vmin=-1, vmax=1, ax=ax)
        plt.title(f"Correlación - Cluster {cluster_id} (n={len(datos_cluster)})")
        st.pyplot(fig)
        st.divider()

elif menu == "💬 Agente IA":
    st.header("Agente Inteligente de Análisis de Datos")
    st.markdown("Interactúa directamente con el dataset a través de lenguaje natural.")
    
    # ---------------------------------------------------------
    # INSERTA TU API KEY AQUÍ
    # ---------------------------------------------------------
    ## En lugar de poner la clave directamente, le decimos a Streamlit que la lea de un lugar seguro (Secretos)
    api_key = st.secrets["OPENAI_API_KEY"]
        
    if api_key and api_key != "TU_API_KEY_AQUI":
        df_agente = df_original.copy()
        df_agente['Cluster'] = df_final['Cluster']
        
        llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0, api_key=api_key)
        agente_openai = create_pandas_dataframe_agent(
            llm, 
            df_agente, 
            verbose=True, 
            allow_dangerous_code=True,
            handle_parsing_errors=True
        )
        
        # --- INICIO DE LA MEMORIA DEL CHAT ---
        if "mensajes" not in st.session_state:
            st.session_state.mensajes = []
            
        # Dibujar los mensajes guardados en el historial
        for mensaje in st.session_state.mensajes:
            with st.chat_message(mensaje["rol"]):
                st.write(mensaje["contenido"])
        # --- FIN DE LA MEMORIA DEL CHAT ---
        
        pregunta = st.chat_input("Ej: ¿Cuántos valores tiene el cluster 3?")
        
        if pregunta:
            # 1. Guardar y mostrar lo que escribió el usuario
            st.session_state.mensajes.append({"rol": "user", "contenido": pregunta})
            with st.chat_message("user"):
                st.write(pregunta)
            
            # 2. Procesar y mostrar la respuesta de la IA
            with st.chat_message("assistant"):
                with st.spinner("⏳ Analizando tus datos y generando código... por favor espera."):
                    try:
                        pregunta_forzada = pregunta + "\n\n(Important: You must use the 'Final Answer:' prefix in English, but the actual content of the final answer must be written entirely in Spanish)."
                        
                        respuesta = agente_openai.invoke(pregunta_forzada)
                        texto_respuesta = respuesta['output']
                        
                        st.write(texto_respuesta)
                        
                        # 3. Guardar la respuesta de la IA en la memoria
                        st.session_state.mensajes.append({"rol": "assistant", "contenido": texto_respuesta})
                    except Exception as e:
                        st.error(f"Hubo un problema al procesar la solicitud. Detalles: {e}")
    else:
        st.warning("⚠️ Debes reemplazar 'TU_API_KEY_AQUI' con tu verdadera clave de OpenAI.") 