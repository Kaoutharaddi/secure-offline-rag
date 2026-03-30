import streamlit as st
from core import procesar_documentos, configurar_qa

st.set_page_config(page_title="RAG Local Multidocumento", page_icon="📚", layout="wide")
st.title("Sistema de Conocimiento Universal ")
st.markdown("Sube tus documentos (PDFs) en la barra lateral y haz consultas seguras 100% offline.")

# --- BARRA LATERAL (Subida de documentos) ---
with st.sidebar:
    st.header("1. Gestión de Documentos")
    # accept_multiple_files=True es la clave para subir varios archivos a la vez
    archivos_subidos = st.file_uploader("Sube uno o varios PDFs aquí", type=["pdf"], accept_multiple_files=True)
    
    if st.button("Procesar Documentos"):
        if archivos_subidos:
            with st.spinner("Analizando y cifrando documentos en local..."):
                procesar_documentos(archivos_subidos)
            st.success(f"¡{len(archivos_subidos)} documento(s) procesado(s) con éxito!")
        else:
            st.warning("Por favor, sube al menos un documento primero.")

# --- ÁREA PRINCIPAL (Chat) ---
st.header("2. Haz tus consultas")
pregunta = st.text_input("Pregunta sobre cualquier tema incluido en los documentos:")

if pregunta:
    # Intentamos cargar el motor
    sistema_qa = configurar_qa()
    
    if sistema_qa is None:
        st.error("⚠️ La base de datos está vacía. Por favor, sube y procesa algún documento en la barra lateral primero.")
    else:
        with st.spinner("Buscando en la base de datos local y generando respuesta..."):
            respuesta = sistema_qa.invoke(pregunta)
            
            st.write("**IA:**")
            st.info(respuesta['result'])