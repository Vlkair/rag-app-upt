import os
import tempfile
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI

st.set_page_config(page_title="Asistente RAG - UPT", page_icon="🤖")
st.title("🤖 Asistente RAG sobre Documentos PDF")
st.caption("Retrieval-Augmented Generation con LangChain, FAISS y Gemini")

with st.sidebar:
    st.header("1. Cargar Documento")
    archivo_pdf = st.file_uploader("Sube un archivo PDF", type=["pdf"])
    procesar = st.button("Procesar e Indexar", type="primary")

if procesar and archivo_pdf is not None:
    with st.spinner("Extrayendo texto y generando vectores..."):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(archivo_pdf.read())
            ruta_tmp = tmp.name

        loader = PyPDFLoader(ruta_tmp)
        docs = loader.load()
        os.remove(ruta_tmp)

        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.split_documents(docs)

        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        st.session_state["vector_store"] = FAISS.from_documents(chunks, embeddings)
        st.sidebar.success(f"✅ Listo ({len(chunks)} fragmentos indexados)")
elif procesar:
    st.sidebar.warning("⚠️ Selecciona un PDF primero.")

st.header("2. Haz preguntas al documento")
pregunta = st.text_input("Escribe tu consulta:", placeholder="Ej: ¿Cuáles son las conclusiones principales?")

if st.button("Consultar"):
    if "vector_store" not in st.session_state:
        st.warning("⚠️ Primero sube y procesa un documento PDF en el panel izquierdo.")
    elif not pregunta.strip():
        st.warning("⚠️ Escribe una pregunta válida.")
    else:
        with st.spinner("Buscando contexto y generando respuesta..."):
            docs_relevantes = st.session_state["vector_store"].similarity_search(pregunta, k=3)
            contexto = "\n\n".join([d.page_content for d in docs_relevantes])

            llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.2)
            prompt = (
                "Responde la pregunta basándote únicamente en el siguiente contexto. "
                "Si la respuesta no está en el contexto, indica que no tienes esa información.\n\n"
                f"Contexto:\n{contexto}\n\nPregunta: {pregunta}"
            )
            respuesta = llm.invoke(prompt)
            st.markdown("### Respuesta:")
            texto = respuesta.content[0]["text"] if isinstance(respuesta.content, list) else respuesta.content
            st.write(texto)