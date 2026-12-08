# Aplicación RAG con Python, LangChain y Streamlit

Proyecto grupal de **Retrieval-Augmented Generation (RAG)** que permite cargar documentos PDF, fragmentarlos, generar embeddings en una base vectorial FAISS y consultar información mediante Google Gemini.

## Arquitectura
1. **Ingesta:** `PyPDFLoader` + `RecursiveCharacterTextSplitter`.
2. **Embeddings y Vector Store:** `GoogleGenerativeAIEmbeddings` + `FAISS`.
3. **Recuperación y Generación:** Búsqueda por similitud (`k=3`) + `ChatGoogleGenerativeAI` (`gemini-2.5-flash`).
4. **Interfaz y Despliegue:** `Streamlit` con despliegue continuo (CI/CD) en Streamlit Community Cloud.