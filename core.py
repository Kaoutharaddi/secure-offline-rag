import os
import logging
from typing import Iterable

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# Paths used by the app
DB_DIR = "./bd_local"
TEMP_DIR = "./temp_docs"

# Basic logging setup; in a larger app this should be configured by the entrypoint.
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Lightweight singletons to avoid re-loading models repeatedly. If your app
# will be multi-threaded or multi-process, replace this with a thread-safe
# factory or an external service.
_EMBEDDINGS = None
_LLM = None

def get_embeddings():
    """Return a cached embeddings instance (initialise on first call).

    We cache because loading or connecting to embeddings backends can be
    expensive. Keep this function small so tests can monkeypatch it.
    """
    global _EMBEDDINGS
    if _EMBEDDINGS is None:
        logger.info("Inicializando embeddings Ollama...")
        _EMBEDDINGS = OllamaEmbeddings(model="nomic-embed-text")
    return _EMBEDDINGS


def get_llm():
    """Return a cached LLM instance (initialise on first call).

    Reusing the LLM instance avoids re-loading the model or re-opening
    connections on every request; this improves latency and resource use.
    """
    global _LLM
    if _LLM is None:
        logger.info("Inicializando LLM Ollama...")
        _LLM = Ollama(model="llama3")
    return _LLM


def procesar_documentos(archivos_subidos: Iterable, force_reindex: bool = False) -> bool:
    """Process uploaded PDF-like files and persist embeddings to a Chroma DB.

    Behaviour:
    - If `DB_DIR` does not exist, creates it and writes a fresh index.
    - If `DB_DIR` exists and `force_reindex` is False, attempts to append
      documents to the existing DB (better for incremental updates).

    Returns True on success, False on recoverable failures. Exceptions are
    logged with stack traces to help debugging.
    """
    logger.info("Procesando nuevos documentos...")

    if not archivos_subidos:
        logger.warning("No se recibieron archivos para procesar.")
        return False

    # Ensure temporary directory exists for safe writes; we delete temps
    # immediately after use to minimise disk usage.
    os.makedirs(TEMP_DIR, exist_ok=True)

    documentos_totales = []

    for archivo in archivos_subidos:
        # We write uploads to disk to reuse robust PDF parsers (PyMuPDF).
        ruta_temp = os.path.join(TEMP_DIR, archivo.name)
        try:
            with open(ruta_temp, "wb") as f:
                f.write(archivo.getbuffer())

            # Load pages/text using a proven PDF loader implementation.
            loader = PyMuPDFLoader(ruta_temp)
            documentos_totales.extend(loader.load())
        except Exception:
            # Log the exception and continue with other files. This keeps
            # the pipeline robust to single-file corruption.
            logger.exception("Error al procesar el archivo %s", getattr(archivo, "name", "<unknown>"))
        finally:
            # Best effort cleanup of temporary file.
            try:
                if os.path.exists(ruta_temp):
                    os.remove(ruta_temp)
            except Exception:
                logger.exception("No se pudo borrar el temporal %s", ruta_temp)

    if not documentos_totales:
        logger.warning("No se extrajo texto de los documentos subidos.")
        return False

    # Split text into chunks suitable for the embedding model. Tune chunk_size
    # and overlap to match your embedding/context window tradeoffs.
    logger.info("Dividiendo y vectorizando los documentos...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    fragmentos = text_splitter.split_documents(documentos_totales)

    embeddings = get_embeddings()

    try:
        if not os.path.exists(DB_DIR) or force_reindex:
            # Create or overwrite the vector DB. This is simpler but expensive
            # for large corpora, so use force_reindex only when needed.
            logger.info("Creando/reescribiendo la base de vectores en %s", DB_DIR)
            Chroma.from_documents(
                documents=fragmentos,
                embedding=embeddings,
                persist_directory=DB_DIR,
            )
        else:
            # Try to append to the existing DB to save time and compute.
            logger.info("Agregando %d fragmentos a la base existente en %s", len(fragmentos), DB_DIR)
            vectorstore = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
            try:
                # Some vectorstore implementations offer an `add_documents`
                # method for incremental updates; prefer it to full reindex.
                vectorstore.add_documents(fragmentos)
            except AttributeError:
                # If incremental add isn't available, fall back to recreate.
                logger.warning(
                    "add_documents no disponible en esta versión de Chroma; recreando índice"
                )
                Chroma.from_documents(
                    documents=fragmentos,
                    embedding=embeddings,
                    persist_directory=DB_DIR,
                )
    except Exception:
        logger.exception("Error al crear o actualizar la base de vectores")
        return False

    logger.info("Procesamiento completado exitosamente.")
    return True


def configurar_qa():
    """Build and return a RetrievalQA chain wired to the local vector DB and LLM.

    Returns a `RetrievalQA` object or None if configuration fails (e.g. DB
    not found). The returned object is ready to `.run(question)` or be used in
    a higher-level app. Keep the prompt short and explicit to reduce hallucination.
    """
    if not os.path.exists(DB_DIR):
        logger.warning("Base de datos vectorial no encontrada en %s", DB_DIR)
        return None

    embeddings = get_embeddings()
    try:
        vectorstore = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
    except Exception:
        logger.exception("No se pudo abrir la base de vectores desde %s", DB_DIR)
        return None

    llm = get_llm()

    # Prompt template: restrict the model to provided context and explicit
    # instructions to answer in Spanish and to admit when information is missing.
    template = (
        "Usa únicamente los siguientes fragmentos de contexto para responder a la pregunta.\n"
        "Eres un asistente experto en análisis de documentos.\n"
        "Si la información está en el contexto, úsala para deducir la respuesta.\n"
        "Si no sabes la respuesta o no aparece en el texto, di 'No he encontrado información sobre esto en los documentos proporcionados'.\n"
        "Responde siempre en español de forma clara, directa y profesional.\n\n"
        "Contexto: {context}\n\n"
        "Pregunta: {question}\n\n"
        "Respuesta experta:"
    )

    QA_CHAIN_PROMPT = PromptTemplate.from_template(template)

    try:
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=vectorstore.as_retriever(search_kwargs={"k": 5}),
            chain_type_kwargs={"prompt": QA_CHAIN_PROMPT},
        )
    except Exception:
        logger.exception("Error al crear el chain de RetrievalQA")
        return None

    return qa_chain