import streamlit as st
import os
from qdrant_client import QdrantClient
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# --- Первым делом настраиваем страницу ---
st.set_page_config(page_title="Конституция РФ RAG", layout="wide")

# --- Настройки ---
COLLECTION_NAME = "constitution_cloud_light"
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# --- Отладочный вывод (теперь безопасен) ---
print("=== APP STARTING ===")
try:
    print(f"QDRANT_URL: {st.secrets.get('QDRANT_URL', 'NOT SET')[:30]}...")
    print(f"QDRANT_API_KEY: {'SET' if st.secrets.get('QDRANT_API_KEY') else 'NOT SET'}")
    print(f"GROQ_API_KEY: {'SET' if st.secrets.get('GROQ_API_KEY') else 'NOT SET'}")
except Exception as e:
    print(f"Error reading secrets: {e}")

# --- Инициализация ресурсов (кэшируется) ---
@st.cache_resource(show_spinner="Загрузка модели эмбеддингов...")
def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

@st.cache_resource(show_spinner="Подключение к Qdrant Cloud...")
def get_qdrant_client():
    return QdrantClient(
        url=st.secrets["QDRANT_URL"],
        api_key=st.secrets["QDRANT_API_KEY"],
    )

@st.cache_resource(show_spinner="Подключение к Groq...")
def get_llm():
    return ChatGroq(
        groq_api_key=st.secrets["GROQ_API_KEY"],
        model_name="openai/gpt-oss-120b",
        temperature=0,
    )

# --- Логика индексации (выполняется один раз) ---
def ensure_indexed(client, embeddings):
    try:
        client.get_collection(COLLECTION_NAME)
        return True  # Коллекция уже есть
    except Exception:
        st.info("Коллекция не найдена. Начинаю индексацию Конституции (это займет пару минут)...")
        try:
            # 1. Парсинг
            loader = WebBaseLoader("http://constitution.garant.ru/document/red_1/")
            docs = loader.load()
            
            # 2. Чанкинг
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
            chunks = text_splitter.split_documents(docs)
            
            # 3. Запись в Qdrant
            QdrantVectorStore.from_documents(
                chunks,
                embeddings,
                url=st.secrets["QDRANT_URL"],
                api_key=st.secrets["QDRANT_API_KEY"],
                collection_name=COLLECTION_NAME,
                force_recreate=True,
            )
            st.success("Индексация завершена!")
            return True
        except Exception as e:
            st.error(f"Ошибка при индексации: {e}")
            return False

# --- Основной интерфейс ---
st.title("📖 RAG-система по Конституции РФ")

# Инициализация
try:
    embeddings = get_embeddings()
    client = get_qdrant_client()
    llm = get_llm()
except Exception as e:
    st.error(f"Ошибка инициализации: {e}")
    st.stop()

# Проверка/создание индекса
if not ensure_indexed(client, embeddings):
    st.stop()

# Настройка Retriever и Chain
vector_store = QdrantVectorStore(
    client=client,
    collection_name=COLLECTION_NAME,
    embedding=embeddings,
)
retriever = vector_store.as_retriever(search_kwargs={"k": 5})

template = """Ответь на вопрос, используя только следующий контекст:
{context}

Вопрос: {question}
"""
prompt = ChatPromptTemplate.from_template(template)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# Поле ввода
question = st.text_input("Введите ваш вопрос о Конституции РФ:")

if question:
    with st.spinner("Ищу ответ..."):
        try:
            answer = rag_chain.invoke(question)
            st.markdown("### Ответ:")
            st.write(answer)
        except Exception as e:
            st.error(f"Ошибка при генерации ответа: {e}")