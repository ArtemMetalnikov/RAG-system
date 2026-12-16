import streamlit as st

from qdrant_client import QdrantClient
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser


# --- Настройка страницы ---
st.set_page_config(
    page_title="Конституция РФ RAG",
    layout="wide"
)

st.title("📖 RAG-система по Конституции РФ")
st.write("Задайте вопрос, и система найдёт ответ в тексте Конституции.")


# --- Настройки ---
COLLECTION_NAME = "constitution_cloud_light"

# ВАЖНО: эта модель должна совпадать с той, которой индексировали коллекцию.
# Если коллекция создавалась с BAAI/bge-m3 — укажите её (размерность 1024).
# Если с paraphrase-multilingual-MiniLM-L12-v2 — оставьте как есть (размерность 384).
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


# --- Проверка секретов ---
try:
    required_secrets = [
        "QDRANT_URL",
        "QDRANT_API_KEY",
        "GROQ_API_KEY"
    ]

    for secret in required_secrets:
        if not st.secrets.get(secret):
            st.error(f"Не найден секрет: {secret}")
            st.stop()

except Exception as e:
    st.error(f"Ошибка чтения секретов: {e}")
    st.stop()


# --- Инициализация модели эмбеддингов ---
@st.cache_resource(show_spinner="Загрузка модели эмбеддингов...")
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )


# --- Подключение к Qdrant ---
@st.cache_resource(show_spinner="Подключение к Qdrant Cloud...")
def get_qdrant_client():
    return QdrantClient(
        url=st.secrets["QDRANT_URL"],
        api_key=st.secrets["QDRANT_API_KEY"],
        timeout=30,
        check_compatibility=False  # убирает предупреждение "Failed to obtain server version"
    )


# --- Подключение к Groq ---
@st.cache_resource(show_spinner="Подключение к Groq...")
def get_llm():
    return ChatGroq(
        groq_api_key=st.secrets["GROQ_API_KEY"],
        model_name="openai/gpt-oss-120b",
        temperature=0
    )


# --- Проверка наличия коллекции (кэшируется, выполняется один раз) ---
@st.cache_resource(show_spinner="Проверка коллекции в Qdrant...")
def check_collection():
    client = get_qdrant_client()
    try:
        exists = client.collection_exists(COLLECTION_NAME)
        return exists
    except Exception as e:
        st.error(f"Ошибка проверки коллекции: {e}")
        return False


# --- Индексация документов (вызывается только по кнопке) ---
def ensure_indexed(client, embeddings):
    st.info("Начинаю индексацию Конституции...")

    try:
        # 1. Загрузка документа
        st.write("Загружаю текст Конституции...")

        loader = WebBaseLoader(
            "http://constitution.garant.ru/document/red_1/"
        )

        docs = loader.load()

        if not docs:
            st.error("Не удалось загрузить текст Конституции.")
            return False

        # 2. Разделение текста на фрагменты
        st.write("Разделяю текст на фрагменты...")

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=100
        )

        chunks = text_splitter.split_documents(docs)

        if not chunks:
            st.error("Не удалось создать фрагменты текста.")
            return False

        st.write(f"Подготовлено фрагментов: {len(chunks)}")

        # 3. Загрузка данных в Qdrant (передаём уже настроенный client, а не url/api_key)
        st.write("Загружаю данные в Qdrant Cloud...")

        QdrantVectorStore.from_documents(
            documents=chunks,
            embedding=embeddings,
            client=client,
            collection_name=COLLECTION_NAME
        )

        st.success("Индексация успешно завершена!")
        return True

    except Exception as e:
        st.error(f"Ошибка при индексации: {e}")
        return False


# --- Основная инициализация ---
try:
    st.write("1. Загружаю модель эмбеддингов...")
    embeddings = get_embeddings()

    st.write("2. Подключаюсь к Qdrant...")
    client = get_qdrant_client()

    st.write("3. Подключаюсь к Groq...")
    llm = get_llm()

    st.success("Все сервисы успешно подключены!")

except Exception as e:
    st.error(f"Ошибка инициализации: {e}")
    st.stop()


# --- Проверка индекса (кэшируется) ---
collection_exists = check_collection()

if not collection_exists:
    st.warning(
        f"Коллекция «{COLLECTION_NAME}» не найдена в Qdrant. "
        "Нажмите кнопку ниже, чтобы проиндексировать Конституцию."
    )

    if st.button("Индексировать Конституцию"):
        if ensure_indexed(client, embeddings):
            st.cache_resource.clear()  # сбрасываем кэш, чтобы check_collection пересчитался
            st.rerun()
        else:
            st.stop()

    st.stop()


# --- Создание векторного хранилища ---
vector_store = QdrantVectorStore(
    client=client,
    collection_name=COLLECTION_NAME,
    embedding=embeddings
)


# --- Поиск релевантных документов ---
retriever = vector_store.as_retriever(
    search_kwargs={"k": 5}
)


# --- Промпт для языковой модели ---
template = """
Ответь на вопрос, используя только следующий контекст.

Если ответа в контексте нет, прямо сообщи об этом.
Не придумывай информацию.

Контекст:
{context}

Вопрос:
{question}
"""

prompt = ChatPromptTemplate.from_template(template)


# --- Подготовка контекста ---
def format_docs(docs):
    return "\n\n".join(
        doc.page_content for doc in docs
    )


# --- Создание RAG-цепочки ---
rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)


# --- Пользовательский интерфейс ---
st.divider()

question = st.text_input(
    "Введите ваш вопрос о Конституции РФ:",
    placeholder="Например: Какие права и свободы гарантирует Конституция?"
)

if st.button("Найти ответ"):

    if question.strip():

        with st.spinner("Ищу информацию и формирую ответ..."):

            try:
                answer = rag_chain.invoke(question)

                st.markdown("### Ответ")
                st.write(answer)

            except Exception as e:
                st.error(f"Ошибка при генерации ответа: {e}")

    else:
        st.warning("Введите вопрос.")import streamlit as st

from qdrant_client import QdrantClient
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser


# --- Настройка страницы ---
st.set_page_config(
    page_title="Конституция РФ RAG",
    layout="wide"
)

st.title("📖 RAG-система по Конституции РФ")
st.write("Задайте вопрос, и система найдёт ответ в тексте Конституции.")


# --- Настройки ---
COLLECTION_NAME = "constitution_cloud_light"

# ВАЖНО: эта модель должна совпадать с той, которой индексировали коллекцию.
# Если коллекция создавалась с BAAI/bge-m3 — укажите её (размерность 1024).
# Если с paraphrase-multilingual-MiniLM-L12-v2 — оставьте как есть (размерность 384).
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


# --- Проверка секретов ---
try:
    required_secrets = [
        "QDRANT_URL",
        "QDRANT_API_KEY",
        "GROQ_API_KEY"
    ]

    for secret in required_secrets:
        if not st.secrets.get(secret):
            st.error(f"Не найден секрет: {secret}")
            st.stop()

except Exception as e:
    st.error(f"Ошибка чтения секретов: {e}")
    st.stop()


# --- Инициализация модели эмбеддингов ---
@st.cache_resource(show_spinner="Загрузка модели эмбеддингов...")
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )


# --- Подключение к Qdrant ---
@st.cache_resource(show_spinner="Подключение к Qdrant Cloud...")
def get_qdrant_client():
    return QdrantClient(
        url=st.secrets["QDRANT_URL"],
        api_key=st.secrets["QDRANT_API_KEY"],
        timeout=30,
        check_compatibility=False  # убирает предупреждение "Failed to obtain server version"
    )


# --- Подключение к Groq ---
@st.cache_resource(show_spinner="Подключение к Groq...")
def get_llm():
    return ChatGroq(
        groq_api_key=st.secrets["GROQ_API_KEY"],
        model_name="openai/gpt-oss-120b",
        temperature=0
    )


# --- Проверка наличия коллекции (кэшируется, выполняется один раз) ---
@st.cache_resource(show_spinner="Проверка коллекции в Qdrant...")
def check_collection():
    client = get_qdrant_client()
    try:
        exists = client.collection_exists(COLLECTION_NAME)
        return exists
    except Exception as e:
        st.error(f"Ошибка проверки коллекции: {e}")
        return False


# --- Индексация документов (вызывается только по кнопке) ---
def ensure_indexed(client, embeddings):
    st.info("Начинаю индексацию Конституции...")

    try:
        # 1. Загрузка документа
        st.write("Загружаю текст Конституции...")

        loader = WebBaseLoader(
            "http://constitution.garant.ru/document/red_1/"
        )

        docs = loader.load()

        if not docs:
            st.error("Не удалось загрузить текст Конституции.")
            return False

        # 2. Разделение текста на фрагменты
        st.write("Разделяю текст на фрагменты...")

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=100
        )

        chunks = text_splitter.split_documents(docs)

        if not chunks:
            st.error("Не удалось создать фрагменты текста.")
            return False

        st.write(f"Подготовлено фрагментов: {len(chunks)}")

        # 3. Загрузка данных в Qdrant (передаём уже настроенный client, а не url/api_key)
        st.write("Загружаю данные в Qdrant Cloud...")

        QdrantVectorStore.from_documents(
            documents=chunks,
            embedding=embeddings,
            client=client,
            collection_name=COLLECTION_NAME
        )

        st.success("Индексация успешно завершена!")
        return True

    except Exception as e:
        st.error(f"Ошибка при индексации: {e}")
        return False


# --- Основная инициализация ---
try:
    st.write("1. Загружаю модель эмбеддингов...")
    embeddings = get_embeddings()

    st.write("2. Подключаюсь к Qdrant...")
    client = get_qdrant_client()

    st.write("3. Подключаюсь к Groq...")
    llm = get_llm()

    st.success("Все сервисы успешно подключены!")

except Exception as e:
    st.error(f"Ошибка инициализации: {e}")
    st.stop()


# --- Проверка индекса (кэшируется) ---
collection_exists = check_collection()

if not collection_exists:
    st.warning(
        f"Коллекция «{COLLECTION_NAME}» не найдена в Qdrant. "
        "Нажмите кнопку ниже, чтобы проиндексировать Конституцию."
    )

    if st.button("Индексировать Конституцию"):
        if ensure_indexed(client, embeddings):
            st.cache_resource.clear()  # сбрасываем кэш, чтобы check_collection пересчитался
            st.rerun()
        else:
            st.stop()

    st.stop()


# --- Создание векторного хранилища ---
vector_store = QdrantVectorStore(
    client=client,
    collection_name=COLLECTION_NAME,
    embedding=embeddings
)


# --- Поиск релевантных документов ---
retriever = vector_store.as_retriever(
    search_kwargs={"k": 5}
)


# --- Промпт для языковой модели ---
template = """
Ответь на вопрос, используя только следующий контекст.

Если ответа в контексте нет, прямо сообщи об этом.
Не придумывай информацию.

Контекст:
{context}

Вопрос:
{question}
"""

prompt = ChatPromptTemplate.from_template(template)


# --- Подготовка контекста ---
def format_docs(docs):
    return "\n\n".join(
        doc.page_content for doc in docs
    )


# --- Создание RAG-цепочки ---
rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)


# --- Пользовательский интерфейс ---
st.divider()

question = st.text_input(
    "Введите ваш вопрос о Конституции РФ:",
    placeholder="Например: Какие права и свободы гарантирует Конституция?"
)

if st.button("Найти ответ"):

    if question.strip():

        with st.spinner("Ищу информацию и формирую ответ..."):

            try:
                answer = rag_chain.invoke(question)

                st.markdown("### Ответ")
                st.write(answer)

            except Exception as e:
                st.error(f"Ошибка при генерации ответа: {e}")

    else:
        st.warning("Введите вопрос.")
