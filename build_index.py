import os
import glob
import logging
import chromadb
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.docstore.document import Document


def setup_logger():
    logger = logging.getLogger('vector_indexer')
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    return logger

logger = setup_logger()

def create_vector_index():
    logger.info("Запуск создания векторного индекса")

    persist_directory = "chroma_index"
    collection_name="knowledge_base"

    if os.path.exists(persist_directory):
        import shutil
        try:
            shutil.rmtree(persist_directory)
            logger.info(f"Удалена существующая папка индекса: {persist_directory}")
        except Exception as e:
            logger.error(f"Ошибка при удалении существующей папки индекса: {e}")

    os.makedirs(persist_directory)
    logger.info(f"Создана новая папка для индекса: {persist_directory}")

    documents = []
    knowledge_base_path = "knowledge_base"

    if not os.path.exists(knowledge_base_path):
        logger.error(f"Папка {knowledge_base_path} не существует!")
        return

    text_files = glob.glob(os.path.join(knowledge_base_path, "*.txt"))

    if not text_files:
        logger.error("В папке knowledge_base не найдено текстовых файлов!")
        return

    logger.info(f"Найдено {len(text_files)} текстовых файлов для обработки")

    for file_path in text_files:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()

            filename = os.path.basename(file_path)

            doc = Document(
                page_content=content,
                metadata={
                    "source": filename,
                }
            )
            documents.append(doc)

            logger.info(f"Успешно загружен файл: {filename}")

        except Exception as e:
            logger.error(f"Ошибка при чтении файла {file_path}: {e}")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=60,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )

    logger.info("Начинаем разбиение документов на чанки...")
    chunks = text_splitter.split_documents(documents)

    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i

    logger.info(f"Создано {len(chunks)} чанков из {len(documents)} документов")

    logger.info("Загружаем модель для эмбеддингов BAAI/bge-large-en-v1.5...")
    try:
        embeddings = HuggingFaceEmbeddings(
            model_name="BAAI/bge-large-en-v1.5",
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True}
        )
        logger.info("Модель эмбеддингов успешно загружена")
    except Exception as e:
        logger.error(f"Ошибка при загрузке модели эмбеддингов: {e}")
        return

    logger.info("Создаем векторный индекс...")
    try:
        Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=persist_directory,
            collection_name=collection_name,
            collection_metadata={"hnsw:space": "cosine"}
        )

        logger.info(f"Векторный индекс успешно создан и сохранен в папку {persist_directory}")

    except Exception as e:
        logger.error(f"Ошибка при создании векторного индекса: {e}")
        return

    try:
        client = chromadb.PersistentClient(path=persist_directory)
        collection = client.get_collection("langchain")
        count = collection.count()

        logger.info(f"В индекс добавлено {count} векторов")
        logger.info("Метаданные включают: chunk_id, source")

    except Exception as e:
        logger.error(f"Ошибка при получении статистики индекса: {e}")


if __name__ == "__main__":
    logger.info("=== ЗАПУСК СКРИПТА СОЗДАНИЯ ВЕКТОРНОГО ИНДЕКСА ===")
    create_vector_index()
    logger.info("=== ЗАВЕРШЕНИЕ РАБОТЫ СКРИПТА ===")