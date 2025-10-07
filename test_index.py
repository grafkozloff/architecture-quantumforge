import logging
import chromadb
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


def setup_logger():
    logger = logging.getLogger('chroma_query')
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    return logger

logger = setup_logger()

class ChromaQueryEngine:
    def __init__(self, persist_directory="chroma_index", collection_name="knowledge_base"):
        """
        Инициализация движка запросов к Chroma DB

        Args:
            persist_directory (str): Путь к папке с индексом
            collection_name (str): Название коллекции
        """
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.vectorstore = None
        self.client = None
        self.collection = None

        try:
            logger.info("Загружаем модель эмбеддингов...")

            embeddings = HuggingFaceEmbeddings(
                model_name="BAAI/bge-large-en-v1.5",
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True}
            )

            logger.info("Подключаемся к векторной базе...")

            self.vectorstore = Chroma(
                persist_directory=persist_directory,
                embedding_function=embeddings,
                collection_name=collection_name
            )
            self.client = chromadb.PersistentClient(path=persist_directory)
            self.collection = self.client.get_collection(collection_name)

            logger.info(f"Успешно подключились к базе. Коллекция: {collection_name}")

        except Exception as e:
            logger.error(f"Ошибка инициализации: {e}")
            raise

    def search(self, query_text, n_results=5):
        """
        Поиск по текстовому запросу

        Args:
            query_text (str): Текст запроса
            n_results (int): Количество возвращаемых результатов

        Returns:
            list: Список найденных документов
        """
        try:
            logger.info(f"Выполняем поиск: '{query_text}'")

            docs = self.vectorstore.similarity_search(
                query=query_text,
                k=n_results
            )

            return docs

        except Exception as e:
            logger.error(f"Ошибка поиска: {e}")
            return []

    def search_with_scores(self, query_text, n_results=5):
        """
        Поиск с возвратом оценок схожести

        Args:
            query_text (str): Текст запроса
            n_results (int): Количество возвращаемых результатов

        Returns:
            list: Список кортежей (документ, оценка)
        """
        try:
            logger.info(f"Выполняем поиск с оценками: '{query_text}'")

            docs_with_scores = self.vectorstore.similarity_search_with_score(
                query=query_text,
                k=n_results
            )

            return docs_with_scores

        except Exception as e:
            logger.error(f"Ошибка поиска с оценками: {e}")
            return []

    def format_result(self, doc, score=None, result_num=None):
        """
        Форматирует результат для вывода

        Args:
            doc: Документ LangChain
            score: Оценка схожести (опционально)
            result_num: Номер результата (опционально)
        """
        metadata = doc.metadata
        content = doc.page_content

        output = []

        if result_num is not None:
            output.append(f"\n{'='*80}")
            # if score is not None:
            #     output.append(f"РЕЗУЛЬТАТ #{result_num} (схожесть: {score:.4f})")
            # else:
            #     output.append(f"РЕЗУЛЬТАТ #{result_num}")
            # output.append(f"{'='*80}")
        else:
            output.append(f"\n{'='*80}")

        output.append(f"📂 Источник: {metadata.get('source', 'N/A')}")
        output.append(f"🔢 ID чанка: {metadata.get('chunk_id', 'N/A')}")
        output.append(f"{'-'*40}")

        output.append("📝 Содержимое:")
        if len(content) > 1000:
            output.append(content[:1000] + "...\n[текст обрезан]")
        else:
            output.append(content)

        return "\n".join(output)

    def interactive_loop(self):
        """
        Основной интерактивный цикл для запросов
        """
        logger.info("Запуск интерактивного режима")
        print("\n" + "="*60)
        print("🔍 ИНТЕРАКТИВНЫЙ ПОИСК ПО БАЗЕ ЗНАНИЙ")
        print("="*60)
        print("Доступные команды:")
        print("  - Введите поисковый запрос для поиска")
        print("  - 'scores' - включить/выключить показ оценок схожести")
        print("  - 'count' - показать количество документов в базе")
        print("  - 'limit N' - установить количество результатов (по умолчанию 5)")
        print("  - 'quit', 'exit', 'q' - выход")
        print("="*60)

        show_scores = False
        results_limit = 5

        while True:
            try:
                print(f"\nТекущие настройки: лимит={results_limit}, оценки={'вкл' if show_scores else 'выкл'}")
                user_input = input("\n🎯 Введите запрос или команду: ").strip()

                if not user_input:
                    continue

                if user_input.lower() in ['quit', 'exit', 'q']:
                    logger.info("Завершение работы по команде пользователя")
                    print("До свидания! 👋")
                    break

                elif user_input.lower() == 'scores':
                    show_scores = not show_scores
                    status = "включены" if show_scores else "выключены"
                    print(f"📊 Оценки схожести {status}")
                    continue

                elif user_input.lower() == 'count':
                    count = self.collection.count()
                    print(f"📚 Всего документов в базе: {count}")
                    continue

                elif user_input.lower().startswith('limit '):
                    try:
                        new_limit = int(user_input.split()[1])
                        if new_limit > 0:
                            results_limit = new_limit
                            print(f"✅ Лимит результатов установлен: {results_limit}")
                        else:
                            print("❌ Лимит должен быть положительным числом")
                    except (ValueError, IndexError):
                        print("❌ Неверный формат. Используйте: limit N")
                    continue

                print(f"\n🔄 Выполняю поиск: '{user_input}'")

                if show_scores:
                    results = self.search_with_scores(user_input, results_limit)
                    if results:
                        print(f"✅ Найдено результатов: {len(results)}")
                        for i, (doc, score) in enumerate(results, 1):
                            print(self.format_result(doc, score, i))
                    else:
                        print("❌ По вашему запросу ничего не найдено")
                else:
                    results = self.search(user_input, results_limit)
                    if results:
                        print(f"✅ Найдено результатов: {len(results)}")
                        for i, doc in enumerate(results, 1):
                            print(self.format_result(doc, result_num=i))
                    else:
                        print("❌ По вашему запросу ничего не найдено")

            except KeyboardInterrupt:
                logger.info("Завершение работы по Ctrl+C")
                print("\n\nЗавершение работы...")
                break
            except Exception as e:
                logger.error(f"Ошибка в основном цикле: {e}")
                print(f"❌ Произошла ошибка: {e}")

def main():
    """
    Основная функция
    """
    try:
        query_engine = ChromaQueryEngine()

        query_engine.interactive_loop()

    except Exception as e:
        logger.error(f"Не удалось запустить движок запросов: {e}")
        print(f"❌ Критическая ошибка: {e}")
        print("Проверьте:")
        print("1. Существует ли папка chroma_index")
        print("2. Корректно ли создана векторная база")
        print("3. Установлены ли все зависимости")

if __name__ == "__main__":
    main()