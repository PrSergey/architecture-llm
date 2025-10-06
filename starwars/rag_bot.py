import os
import sys
from typing import List, Dict, Any
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import OpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.memory import ConversationBufferMemory
from langchain.callbacks.streaming_stdout import StreamingStdOutCallbackHandler

# Настройки
INDEX_PATH = "faiss_index"
OPENAI_API_KEY = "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"

# Проверка наличия API ключа
if not OPENAI_API_KEY:
    print("Ошибка: OPENAI_API_KEY не установлен в переменных окружения")
    print("Установите его с помощью команды: export OPENAI_API_KEY='ваш-ключ'")
    sys.exit(1)

class RAGBot:
    def __init__(self, index_path: str = INDEX_PATH):
        """
        Инициализация RAG-бота с загрузкой векторного индекса и настройкой компонентов.

        Args:
            index_path: Путь к векторному индексу FAISS
        """
        self.load_index(index_path)
        self.setup_llm()
        self.setup_prompt_templates()
        self.setup_retrieval_qa()

    def load_index(self, index_path: str):
        """Загрузка векторного индекса"""
        print("Загрузка эмбеддинг-модели...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'}
        )

        print(f"Загрузка векторного индекса из {index_path}...")
        self.vectorstore = FAISS.load_local(
            index_path,
            self.embeddings,
            allow_dangerous_deserialization=True
        )

        # Настройка ретривера с возвратом 4 наиболее релевантных документов
        self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": 4})

    def setup_llm(self):
        """Настройка модели LLM"""
        # Используем OpenAI для генерации ответов
        self.llm = OpenAI(
            temperature=0.2,  # Низкая температура для более детерминированных ответов
            model_name="gpt-3.5-turbo-instruct",  # Используем доступную модель
            openai_api_key=OPENAI_API_KEY,
            max_tokens=1024,  # Ограничение длины ответа
            streaming=True,  # Потоковый вывод ответа
            callbacks=[StreamingStdOutCallbackHandler()]  # Показывает ответ по мере генерации
        )

    def setup_prompt_templates(self):
        """Создание шаблонов промптов с Few-shot и Chain-of-Thought"""
        # Подготовка Few-shot примеров
        few_shot_examples = """
Q: Кто создал Plasma Blade?
A: Я анализирую информацию об оружии Plasma Blade:
1. В базе данных указано, что технология Plasma Blade была изобретена древними Астральными Рыцарями.
2. Первый прототип был создан мастером Jarn Yavi более 5000 лет назад.
3. Мастер Jarn Yavi считается основателем традиции создания и использования Plasma Blade в ордене.
Таким образом, создателем Plasma Blade был мастер Jarn Yavi, древний Астральный Рыцарь.

Q: Какая планета является родиной Xarn Velgor?
A: Я проанализирую информацию о Xarn Velgor:
1. Ищу информацию о происхождении Xarn Velgor.
2. Согласно документации, Xarn Velgor, ранее известный как Arik Skyrunner, родился на планете Дастара.
3. В документах указано, что он был обнаружен Астральным Рыцарем на этой планете в детстве.
Исходя из этого, родиной Xarn Velgor является планета Дастара.
"""

        # Создание базового шаблона промпта
        self.prompt_template = PromptTemplate(
            input_variables=["context", "question"],
            template="""Ты - эксперт и ассистент по вымышленной вселенной. Твоя задача - давать точные ответы на основе предоставленной информации.

Сначала тщательно проанализируй контекст, затем шаг за шагом рассуждай, чтобы прийти к точному ответу. Если в контексте нет достаточной информации для ответа, честно ответь "Я не располагаю достаточной информацией по этому вопросу".

Вот примеры того, как ты должен отвечать:
{few_shot_examples}

Теперь используй следующий контекст для ответа на вопрос:

КОНТЕКСТ:
{context}

ВОПРОС:
{question}

ПРОЦЕСС РАССУЖДЕНИЯ И ОТВЕТ:""".format(
                few_shot_examples=few_shot_examples,
                context="{context}",
                question="{question}"
            )
        )

    def setup_retrieval_qa(self):
        """Настройка цепочки RAG"""
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",  # Используем простую стратегию "stuff" - все документы в один промпт
            retriever=self.retriever,
            chain_type_kwargs={
                "prompt": self.prompt_template
            },
            return_source_documents=True  # Возвращать исходные документы для анализа
        )

    def answer_question(self, question: str) -> Dict[str, Any]:
        """
        Обработка запроса пользователя и генерация ответа.

        Args:
            question: Вопрос пользователя

        Returns:
            Словарь с ответом и исходными документами
        """
        # Проверка на пустой запрос
        if not question.strip():
            return {"answer": "Пожалуйста, задайте вопрос.", "source_documents": []}

        # Запуск RAG-цепочки
        try:
            result = self.qa_chain.invoke({"query": question})
            return result
        except Exception as e:
            print(f"Ошибка при обработке запроса: {e}")
            return {"answer": "Произошла ошибка при обработке вашего запроса.", "source_documents": []}

    def get_sources(self, result: Dict[str, Any]) -> str:
        """
        Форматирует источники информации из результата запроса.

        Args:
            result: Результат выполнения запроса

        Returns:
            Строка с форматированными источниками
        """
        if not result.get("source_documents"):
            return "Источники не найдены"

        sources = set()
        for doc in result["source_documents"]:
            if "title" in doc.metadata:
                sources.add(doc.metadata["title"])
            elif "source" in doc.metadata:
                sources.add(os.path.basename(doc.metadata["source"]))

        return "Источники: " + ", ".join(sorted(sources))


def run_repl_bot():
    """Запуск консольного интерфейса бота"""
    print("\n=== RAG-бот с Few-shot и Chain-of-Thought ===")
    print("Загрузка необходимых компонентов...")

    bot = RAGBot()

    print("\nБот готов к работе!")
    print('Введите вопрос или "выход" для завершения')

    while True:
        question = input("\n> ")

        if question.lower() in ["выход", "exit", "quit", "q"]:
            print("До свидания!")
            break

        if question.strip():
            print("\nОТВЕТ:")
            result = bot.answer_question(question)
            print("\n")  # Добавляем отступ после потокового вывода
            print(bot.get_sources(result))
            print("\n" + "-"*50)


if __name__ == "__main__":
    run_repl_bot()