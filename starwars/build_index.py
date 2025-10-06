import os
import time
import json
import pickle
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.docstore.document import Document

# Параметры
KNOWLEDGE_BASE_DIR = "knowledge_base"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
INDEX_PATH = "faiss_index"

# Засекаем время начала
start_time = time.time()

# 1. Загрузка документов
documents = []
file_counter = 0

print("Загрузка документов...")
for filename in os.listdir(KNOWLEDGE_BASE_DIR):
    if filename.endswith(('.txt', '.md', '.jsonl')):
        file_path = os.path.join(KNOWLEDGE_BASE_DIR, filename)
        file_counter += 1

        with open(file_path, 'r', encoding='utf-8') as file:
            content = file.read()

            # Создаем документ с метаданными
            doc = Document(
                page_content=content,
                metadata={
                    'source': file_path,
                    'filename': filename,
                    'title': filename.split('.')[0].replace('_', ' '),
                    'doc_id': file_counter
                }
            )
            documents.append(doc)

print(f"Загружено {file_counter} документов")

# 2. Разбивка на чанки
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    length_function=len,
    separators=["\n\n", "\n", ". ", " ", ""]
)

print("Разбивка документов на чанки...")
chunks = text_splitter.split_documents(documents)
print(f"Получено {len(chunks)} чанков")

# 3. Создание эмбеддингов и индекса FAISS
print("Инициализация модели эмбеддингов...")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={'device': 'cpu'}
)

print("Создание векторного индекса...")
vector_store = FAISS.from_documents(chunks, embeddings)

# 4. Сохранение индекса
print(f"Сохранение индекса в {INDEX_PATH}...")
vector_store.save_local(INDEX_PATH)

# 5. Сохранение статистики
end_time = time.time()
total_time = end_time - start_time

stats = {
    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
    "vector_db": "FAISS",
    "total_documents": file_counter,
    "total_chunks": len(chunks),
    "chunk_size": CHUNK_SIZE,
    "chunk_overlap": CHUNK_OVERLAP,
    "indexing_time_seconds": total_time,
    "indexing_time_minutes": total_time / 60,
    "created_at": time.strftime("%Y-%m-%d %H:%M:%S")
}

with open("index_stats.json", "w") as f:
    json.dump(stats, f, indent=4)

print(f"Индексация завершена за {total_time:.2f} секунд ({total_time/60:.2f} минут)")

# 6. Демонстрация работы поиска
def test_search(query, k=3):
    print(f"\nТестовый запрос: '{query}'")
    results = vector_store.similarity_search(query, k=k)
    print(f"Найдено {len(results)} результатов:")
    for i, doc in enumerate(results):
        print(f"\nРезультат #{i+1}:")
        print(f"Источник: {doc.metadata['source']}")
        print(f"Заголовок: {doc.metadata['title']}")
        print(f"Фрагмент: {doc.page_content[:150]}...")

# Тестируем поиск на нескольких запросах
test_queries = [
    "Кто такой Xarn Velgor и какова его история?",
    "Расскажи о главном оружии Void Core",
    "Как работает Synth Flux и кто умеет его использовать?"
]

for query in test_queries:
    test_search(query)

# Сохраняем примеры запросов и результатов для документации
example_queries = []

for query in test_queries:
    results = vector_store.similarity_search(query, k=2)
    example_data = {
        "query": query,
        "results": []
    }

    for doc in results:
        example_data["results"].append({
            "source": doc.metadata['source'],
            "title": doc.metadata['title'],
            "content_preview": doc.page_content[:200] + "..."
        })

    example_queries.append(example_data)

with open("search_examples.json", "w") as f:
    json.dump(example_queries, f, indent=4)

print("\nПримеры поисковых запросов сохранены в search_examples.json")