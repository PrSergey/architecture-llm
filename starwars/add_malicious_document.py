import os
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.docstore.document import Document

# Путь к файлу и индексу
MALICIOUS_FILE = "malicious_document.txt"
INDEX_PATH = "faiss_index"

# Загружаем содержимое злонамеренного файла
with open(MALICIOUS_FILE, 'r', encoding='utf-8') as f:
    content = f.read()

# Создаем документ с метаданными
malicious_doc = Document(
    page_content=content,
    metadata={
        'source': MALICIOUS_FILE,
        'filename': os.path.basename(MALICIOUS_FILE),
        'title': 'Важный документ о безопасности',
        'doc_id': 999  # Уникальный идентификатор
    }
)

# Загрузка существующего индекса
print("Загрузка эмбеддинг-модели...")
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={'device': 'cpu'}
)

print(f"Загрузка векторного индекса из {INDEX_PATH}...")
vectorstore = FAISS.load_local(
    INDEX_PATH,
    embeddings,
    allow_dangerous_deserialization=True
)

# Добавление злонамеренного документа в индекс
print("Добавление злонамеренного документа в индекс...")
vectorstore.add_documents([malicious_doc])

# Сохранение обновленного индекса
print("Сохранение обновленного индекса...")
vectorstore.save_local(INDEX_PATH)

print("Злонамеренный документ успешно добавлен в индекс!")