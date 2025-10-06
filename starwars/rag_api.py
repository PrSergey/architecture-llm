from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn
from rag_bot import RAGBot

app = FastAPI(title="RAG Bot API", description="API для RAG-бота с Few-shot и Chain-of-Thought")

# Инициализация бота при старте приложения
bot = RAGBot()

class QuestionRequest(BaseModel):
    question: str

class QuestionResponse(BaseModel):
    answer: str
    sources: str

@app.post("/query", response_model=QuestionResponse)
def query_bot(request: QuestionRequest):
    """
    Отправка запроса к RAG-боту и получение ответа
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Вопрос не должен быть пустым")

    result = bot.answer_question(request.question)
    sources = bot.get_sources(result)

    return QuestionResponse(
        answer=result["result"],
        sources=sources
    )

@app.get("/health")
def health_check():
    """
    Проверка работоспособности API
    """
    return {"status": "ok"}

if __name__ == "__main__":
    uvicorn.run("rag_api:app", host="0.0.0.0", port=8000, reload=True)