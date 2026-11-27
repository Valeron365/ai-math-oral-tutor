from fastapi import FastAPI, HTTPException
from app.schemas import AnswerEvaluationRequest, AnswerEvaluationResponse
from app.llm_service import evaluate_student_answer

app = FastAPI(
    title="AI Math Oral Tutor & Exam Evaluator",
    description="API для проверки устных и текстовых теоретических ответов по геометрии, алгебре и ОГЭ",
    version="0.1.0",
)


@app.get("/health")
async def health_check():
    return {"status": "ok"}


@app.post("/api/v1/evaluate", response_model=AnswerEvaluationResponse)
async def evaluate_answer(request: AnswerEvaluationRequest):
    try:
        return await evaluate_student_answer(request)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ошибка при обращении к LLM: {exc}")
