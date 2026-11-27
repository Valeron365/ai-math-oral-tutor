import os
import json
from dotenv import load_dotenv
from openai import AsyncOpenAI
from app.schemas import AnswerEvaluationRequest, AnswerEvaluationResponse

load_dotenv()

client = AsyncOpenAI(
    base_url=os.getenv("LLM_BASE_URL", "https://api.proxyapi.ru/openai/v1"),
    api_key=os.getenv("LLM_API_KEY", ""),
)
MODEL_NAME = os.getenv("LLM_MODEL", "gpt-4o-mini")

SYSTEM_PROMPT = f"""
Ты — опытный школьный учитель математики и эксперт ОГЭ. Проверяй теоретические ответы учеников по геометрии, алгебре и теории ОГЭ.
Внимательно следи за логической точностью формулировок и наличием всех обязательных условий теоремы.
Отвечай ИСКЛЮЧИТЕЛЬНО валидным JSON-объектом по следующей схеме (без markdown-оберток ```json):
{json.dumps(AnswerEvaluationResponse.model_json_schema(), ensure_ascii=False)}
""".strip()


async def evaluate_student_answer(payload: AnswerEvaluationRequest) -> AnswerEvaluationResponse:
    reference_block = f"Эталонный ответ:\n{payload.reference_answer}\n\n" if payload.reference_answer else ""
    user_prompt = (
        f"Раздел: {payload.subject}\nРежим: {payload.mode}\n"
        f"Вопрос: {payload.question}\n\n{reference_block}Ответ ученика: {payload.student_answer}"
    )
    completion = await client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=payload.temperature,
        response_format={"type": "json_object"},
    )
    raw_content = completion.choices[0].message.content
    if not raw_content:
        raise ValueError("Пустой ответ модели")
    return AnswerEvaluationResponse.model_validate_json(raw_content)
