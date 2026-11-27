from typing import Literal
from pydantic import BaseModel, Field


class AnswerEvaluationRequest(BaseModel):
    subject: Literal["geometry", "algebra", "oge_math"] = Field(
        default="geometry",
        description="Раздел математики (геометрия, алгебра или теория ОГЭ)",
    )
    mode: Literal["practice", "exam"] = Field(
        default="exam",
        description="Режим: тренировка с подсказками (practice) или строгий зачет (exam)",
    )
    question: str = Field(
        ...,
        description="Теоретический вопрос, теорема или утверждение для проверки",
        examples=["Сформулируйте первый признак равенства треугольников."],
    )
    reference_answer: str | None = Field(
        default=None,
        description="Эталонная формулировка из учебника (опционально до подключения RAG)",
        examples=[
            "Если две стороны и угол между ними одного треугольника соответственно равны двум сторонам и углу между ними другого треугольника, то такие треугольники равны."
        ],
    )
    student_answer: str = Field(
        ...,
        description="Ответ ученика (текст или расшифровка устного ответа)",
        examples=[
            "Если две стороны и угол одного треугольника равны двум сторонам и углу другого, то они равны."
        ],
    )
    temperature: float = Field(
        default=0.1,
        ge=0.0,
        le=2.0,
        description="Температура генерации LLM (рекомендуется 0.0–0.2 для строгой проверки)",
    )


class AnswerEvaluationResponse(BaseModel):
    score: int = Field(
        ...,
        ge=2,
        le=5,
        description="Оценка по 5-балльной школьной шкале (от 2 до 5)",
    )
    is_passed: bool = Field(
        ...,
        description="Зачтен ли ответ (True, если оценка >= 3 и нет критических логических подмен)",
    )
    correct_points: list[str] = Field(
        default_factory=list,
        description="Список верно названных учеником тезисов, условий или свойств",
    )
    logical_errors: list[str] = Field(
        default_factory=list,
        description="Логические ошибки, подмены понятий или пропущенные обязательные условия",
    )
    follow_up_question: str = Field(
        ...,
        description="Наводящий или уточняющий вопрос экзаменатора для проверки глубины понимания",
    )
    tutor_feedback: str = Field(
        ...,
        description="Краткий педагогический комментарий и рекомендация для ученика",
    )
