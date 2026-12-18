import math
import re
from collections import Counter
from typing import Any


KNOWLEDGE_BASE: list[dict[str, Any]] = [
    {
        "id": "geom_01",
        "subject": "geometry",
        "topic": "Первый признак равенства треугольников",
        "reference_text": (
            "Если две стороны и угол между ними одного треугольника соответственно "
            "равны двум сторонам и углу между ними другого треугольника, то такие треугольники равны."
        ),
        "required_conditions": [
            "две стороны одного треугольника равны двум сторонам другого",
            "угол именно МЕЖДУ этими двумя сторонами",
        ],
    },
    {
        "id": "geom_02",
        "subject": "geometry",
        "topic": "Теорема Пифагора",
        "reference_text": (
            "В прямоугольном треугольнике квадрат гипотенузы равен сумме квадратов катетов."
        ),
        "required_conditions": [
            "треугольник должен быть прямоугольным",
            "квадрат гипотенузы равен сумме квадратов катетов",
        ],
    },
    {
        "id": "geom_03",
        "subject": "geometry",
        "topic": "Свойство смежных углов",
        "reference_text": "Сумма смежных углов равна 180 градусам.",
        "required_conditions": ["сумма равна 180 градусов"],
    },
    {
        "id": "alg_01",
        "subject": "algebra",
        "topic": "Определение квадратного уравнения",
        "reference_text": (
            "Квадратным уравнением называется уравнение вида ax^2 + bx + c = 0, "
            "где x — переменная, a, b, c — некоторые числа, причем a не равно 0."
        ),
        "required_conditions": [
            "вид уравнения ax^2 + bx + c = 0",
            "граничное условие: старший коэффициент a != 0",
        ],
    },
    {
        "id": "alg_02",
        "subject": "algebra",
        "topic": "Формула дискриминанта и количество корней",
        "reference_text": (
            "Дискриминант квадратного уравнения вычисляется по формуле D = b^2 - 4ac. "
            "Если D > 0, уравнение имеет два различных действительных корня; "
            "если D = 0 — один корень; если D < 0 — действительных корней нет."
        ),
        "required_conditions": [
            "формула D = b^2 - 4ac",
            "условия наличия корней для D > 0, D = 0 и D < 0",
        ],
    },
    {
        "id": "oge_01",
        "subject": "oge_math",
        "topic": "Площадь трапеции (критерии ФИПИ ОГЭ)",
        "reference_text": (
            "Площадь трапеции равна произведению полусуммы её оснований на высоту: "
            "S = ((a + b) / 2) * h."
        ),
        "required_conditions": [
            "полусумма оснований (не просто сумма)",
            "умножение на высоту трапеции",
        ],
    },
]


class MathKnowledgeRetriever:
    """Лексический ретривер на базе алгоритма BM25 с фильтрацией по разделу."""

    def __init__(self, documents: list[dict[str, Any]] | None = None, k1: float = 1.5, b: float = 0.75):
        self.documents = documents if documents is not None else KNOWLEDGE_BASE
        self.k1 = k1
        self.b = b

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        words = re.findall(r"[а-яёa-z0-9]+", text.lower())
        # Простое отсечение длинных русских окончаний для лучшего совпадения словоформ
        return [w[:5] if len(w) > 5 else w for w in words]

    def search(self, query: str, subject: str | None = None, top_k: int = 1) -> list[dict[str, Any]]:
        candidates = self.documents
        if subject:
            filtered = [doc for doc in candidates if doc["subject"].lower() == subject.strip().lower()]
            if filtered:
                candidates = filtered

        if not candidates:
            return []

        tokenized_docs = [
            self._tokenize(f"{doc['topic']} {doc['reference_text']}")
            for doc in candidates
        ]
        query_tokens = self._tokenize(query)
        if not query_tokens:
            return candidates[:top_k]

        num_docs = len(tokenized_docs)
        avg_doc_len = sum(len(d) for d in tokenized_docs) / num_docs

        # Подсчёт IDF для токенов запроса
        doc_freqs = Counter()
        for doc_tokens in tokenized_docs:
            for token in set(doc_tokens):
                doc_freqs[token] += 1

        scored_docs: list[tuple[float, dict[str, Any]]] = []
        for idx, doc_tokens in enumerate(tokenized_docs):
            doc_len = len(doc_tokens)
            term_counts = Counter(doc_tokens)
            score = 0.0

            for token in query_tokens:
                if token not in term_counts:
                    continue
                df = doc_freqs[token]
                idf = math.log((num_docs - df + 0.5) / (df + 0.5) + 1.0)
                tf = term_counts[token]
                numerator = tf * (self.k1 + 1.0)
                denominator = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / avg_doc_len))
                score += idf * (numerator / denominator)

            scored_docs.append((score, candidates[idx]))

        scored_docs.sort(key=lambda item: item[0], reverse=True)
        return [doc for score, doc in scored_docs[:top_k] if score > 0]


retriever = MathKnowledgeRetriever()
