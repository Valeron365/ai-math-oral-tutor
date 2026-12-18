import json
from pathlib import Path
from app.retriever import retriever

EVAL_DATASET = [
    {"query_id": "q01", "subject": "geometry", "query": "Сформулируй первый признак равенства треугольников", "expected_doc_id": "geom_01"},
    {"query_id": "q02", "subject": "geometry", "query": "Равенство треугольников по двум сторонам и углу между ними", "expected_doc_id": "geom_01"},
    {"query_id": "q03", "subject": "geometry", "query": "Теорема Пифагора формулировка", "expected_doc_id": "geom_02"},
    {"query_id": "q04", "subject": "geometry", "query": "Чему равен квадрат гипотенузы в прямоугольном треугольнике", "expected_doc_id": "geom_02"},
    {"query_id": "q05", "subject": "geometry", "query": "Свойство смежных углов", "expected_doc_id": "geom_03"},
    {"query_id": "q06", "subject": "geometry", "query": "Чему равна сумма двух смежных углов", "expected_doc_id": "geom_03"},
    {"query_id": "q07", "subject": "algebra", "query": "Определение квадратного уравнения", "expected_doc_id": "alg_01"},
    {"query_id": "q08", "subject": "algebra", "query": "Уравнение второй степени с иксом в квадрате", "expected_doc_id": "alg_01"},
    {"query_id": "q09", "subject": "algebra", "query": "Формула дискриминанта и количество корней", "expected_doc_id": "alg_02"},
    {"query_id": "q10", "subject": "algebra", "query": "Как понять сколько корней у квадратного уравнения", "expected_doc_id": "alg_02"},
    {"query_id": "q11", "subject": "oge_math", "query": "Площадь трапеции по критериям ОГЭ", "expected_doc_id": "oge_01"},
    {"query_id": "q12", "subject": "oge_math", "query": "Как найти площадь трапеции через основания и высоту", "expected_doc_id": "oge_01"},
]

def evaluate_retriever(dataset: list[dict], top_k: int = 3) -> dict:
    recall_1_hits = 0
    recall_3_hits = 0
    rr_sum = 0.0
    detailed_runs = []

    for item in dataset:
        results = retriever.search(query=item["query"], subject=item["subject"], top_k=top_k)
        retrieved_ids = [doc["id"] for doc in results]
        expected_id = item["expected_doc_id"]

        rank = retrieved_ids.index(expected_id) + 1 if expected_id in retrieved_ids else None
        if rank == 1:
            recall_1_hits += 1
        if rank is not None and rank <= 3:
            recall_3_hits += 1
            rr_sum += 1.0 / rank

        detailed_runs.append({
            "query_id": item["query_id"],
            "query": item["query"],
            "expected_doc_id": expected_id,
            "retrieved_ids": retrieved_ids,
            "rank": rank,
            "reciprocal_rank": round(1.0 / rank, 4) if rank else 0.0,
        })

    n = len(dataset)
    metrics = {
        "total_queries": n,
        "Recall@1": round(recall_1_hits / n, 4),
        "Recall@3": round(recall_3_hits / n, 4),
        "MRR@3": round(rr_sum / n, 4),
    }

    Path("benchmark").mkdir(exist_ok=True)
    with open("benchmark/v1_bm25_baseline.json", "w", encoding="utf-8") as f:
        json.dump({"metrics": metrics, "runs": detailed_runs}, f, ensure_ascii=False, indent=2)

    return metrics

if __name__ == "__main__":
    metrics = evaluate_retriever(EVAL_DATASET)
    print("Baseline Retriever Metrics:", json.dumps(metrics, ensure_ascii=False, indent=2))
