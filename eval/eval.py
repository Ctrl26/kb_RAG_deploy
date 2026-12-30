"""基于 Ragas 的 RAG 问答流程评估脚本。

脚本从当前目录的 ``qa.csv`` 读取黄金问题集，逐条调用项目现有的查询图，
再把查询图返回的答案和重排上下文交给 Ragas 计算五项指标，最终将逐条
评估结果写入 ``qa_result.csv``。
"""

from __future__ import annotations

import csv
import sys
import uuid
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain.chat_models import init_chat_model
from langchain_core.embeddings import Embeddings
from ragas import EvaluationDataset, evaluate
from ragas.dataset_schema import SingleTurnSample
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    AnswerCorrectness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)

from atguigu.config.config import LLMConfig
from atguigu.query_process.mian_graph import QueryMainGraphRunner
from atguigu.tool.bgem3_embedding_tool import get_bgem3_embedding


EVAL_DIR = Path(__file__).resolve().parent
INPUT_PATH = EVAL_DIR / "qa.csv"
OUTPUT_PATH = EVAL_DIR / "qa_result.csv"

RESULT_COLUMNS = [
    "question",
    "context",
    "answer",
    "ground_truth",
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "answer_correctness",
]


class Bgem3LangchainEmbeddings(Embeddings):
    """将项目中的 BGE-M3 向量函数适配为 LangChain Embeddings 接口。"""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """批量把文档文本转换为 BGE-M3 稠密向量。"""
        if not texts:
            return []
        embeddings = get_bgem3_embedding(texts)
        return embeddings["dense"]

    def embed_query(self, text: str) -> list[float]:
        """把单条问题文本转换为 BGE-M3 稠密向量。"""
        embeddings = get_bgem3_embedding([text])
        return embeddings["dense"][0]


def step1_load_qa_pairs(input_path: Path) -> list[dict[str, str]]:
    """读取黄金问题集，并统一问题与参考答案的字段名。"""
    question_columns = ("问题", "question")
    ground_truth_columns = ("参考答案", "ground_truth")

    with input_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            raise ValueError(f"输入文件缺少列头：{input_path}")

        normalized_headers = {
            header.strip(): header for header in reader.fieldnames if header
        }
        question_column = next(
            (
                normalized_headers[column]
                for column in question_columns
                if column in normalized_headers
            ),
            None,
        )
        ground_truth_column = next(
            (
                normalized_headers[column]
                for column in ground_truth_columns
                if column in normalized_headers
            ),
            None,
        )

        if question_column is None or ground_truth_column is None:
            raise ValueError(
                "qa.csv 必须包含“问题”和“参考答案”列，"
                "同时也兼容 question 和 ground_truth 列头"
            )

        qa_pairs: list[dict[str, str]] = []
        for row_number, row in enumerate(reader, start=2):
            question = (row.get(question_column) or "").strip()
            ground_truth = (row.get(ground_truth_column) or "").strip()
            if not question or not ground_truth:
                raise ValueError(f"qa.csv 第 {row_number} 行的问题或参考答案为空")
            qa_pairs.append(
                {
                    "question": question,
                    "ground_truth": ground_truth,
                }
            )

    if not qa_pairs:
        raise ValueError(f"输入文件没有可评估的问答：{input_path}")
    return qa_pairs


def step2_run_rag_pipeline(question: str) -> dict[str, Any]:
    """执行现有 RAG 查询图，并提取最终答案与重排文档上下文。"""
    state = {
        "session_id": f"ragas-eval-{uuid.uuid4().hex}",
        "original_query": question,
        "task_id": str(uuid.uuid4()),
    }
    result = QueryMainGraphRunner.create_and_run(state)

    answer = (result.get("answer") or "").strip()
    contexts: list[str] = []
    for document in result.get("reranked_docs") or []:
        if isinstance(document, dict):
            content = document.get("content") or document.get("text")
        else:
            content = str(document)
        if content and str(content).strip():
            contexts.append(str(content).strip())

    return {
        "question": question,
        "answer": answer,
        "contexts": contexts,
    }


def step3_build_evaluation_dataset(
    rag_results: list[dict[str, Any]],
) -> EvaluationDataset:
    """把 RAG 运行结果转换为 Ragas 单轮评估数据集。"""
    samples = [
        SingleTurnSample(
            user_input=result["question"],
            response=result["answer"],
            retrieved_contexts=result["contexts"],
            reference=result["ground_truth"],
        )
        for result in rag_results
    ]
    return EvaluationDataset(samples=samples)


def step4_create_ragas_components() -> tuple[
    LangchainLLMWrapper,
    LangchainEmbeddingsWrapper,
]:
    """创建与项目现有查询流程一致的 LLM 和 BGE-M3 Ragas 包装器。"""
    llm = init_chat_model(
        model=LLMConfig.llm_default_model,
        model_provider="openai",
        base_url=LLMConfig.openai_api_base,
        api_key=LLMConfig.openai_api_key,
        temperature=LLMConfig.llm_default_temperature,
    )
    ragas_llm = LangchainLLMWrapper(llm)
    ragas_embeddings = LangchainEmbeddingsWrapper(
        Bgem3LangchainEmbeddings()
    )
    return ragas_llm, ragas_embeddings


def step5_evaluate_with_ragas(
    dataset: EvaluationDataset,
    ragas_llm: LangchainLLMWrapper,
    ragas_embeddings: LangchainEmbeddingsWrapper,
) -> list[dict[str, Any]]:
    """使用 Ragas 计算指定的五项指标，并返回逐条样本得分。"""
    metrics = [
        Faithfulness(llm=ragas_llm),
        AnswerRelevancy(llm=ragas_llm, embeddings=ragas_embeddings),
        ContextPrecision(llm=ragas_llm),
        ContextRecall(llm=ragas_llm),
        AnswerCorrectness(llm=ragas_llm, embeddings=ragas_embeddings),
    ]
    evaluation_result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=ragas_llm,
        embeddings=ragas_embeddings,
        raise_exceptions=False,
        show_progress=True,
    )
    return evaluation_result.scores


def step6_write_result_csv(
    rag_results: list[dict[str, Any]],
    scores: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """把 RAG 结果和 Ragas 指标写入 UTF-8 BOM 编码的 CSV 文件。"""
    if len(rag_results) != len(scores):
        raise ValueError(
            f"RAG 结果数量 {len(rag_results)} 与评分数量 {len(scores)} 不一致"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        for rag_result, score in zip(rag_results, scores, strict=True):
            writer.writerow(
                {
                    "question": rag_result["question"],
                    "context": "\n\n".join(rag_result["contexts"]),
                    "answer": rag_result["answer"],
                    "ground_truth": rag_result["ground_truth"],
                    "faithfulness": score.get("faithfulness"),
                    "answer_relevancy": score.get("answer_relevancy"),
                    "context_precision": score.get("context_precision"),
                    "context_recall": score.get("context_recall"),
                    "answer_correctness": score.get("answer_correctness"),
                }
            )


def main() -> None:
    """按顺序执行黄金集读取、RAG 查询、Ragas 评估和结果落盘。"""
    qa_pairs = step1_load_qa_pairs(INPUT_PATH)

    rag_results: list[dict[str, Any]] = []
    for index, qa_pair in enumerate(qa_pairs, start=1):
        print(f"[{index}/{len(qa_pairs)}] 正在执行 RAG：{qa_pair['question']}")
        rag_result = step2_run_rag_pipeline(qa_pair["question"])
        rag_result["ground_truth"] = qa_pair["ground_truth"]
        rag_results.append(rag_result)

    dataset = step3_build_evaluation_dataset(rag_results)
    ragas_llm, ragas_embeddings = step4_create_ragas_components()
    scores = step5_evaluate_with_ragas(
        dataset=dataset,
        ragas_llm=ragas_llm,
        ragas_embeddings=ragas_embeddings,
    )
    step6_write_result_csv(rag_results, scores, OUTPUT_PATH)
    print(f"评估完成，结果已保存到：{OUTPUT_PATH}")


if __name__ == "__main__":
    main()
