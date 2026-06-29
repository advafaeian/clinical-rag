"""
evaluation/eval_pipeline.py
────────────────────────────
Evaluates the ClinicalRAG pipeline on a set of gold-standard
board exam questions using LlamaIndex's built-in evaluators.

Metrics
───────
1. Faithfulness   — Does the answer only use info from the retrieved context?
                    (catches hallucinations)
2. Relevancy      — Is the retrieved context relevant to the question?
                    (measures retrieval quality)
3. Correctness    — Does the answer match a reference answer?
                    (requires gold_answers in EVAL_QUESTIONS)

Usage
─────
    python evaluation/eval_pipeline.py
    python evaluation/eval_pipeline.py --questions eval_questions.json
    python evaluation/eval_pipeline.py --out results.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from llama_index.core.evaluation import (
    FaithfulnessEvaluator,
    RelevancyEvaluator,
    CorrectnessEvaluator,
)
from llama_index.llms.google_genai import GoogleGenAI
from rich.console import Console
from rich.table   import Table
from rich.panel   import Panel

import config.settings as cfg
from pipeline.rag_pipeline import DermRAGPipeline

console = Console()


# ─── Built-in evaluation questions ────────────────────────────────────────────
# Add reference answers (gold_answer) to enable Correctness evaluation.
EVAL_QUESTIONS: list[dict[str, str]] = [
    {
        "question": "What is the Koebner phenomenon and which skin diseases exhibit it?",
        "gold_answer": (
            "The Koebner (isomorphic) phenomenon is the appearance of skin lesions "
            "at sites of trauma in patients with certain dermatoses. Classic examples "
            "include psoriasis, lichen planus, vitiligo, and warts."
        ),
    },
    {
        "question": "What are the first-line treatments for pemphigus vulgaris?",
        "gold_answer": (
            "First-line treatment is systemic corticosteroids (prednisone 1 mg/kg/day). "
            "Rituximab is now recommended as adjuvant therapy. Azathioprine or "
            "mycophenolate mofetil are used as steroid-sparing agents."
        ),
    },
    {
        "question": "Describe the ABCDE criteria for melanoma.",
        "gold_answer": (
            "A=Asymmetry, B=Border irregularity, C=Color variation, "
            "D=Diameter >6mm, E=Evolution/change over time."
        ),
    },
    {
        "question": "What is the difference between Stevens-Johnson Syndrome and Toxic Epidermal Necrolysis?",
        "gold_answer": (
            "Both are severe mucocutaneous reactions, usually drug-induced. "
            "SJS involves <10% BSA detachment, TEN >30%, and SJS/TEN overlap 10-30%."
        ),
    },
    {
        "question": "What dermatophyte species most commonly causes tinea capitis in children?",
        "gold_answer": (
            "Trichophyton tonsurans is the most common cause in North America. "
            "Microsporum canis is common in Europe. Treatment is oral griseofulvin or terbinafine."
        ),
    },
    {
        "question": "What is Wickham striae and what disease is it pathognomonic for?",
        "gold_answer": (
            "Wickham striae are whitish, lacy lines on the surface of papules, "
            "pathognomonic for lichen planus."
        ),
    },
    {
        "question": "What are the major subtypes of cutaneous lupus erythematosus?",
        "gold_answer": (
            "Acute CLE (malar rash), subacute CLE (annular/papulosquamous, anti-Ro/SSA+), "
            "and chronic CLE (discoid lupus, most common subtype)."
        ),
    },
    {
        "question": "Describe the Wood's lamp findings in tinea versicolor and vitiligo.",
        "gold_answer": (
            "Tinea versicolor shows yellow-green fluorescence. "
            "Vitiligo shows bright blue-white fluorescence."
        ),
    },
]


# ─── Evaluator setup ──────────────────────────────────────────────────────────

def build_evaluators(llm: GoogleGenAI) -> dict[str, Any]:
    return {
        "faithfulness": FaithfulnessEvaluator(llm=llm),
        "relevancy":    RelevancyEvaluator(llm=llm),
        "correctness":  CorrectnessEvaluator(llm=llm),
    }


# ─── Main eval loop ───────────────────────────────────────────────────────────

def run_evaluation(
    questions: list[dict[str, str]],
    out_path: Path | None = None,
) -> list[dict[str, Any]]:

    cfg.validate()

    console.print(Panel.fit("[bold cyan]DermRAG Pipeline Evaluation[/bold cyan]"))

    # Load pipeline
    pipeline = DermRAGPipeline.from_existing_index()

    # Evaluator LLM (use Gemini Flash — cheap but capable for eval)
    eval_llm = GoogleGenAI(
        model=cfg.GEMINI_MODEL,
        api_key=cfg.GEMINI_API_KEY,
        temperature=0.0,
    )
    evaluators = build_evaluators(eval_llm)

    results = []

    for i, item in enumerate(questions, 1):
        q           = item["question"]
        gold_answer = item.get("gold_answer", "")

        console.print(f"\n[bold]Q{i}:[/bold] {q}")

        # Run RAG
        with console.status("Running pipeline…"):
            rag_resp = pipeline.query(q)

        answer  = rag_resp.answer
        context = "\n\n".join(
            n.node.get_content() for n in rag_resp.source_nodes
        )

        # Evaluate
        scores: dict[str, Any] = {}

        faith_result = evaluators["faithfulness"].evaluate(
            query=q, response=answer, contexts=[context]
        )
        scores["faithfulness"] = faith_result.passing

        rel_result = evaluators["relevancy"].evaluate(
            query=q, response=answer, contexts=[context]
        )
        scores["relevancy"] = rel_result.passing

        if gold_answer:
            corr_result = evaluators["correctness"].evaluate(
                query=q, response=answer, reference=gold_answer
            )
            scores["correctness_score"] = corr_result.score   # 1-5 float
        else:
            scores["correctness_score"] = None

        results.append(
            {
                "question":      q,
                "answer":        answer,
                "sources":       rag_resp.sources,
                "faithfulness":  scores["faithfulness"],
                "relevancy":     scores["relevancy"],
                "correctness":   scores["correctness_score"],
            }
        )

        # Print inline result
        faith_icon = "✅" if scores["faithfulness"] else "❌"
        rel_icon   = "✅" if scores["relevancy"]    else "❌"
        corr_str   = (
            f"{scores['correctness_score']:.1f}/5"
            if scores["correctness_score"] is not None
            else "N/A"
        )
        console.print(
            f"  Faithfulness {faith_icon}  |  Relevancy {rel_icon}  |  "
            f"Correctness {corr_str}"
        )

    # ── Summary table ─────────────────────────────────────────────────────────
    console.print("\n")
    table = Table(title="Evaluation Summary", show_lines=True)
    table.add_column("#",            style="dim",  width=3)
    table.add_column("Question",     style="cyan", max_width=50)
    table.add_column("Faithful",     justify="center")
    table.add_column("Relevant",     justify="center")
    table.add_column("Correctness",  justify="center")

    for i, r in enumerate(results, 1):
        table.add_row(
            str(i),
            r["question"][:60] + ("…" if len(r["question"]) > 60 else ""),
            "✅" if r["faithfulness"] else "❌",
            "✅" if r["relevancy"]    else "❌",
            f"{r['correctness']:.1f}/5" if r["correctness"] is not None else "—",
        )

    console.print(table)

    # Aggregate
    n          = len(results)
    faith_rate = sum(1 for r in results if r["faithfulness"]) / n
    rel_rate   = sum(1 for r in results if r["relevancy"])    / n
    corr_vals  = [r["correctness"] for r in results if r["correctness"] is not None]
    corr_avg   = sum(corr_vals) / len(corr_vals) if corr_vals else None

    console.print(
        Panel.fit(
            f"[bold]Faithfulness:[/bold] {faith_rate*100:.0f}%  "
            f"[bold]Relevancy:[/bold] {rel_rate*100:.0f}%  "
            + (f"[bold]Avg Correctness:[/bold] {corr_avg:.2f}/5" if corr_avg else ""),
            title="[bold green]Final Scores[/bold green]",
        )
    )

    # ── Optional JSON output ──────────────────────────────────────────────────
    if out_path:
        out_path.write_text(json.dumps(results, indent=2))
        console.print(f"\n[dim]Results saved to {out_path}[/dim]")

    return results


# ─── CLI ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate the DermRAG pipeline on board exam questions."
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=None,
        help="Path to a JSON file with [{question, gold_answer}, …]. "
             "Defaults to built-in eval set.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Save results as JSON to this path.",
    )
    args = parser.parse_args()

    questions = EVAL_QUESTIONS
    if args.questions:
        questions = json.loads(args.questions.read_text())

    run_evaluation(questions, out_path=args.out)


if __name__ == "__main__":
    main()
