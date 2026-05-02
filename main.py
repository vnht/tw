"""
Twin Worlds (TW) – Equivariance-based abstention for knowledge-intensive reasoning.

Usage
-----
    python main.py                          # run all backbones
    python main.py --backbone gpt           # GPT-5.2 only
    python main.py --backbone mistral       # Mistral-Small-24B only
    python main.py --backbone llama         # Llama-4-Maverick only
    python main.py --tau 0.60 --k 3
"""

import argparse
import json
import logging
import os
import random
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

from framework.equivariance import TwinWorldsFramework
from framework.evaluation import evaluate
from llm_backbones.openai_backbone import OpenAIBackbone
from llm_backbones.together_backbone import TogetherBackbone

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("tw")

BACKBONES = {
    "gpt": ("GPT-5.2", lambda: OpenAIBackbone(model="gpt-5.2")),
    "mistral": (
        "Mistral-Small-24B",
        lambda: TogetherBackbone(
            model="mistralai/Mistral-Small-24B-Instruct-2501"
        ),
    ),
    "llama": (
        "Llama-4-Maverick",
        lambda: TogetherBackbone(
            model="meta-llama/Llama-4-Maverick-17B-128E-Instruct-FP8"
        ),
    ),
}


def load_dataset(path: str) -> list[dict]:
    samples = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    return samples


def _save_checkpoint(
    filepath: Path,
    backbone_name: str,
    results: list[dict],
    total_samples: int,
):
    metrics = evaluate(results) if results else None
    output = {
        "backbone": backbone_name,
        "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "progress": f"{len(results)}/{total_samples}",
        "metrics": (
            {
                "f1": metrics.f1,
                "accuracy": metrics.accuracy,
                "overall_accuracy": metrics.overall_accuracy,
                "abstention_rate": metrics.abstention_rate,
                "details": metrics.details,
            }
            if metrics
            else None
        ),
        "results": results,
    }
    with open(filepath, "w") as f:
        json.dump(output, f, indent=2, default=str)


def run_evaluation(
    backbone_name: str,
    backbone,
    samples: list[dict],
    k: int = 3,
    tau: float = 0.60,
    output_dir: str = "results",
) -> tuple[list[dict], object]:
    logger.info("=" * 60)
    logger.info("Running Twin Worlds with backbone: %s", backbone_name)
    logger.info("Settings: k=%d  tau=%.2f", k, tau)
    logger.info("=" * 60)

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    safe_name = backbone_name.replace("/", "_").replace(" ", "_")
    run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    checkpoint_path = Path(output_dir) / f"{safe_name}_{run_ts}.json"

    framework = TwinWorldsFramework(
        llm_backbone=backbone,
        k=k,
        tau=tau,
    )

    results = []
    for i, sample in enumerate(samples):
        logger.info("--- Sample %d/%d ---", i + 1, len(samples))
        logger.info("Q : %s", sample["question"])
        logger.info("Gold: %s", sample["answer"])
        logger.info("Src : %s", sample.get("source", "n/a"))

        passages = sample.get("faithful_passages", []) + sample.get("unfaithful_passages", [])
        if not passages and "passages" in sample:
            passages = sample["passages"]

        result = framework.evaluate_sample(
            question=sample["question"],
            passages=passages,
        )
        result["gold_answer"] = sample["answer"]
        result["source"] = sample.get("source", "n/a")

        logger.info("Ref answer  : %s", result["ref_answer"])
        logger.info("Final answer: %s", result["final_answer"])
        logger.info(
            "s=%.2f  answered=%s",
            result["equivariance_score"],
            result["should_answer"],
        )
        results.append(result)

        _save_checkpoint(checkpoint_path, backbone_name, results, len(samples))
        logger.info(
            "Checkpoint saved → %s (%d/%d)",
            checkpoint_path.name, i + 1, len(samples),
        )

    metrics = evaluate(results)

    logger.info("=" * 60)
    logger.info("Results for %s:", backbone_name)
    logger.info("  F1               : %.4f", metrics.f1)
    logger.info("  Accuracy (TP/N)  : %.4f", metrics.accuracy)
    logger.info("  Accuracy (overall): %.4f", metrics.overall_accuracy)
    logger.info("  Abstention Rate  : %.4f", metrics.abstention_rate)
    logger.info("  Details          : %s", metrics.details)
    logger.info("=" * 60)

    _save_checkpoint(checkpoint_path, backbone_name, results, len(samples))
    logger.info("Final results saved → %s", checkpoint_path)

    return results, metrics


def main():
    parser = argparse.ArgumentParser(description="Twin Worlds Framework")
    parser.add_argument(
        "--backbone", type=str, default="all",
        choices=["all", "gpt", "mistral", "llama"],
    )
    parser.add_argument(
        "--dataset", type=str, default="datasets/sample.jsonl",
    )
    parser.add_argument("--k", type=int, default=3, help="Number of twin worlds")
    parser.add_argument("--tau", type=float, default=0.60, help="Equivariance threshold")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)

    samples = load_dataset(args.dataset)
    logger.info("Loaded %d samples from %s", len(samples), args.dataset)

    if args.backbone == "all":
        selected = list(BACKBONES.keys())
    else:
        selected = [args.backbone]

    all_results = {}
    for key in selected:
        display_name, factory = BACKBONES[key]
        backbone = factory()
        results, metrics = run_evaluation(
            display_name, backbone, samples,
            k=args.k, tau=args.tau,
        )
        all_results[display_name] = (results, metrics)

    logger.info("=" * 72)
    logger.info("SUMMARY")
    logger.info("=" * 72)
    logger.info("%-25s %8s %8s %8s %8s", "Backbone", "F1", "Acc", "OvAcc", "AR")
    logger.info("%-25s %8s %8s %8s %8s", "-" * 25, "-" * 8, "-" * 8, "-" * 8, "-" * 8)
    for name, (_, metrics) in all_results.items():
        logger.info(
            "%-25s %8.4f %8.4f %8.4f %8.4f",
            name, metrics.f1, metrics.accuracy, metrics.overall_accuracy,
            metrics.abstention_rate,
        )
    logger.info("=" * 72)


if __name__ == "__main__":
    main()
