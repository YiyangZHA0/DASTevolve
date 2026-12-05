#!/usr/bin/env python3
"""Run the archive-backed TrpB benchmark."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import ast_controller as runner
import modular_objective as mechanism
import ridge_gpu as gpu
import trpb_features as features
from experiment_setup import arguments, cuda_device, load_search_inputs, value_hash


def scale(train: np.ndarray, values: np.ndarray) -> np.ndarray:
    spread = float(train.std())
    if not spread > 0:
        raise ValueError("zero archive scale")
    return (values - float(train.mean())) / spread


def ndcg(values: np.ndarray, ordered_indices: Sequence[int]) -> float:
    if not ordered_indices:
        return 0.0
    relevance = values - float(values.min())
    gains = np.expm1(np.log(2.0) * np.clip(relevance, 0.0, 40.0))
    k = len(ordered_indices)
    discounts = np.log2(np.arange(2, k + 2))
    dcg = float(np.sum(gains[np.asarray(ordered_indices, dtype=int)] / discounts))
    ideal = np.sort(gains)[::-1][:k]
    idcg = float(np.sum(ideal / discounts))
    return dcg / idcg if idcg > 0 else 0.0


def objective(
    archive: Sequence[Mapping[str, Any]], candidates: Sequence[Mapping[str, Any]],
    program_seed: int, ast: Mapping[str, Any], mechanism: Any,
    classes: Mapping[str, str], activity_weight: float,
) -> tuple[np.ndarray, np.ndarray]:
    archive_real = np.asarray([float(row["target"]) for row in archive], dtype=np.float64)
    candidate_real = np.asarray([float(row["target"]) for row in candidates], dtype=np.float64)
    archive_program = np.asarray([
        mechanism.program_value(row, program_seed, ast, classes) for row in archive
    ], dtype=np.float64)
    candidate_program = np.asarray([
        mechanism.program_value(row, program_seed, ast, classes) for row in candidates
    ], dtype=np.float64)
    archive_composite = activity_weight * scale(archive_real, archive_real) + (1.0 - activity_weight) * scale(archive_program, archive_program)
    candidate_composite = activity_weight * scale(archive_real, candidate_real) + (1.0 - activity_weight) * scale(archive_program, candidate_program)
    return archive_composite, candidate_composite


def main() -> int:
    args, protocol = arguments("archive", __doc__)
    rows, allowed, prior, starting_ast, llm_asts, target_asts = load_search_inputs(args.input_dir)
    device = cuda_device(args.device)
    import torch

    args.output_dir.mkdir(parents=True, exist_ok=False)
    seeds = protocol["episode_seeds"]
    archive = [row for row in rows if row["protocol_role"] == protocol["data"]["fit_role"]]
    candidates = [row for row in rows if row["protocol_role"] == protocol["data"]["hidden_candidate_role"]]
    candidate_ids = np.asarray([str(row["variant_id"]) for row in candidates], dtype=str)
    candidate_real = np.asarray([float(row["target"]) for row in candidates], dtype=np.float64)
    classes = mechanism.residue_classes()
    rounds = int(protocol["evolution"]["rounds"])
    batch = int(protocol["evolution"]["batch_size"])
    shift = int(protocol["evolution"]["environment_shift_before_round"])
    first_revision, second_revision = protocol["program_revisions"]["rounds"]
    if second_revision != shift:
        raise ValueError("The second program revision must coincide with the phase change")
    alpha = float(protocol["gpu"]["ridge_alpha"])
    activity_weight = float(protocol["objective"]["experimental_activity_weight"])
    arms = list(protocol["arms"])
    model_arms = {
        "full_dast_llm_dual_ast": "full_dast", "static_dast": "full_dast",
        "single_ast_llm": "full_dast", "flat_llm_memory": "flat_no_ast",
        "bayesian_ridge_onehot": "onehot_ridge", "oracle_dast_upper_bound": "full_dast",
    }
    phase_aware = {"full_dast_llm_dual_ast", "flat_llm_memory", "bayesian_ridge_onehot", "oracle_dast_upper_bound"}
    query_rows = []
    round_scores = []
    episode_scores = []

    for episode_number, seed in enumerate(seeds, 1):
        print(f"[development episode {episode_number}/{len(seeds)}] seed={seed}", flush=True)
        archive_targets: dict[str, np.ndarray] = {}
        candidate_targets: dict[str, np.ndarray] = {}
        for phase, offset in (("a", "phase_a_program_seed_offset"), ("b", "phase_b_program_seed_offset")):
            archive_target, candidate_target = objective(
                archive, candidates, seed + int(protocol["objective"][offset]), target_asts[phase],
                mechanism, classes, activity_weight,
            )
            archive_targets[phase] = archive_target
            candidate_targets[phase] = candidate_target
        histories = {arm: [] for arm in arms}
        phase_order = {arm: {"a": [], "b": []} for arm in arms}
        prefix_scores = {arm: [] for arm in arms}
        random_orders = {phase: np.random.default_rng(seed + (0 if phase == "a" else 10000)).permutation(len(candidates)).tolist() for phase in ("a", "b")}
        for round_number in range(1, rounds + 1):
            phase = "a" if round_number < shift else "b"
            hidden_target = candidate_targets[phase]
            for arm in arms:
                used = {int(item["candidate_index"]) for item in histories[arm]}
                available = [index for index in range(len(candidates)) if index not in used]
                ast_hash = None
                if arm == "random_search":
                    selected = [index for index in random_orders[phase] if index not in used][:batch]
                else:
                    if arm == "full_dast_llm_dual_ast":
                        ast = starting_ast if round_number < first_revision else llm_asts[phase]
                    elif arm == "static_dast":
                        ast = starting_ast
                    elif arm == "single_ast_llm":
                        ast = runner.independent_functional_ast(llm_asts[phase], allowed)
                    elif arm == "oracle_dast_upper_bound":
                        ast = target_asts[phase]
                    else:
                        ast = starting_ast
                    if arm in phase_aware:
                        base_targets = archive_targets[phase]
                        visible_history = [item for item in histories[arm] if item["phase"] == phase]
                    else:
                        base_targets = archive_targets["a"]
                        visible_history = histories[arm]
                    training = [{**row, "target": float(value)} for row, value in zip(archive, base_targets, strict=True)]
                    training.extend({**candidates[int(item["candidate_index"])], "target": float(item["target"])} for item in visible_history)
                    evaluator = runner.Evaluator(torch=torch, feature_module=features, gpu_module=gpu, prior=prior, allowed=allowed, device=device, alpha=alpha)
                    prediction = evaluator.predict(training, [candidates[index] for index in available], model_arms[arm], ast)
                    available_ids = candidate_ids[np.asarray(available, dtype=int)]
                    rank_order = np.lexsort((available_ids, -prediction))
                    selected = [available[int(index)] for index in rank_order[:batch]]
                    ast_hash = value_hash(ast)
                for rank, index in enumerate(selected, 1):
                    value = float(hidden_target[index])
                    histories[arm].append({"candidate_index": index, "phase": phase, "target": value})
                    query_rows.append({"episode_seed": seed, "round": round_number, "phase": phase, "arm": arm, "batch_rank": rank, "variant_id": str(candidate_ids[index]), "objective": value, "experimental_activity": float(candidate_real[index]), "ast_value_hash": ast_hash})
                # Measure the current phase's ordered prefix against its complete candidate pool.
                ordered = phase_order[arm][phase]
                ordered.extend(selected)
                score = ndcg(hidden_target, ordered)
                prefix_scores[arm].append(score)
                round_scores.append({
                    "episode_seed": seed, "arm": arm, "round": round_number, "phase": phase,
                    "prefix_ndcg": score,
                })
        for arm in arms:
            episode_scores.append({
                "episode_seed": seed, "arm": arm, "ndcg_auc": float(np.mean(prefix_scores[arm])),
            })
    pq.write_table(pa.Table.from_pylist(round_scores), args.output_dir / "round_scores.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(episode_scores), args.output_dir / "episode_scores.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(query_rows), args.output_dir / "query_trajectories.parquet", compression="zstd")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
