"""Shared fixed inputs and reference-assisted programs for the TrpB archive search."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq

import ast_controller as runner
import ridge_gpu as gpu
from phase_change import build_phase_b_ast

ROOT = Path(__file__).resolve().parent


def arguments(protocol_name, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--input-dir", required=True, type=Path,
                        help="Directory produced by prepare_inputs.py")
    parser.add_argument("--output-dir", required=True, type=Path,
                        help="New directory outside the repository for the query records")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    if args.output_dir.is_relative_to(ROOT.parents[1]):
        parser.error("--output-dir must be outside the repository")
    return args, json.loads((ROOT / "protocols" / f"{protocol_name}.json").read_text())


def load_search_inputs(input_dir):
    source = json.loads((input_dir / "manifest.json").read_text())
    if source.get("official_test_labels_read") is not False:
        raise ValueError("Expected an input manifest prepared from the visible training split")
    paths = {}
    for name in ("visible_observations.parquet", "reference.json",
                 "masked_marginals.parquet", "trpb_dual_ast_v1.json"):
        item = source["inputs"][name]
        path = input_dir / item["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(f"Prepared input hash mismatch: {name}")
        paths[name] = path
    reference = json.loads(paths["reference.json"].read_text())
    allowed = tuple(reference["allowed_variable_positions_1based"])
    prior = gpu._load_prior(paths["masked_marginals.parquet"], allowed)
    reference_ast = runner.initial_ast(json.loads(paths["trpb_dual_ast_v1.json"].read_text()), allowed)
    phase_b = build_phase_b_ast(reference_ast, runner, allowed)
    target_asts = {"a": reference_ast, "b": phase_b}
    starting_ast = runner.corrupt_ast(reference_ast, 1.0, 2026080501)
    revisions = {}
    for phase, target in target_asts.items():
        path = ROOT / "patches" / f"PHASE_{phase.upper()}_AST.json"
        revisions[phase] = runner.normalize_ast(json.loads(path.read_text()), allowed)
        if revisions[phase] != target:
            raise ValueError(f"Frozen revision for phase {phase} differs from the reference program")
    table = pq.read_table(paths["visible_observations.parquet"],
                          columns=["variant_id", "mutations", "target", "protocol_role"])
    return table.to_pylist(), allowed, prior, starting_ast, revisions, target_asts


def cuda_device(name):
    import torch

    device = torch.device(name)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("The published ridge implementation requires a CUDA-enabled PyTorch installation")
    return device


def value_hash(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()
