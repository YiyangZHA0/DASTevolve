"""Shared frozen AST transitions for the TrpB closed-loop benchmark."""

from __future__ import annotations

from typing import Any, Mapping, Sequence


def build_phase_b_ast(
    reference_ast: Mapping[str, Any], runner: Any, allowed: Sequence[int]
) -> dict[str, Any]:
    """Apply a deterministic local structural patch and a two-edge functional remap."""
    structural_patch = runner.corrupt_ast(reference_ast, 0.25, 2026080507)
    functional = []
    for node in reference_ast["functional_ast"]["nodes"]:
        children = list(node["mapped_structural_nodes"])
        if node["id"] == "peripheral_tuning":
            children = ["segment_104_108", "core_left_182_186"]
        elif node["id"] == "core_chemistry":
            children = ["segment_117_119", "core_right_227_231"]
        functional.append({"id": str(node["id"]), "mapped_structural_nodes": children})
    return runner.normalize_ast({
        "structural_nodes": [
            {"id": str(node["id"]), "positions_1based": list(node["positions_1based"])}
            for node in structural_patch["structural_ast"]["nodes"]
        ],
        "functional_nodes": functional,
    }, allowed)
