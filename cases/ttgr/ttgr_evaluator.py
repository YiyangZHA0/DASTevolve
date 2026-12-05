"""Case-local evaluator for four-state TtgR naltrexone selectivity design."""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Tuple

from astevolve.evaluation.contracts import EvaluatorContext, ScoreTerm
from astevolve.evaluation.plugins.registry import EvaluatorPluginSpec, register_plugin


PLUGIN_NAME = "ttgr_blind"
WT = "MVRRTKEEAQETRAQIIEAAERAFYKRGVARTTLADIAELAGVTRGAIYWHFNNKAELVQALLDSLHETHDHLARASESEDEVDPLGCMRKLLLQVFNELVLDARTRRINEILHHKCEFTDDMCEIRQQRQSAVLDCHKGITLALANAVRRGQLPGELDAERAAVAMFAYVDGLIRRWLLLPDSVDLLGDVEKWVDTGLDMLRLSPALRK"
STANDARD_AA = tuple("ACDEFGHIKLMNPQRSTVWY")
EDITABLE_SPANS: Tuple[Tuple[int, int], ...] = ((53, 79), (83, 116))
EDITABLE_POSITIONS = frozenset(
    position for start, end in EDITABLE_SPANS for position in range(start, end)
)
ALLOWED = {position: set(STANDARD_AA) for position in sorted(EDITABLE_POSITIONS)}
MAX_MUTATIONS = 12


def _clamp01(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, number)) if math.isfinite(number) else 0.0


def _weight(context: EvaluatorContext, name: str, default: float) -> float:
    values = context.score_config.get("evaluator_weights", {})
    try:
        return float(values.get(name, default)) if isinstance(values, Mapping) else float(default)
    except (TypeError, ValueError):
        return float(default)


def _states(structure: Mapping[str, Any]) -> Dict[str, Mapping[str, Any]]:
    return {str(item.get("name")): item for item in structure.get("states", []) or [] if isinstance(item, Mapping) and item.get("name")}


def _plddt(state: Optional[Mapping[str, Any]]) -> Optional[float]:
    if not isinstance(state, Mapping):
        return None
    summary = state.get("structure_metrics", {})
    scalar = summary.get("scalar", {}) if isinstance(summary, Mapping) else {}
    value = scalar.get("plddt") if isinstance(scalar, Mapping) else None
    if value is None:
        confidence = state.get("confidence_metrics", {})
        value = confidence.get("plddt") if isinstance(confidence, Mapping) else None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _objective(structure: Mapping[str, Any], name: str) -> Tuple[float, bool, Dict[str, Any]]:
    pack = structure.get("multistate_objectives", {})
    objectives = pack.get("objectives", {}) if isinstance(pack, Mapping) else {}
    item = objectives.get(name, {}) if isinstance(objectives, Mapping) else {}
    if not isinstance(item, Mapping) or not item:
        return 0.0, False, {}
    details = item.get("details", {})
    available = not bool(item.get("warnings"))
    return _clamp01(item.get("score")), available, dict(details) if isinstance(details, Mapping) else {}


def _candidate(context: EvaluatorContext) -> str:
    sequences = context.out.get("seqs")
    if not isinstance(sequences, Mapping):
        sequences = context.out.get("best_seqs")
    return str(sequences.get("T") or "") if isinstance(sequences, Mapping) else ""


class TTGRBlindPlugin:
    name = PLUGIN_NAME

    def score_terms(self, context: EvaluatorContext) -> list[ScoreTerm]:
        candidate = _candidate(context)
        scope = context.score_config.get("mutation_scope_contract", {})
        active_by_chain = scope.get("active_positions_by_chain", {}) if isinstance(scope, Mapping) else {}
        active = {int(item) for item in active_by_chain.get("T", [])} if isinstance(active_by_chain, Mapping) else set()
        changes = [index for index, (before, after) in enumerate(zip(WT, candidate)) if before != after] if len(candidate) == len(WT) else []
        alphabet_violations = [
            {"position": index, "residue": candidate[index], "allowed": sorted(ALLOWED.get(index, set()))}
            for index in changes
            if index not in ALLOWED or candidate[index] not in ALLOWED[index]
        ]
        sequence_pass = (
            bool(candidate)
            and len(candidate) == len(WT)
            and set(changes) <= active
            and len(changes) <= MAX_MUTATIONS
            and not alphabet_violations
        )

        states = _states(context.structure)
        apo = states.get("candidate_apo")
        nal = states.get("candidate_plus_naltrexone")
        end = states.get("candidate_plus_endoxifen")
        tam = states.get("candidate_plus_tamoxifen")
        apo_plddt = _plddt(apo)
        nal_plddt = _plddt(nal)
        end_plddt = _plddt(end)
        tam_plddt = _plddt(tam)
        state_complete = all(
            state is not None and _plddt(state) is not None and bool(state.get("cif_path") or state.get("structure_path"))
            for state in (apo, nal, end, tam)
        )
        all_plddts = (apo_plddt, nal_plddt, end_plddt, tam_plddt)
        fold_available = all(value is not None for value in all_plddts)
        fold_score = min(_clamp01((value or 0.0) / 100.0) for value in all_plddts) if fold_available else 0.0

        target_score, target_available, target_details = _objective(context.structure, "naltrexone_primary_pocket_proxy")
        end_score, end_available, end_details = _objective(context.structure, "endoxifen_counter_pocket_proxy")
        tam_score, tam_available, tam_details = _objective(context.structure, "tamoxifen_counter_pocket_proxy")
        counter_available = target_available and end_available and tam_available
        worst_counter = max(end_score, tam_score) if counter_available else 0.0
        mean_counter = 0.5 * (end_score + tam_score) if counter_available else 0.0
        counter_margin = (target_score - worst_counter) if counter_available else 0.0
        counter_score = _clamp01(0.5 + 0.5 * counter_margin) if counter_available else 0.0

        apo_dimer, apo_dimer_available, apo_dimer_details = _objective(context.structure, "apo_dimer_interface")
        nal_dimer, nal_dimer_available, nal_dimer_details = _objective(context.structure, "naltrexone_dimer_interface")
        dimer_available = apo_dimer_available and nal_dimer_available
        dimer_score = min(apo_dimer, nal_dimer) if dimer_available else 0.0
        transition_score, transition_available, transition_details = _objective(context.structure, "apo_to_naltrexone_allosteric_geometry")
        burden_score = 1.0 - _clamp01(len(changes) / float(MAX_MUTATIONS))

        return [
            ScoreTerm(
                "ttgr_state_evidence_complete",
                "task_correctness",
                1.0 if state_complete else 0.0,
                _weight(context, "eval_ttgr_state_evidence", 0.0),
                {
                    "state": "preserve",
                    "required": True,
                    "hard_gate": True,
                    "hard_gate_min_score": 1.0,
                    "hard_gate_reason": "ttgr_four_state_structure_evidence_missing",
                    "apo_plddt": apo_plddt,
                    "nal_plddt": nal_plddt,
                    "end_plddt": end_plddt,
                    "tam_plddt": tam_plddt,
                },
                [] if state_complete else ["four-state (apo/naltrexone/endoxifen/tamoxifen) structure evidence is incomplete"],
                PLUGIN_NAME,
                state_complete,
            ),
            ScoreTerm(
                "ttgr_sequence_contract",
                "semantic_constraint",
                1.0 if sequence_pass else 0.0,
                _weight(context, "eval_ttgr_sequence_contract", 0.0),
                {
                    "state": "preserve",
                    "required": True,
                    "hard_gate": True,
                    "hard_gate_min_score": 1.0,
                    "hard_gate_reason": "ttgr_sequence_contract_failed",
                    "changes_zero_based": changes,
                    "active_positions_zero_based": sorted(active),
                    "alphabet_violations": alphabet_violations,
                    "max_mutations": MAX_MUTATIONS,
                    "generator_hard_alphabet_enforcement": True,
                    "evaluator_hard_alphabet_enforcement": True,
                },
                [] if sequence_pass else ["candidate violates active scope, mutation budget, length, or editable region"],
                PLUGIN_NAME,
                bool(candidate),
            ),
            ScoreTerm(
                "ttgr_fold_guardrail",
                "task_specific",
                fold_score,
                _weight(context, "eval_ttgr_fold_guardrail", 0.15),
                {
                    "state": "preserve",
                    "required": True,
                    "hard_gate": True,
                    "hard_gate_min_score": 0.45,
                    "hard_gate_reason": "ttgr_fold_confidence_floor_failed",
                    "apo_plddt": apo_plddt,
                    "nal_plddt": nal_plddt,
                    "end_plddt": end_plddt,
                    "tam_plddt": tam_plddt,
                },
                [] if fold_available else ["four-state fold confidence unavailable"],
                PLUGIN_NAME,
                fold_available,
            ),
            ScoreTerm(
                "ttgr_dimer_guardrail",
                "task_specific",
                dimer_score,
                _weight(context, "eval_ttgr_dimer_guardrail", 0.15),
                {
                    "state": "preserve",
                    "required": True,
                    "apo": apo_dimer_details,
                    "naltrexone": nal_dimer_details,
                },
                [] if dimer_available else ["dimer interface proxy unavailable"],
                PLUGIN_NAME,
                dimer_available,
            ),
            ScoreTerm(
                "ttgr_target_pocket_proxy",
                "task_specific",
                target_score,
                _weight(context, "eval_ttgr_target_pocket_proxy", 0.30),
                {
                    "state": "positive",
                    "required": True,
                    "report_details": target_details,
                },
                [] if target_available else ["target pocket proxy unavailable"],
                PLUGIN_NAME,
                target_available,
            ),
            ScoreTerm(
                "ttgr_counter_relative_margin_proxy",
                "task_specific",
                counter_score,
                _weight(context, "eval_ttgr_counter_relative_margin_proxy", 0.25),
                {
                    "state": "negative",
                    "required": True,
                    "enabled": True,
                    "target_pocket_proxy": target_score,
                    "endoxifen_pocket_proxy": end_score,
                    "tamoxifen_pocket_proxy": tam_score,
                    "worst_counter_pocket_proxy": worst_counter,
                    "mean_counter_pocket_proxy": mean_counter,
                    "target_minus_worst_counter": counter_margin,
                    "endoxifen": end_details,
                    "tamoxifen": tam_details,
                },
                [] if counter_available else ["counter-ligand (endoxifen/tamoxifen) pocket proxy unavailable"],
                PLUGIN_NAME,
                counter_available,
            ),
            ScoreTerm(
                "ttgr_allosteric_transition_proxy",
                "task_specific",
                transition_score,
                _weight(context, "eval_ttgr_allosteric_transition_proxy", 0.10),
                {
                    "state": "positive",
                    "required": True,
                    "report_details": transition_details,
                },
                [] if transition_available else ["allosteric geometry proxy unavailable"],
                PLUGIN_NAME,
                transition_available,
            ),
            ScoreTerm(
                "ttgr_mutation_burden",
                "regularization",
                burden_score,
                _weight(context, "eval_ttgr_mutation_burden", 0.05),
                {
                    "state": "preserve",
                    "mutation_count": len(changes),
                    "maximum": MAX_MUTATIONS,
                },
                [],
                PLUGIN_NAME,
                bool(candidate),
            ),
        ]


def register_ttgr_plugin() -> None:
    register_plugin(
        EvaluatorPluginSpec(
            name=PLUGIN_NAME,
            factory="cases.ttgr.ttgr_evaluator:TTGRBlindPlugin",
            weight_fields=(
                "eval_ttgr_state_evidence",
                "eval_ttgr_sequence_contract",
                "eval_ttgr_fold_guardrail",
                "eval_ttgr_dimer_guardrail",
                "eval_ttgr_target_pocket_proxy",
                "eval_ttgr_counter_relative_margin_proxy",
                "eval_ttgr_allosteric_transition_proxy",
                "eval_ttgr_mutation_burden",
            ),
        ),
        replace=True,
    )


__all__ = ["ALLOWED", "EDITABLE_POSITIONS", "EDITABLE_SPANS", "MAX_MUTATIONS", "TTGRBlindPlugin", "register_ttgr_plugin"]
