"""Prepare the Figure 3A–B archive experiment inputs from FLIP2 and ESM-2."""

import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "raw" / "by_position.csv.gz"
SOURCE_SHA256 = "924a3f4942d89d123856905caac60c2a6739f2bdd92e879caafe9b5e3619cf17"
REFERENCE = (
    "MKGYFGPYGGQYVPEILMGALEELEAAYEGIMKDESFWKEFNDLLRDYAGRPTPLYFARRLSEKYGARVYLKREDLLHTGAH"
    "KINNAIGQVLLAKLMGKTRIIAETGAGQHGVATATAAALFGMECVIYMGEEDTIRQKLNVERMKLLGAKVVPVKSGSRTLKDA"
    "IDEALRDWITNLQTTYYVFGSVVGPHPYPIIVRNFQKVIGEETKKQIPEKEGRLPDYIVACVSGGSNAAGIFYPFIDSGVKLIG"
    "VEAGGEGLETGKHAASLLKGKIGYLHGSKTFVLQDDWGQVQVSHSVSAGLDYSGVGPEHAYWRETGKVLYDAVTDEEALDAFI"
    "ELSRLEGIIPALESSHALAYLKKINIKGKVVVVNLSGRGDKDLESVLNHPYVRERIR"
)
POSITIONS = (104, 105, 106, 107, 108, 117, 118, 119, 162, 166, 182, 183, 184, 185, 186, 227, 228, 230, 231, 301)
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
MODEL_ID = "facebook/esm2_t6_8M_UR50D"
MODEL_REVISION = "c731040fcd8d73dceaa04b0a8e6329b345b0f5df"
MODEL_FILES = {
    "config.json": "facb9355e8252149f6f99dff5fd1e32e890c3c655362b261d0c81cd6b5839c85",
    "model.safetensors": "24c5fa474c48f3b754b86efe752d5f189d2bcd88190fa2270fc92b2ef3034189",
    "special_tokens_map.json": "3aedcd4211c0d43aec4e607ff60a63255f3174ead795e997350f09a5f8cd9ee1",
    "tokenizer_config.json": "7e9161ecdb548ec45a41cbc6b24aa4476fdd418461f491c4207baa99419a29ad",
    "vocab.txt": "0b82cc0a7c7cf9e567b1e5892d793285b9fbae822c964ca48696f7db44598e03",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.write_bytes((json.dumps(data, indent=2, sort_keys=True) + "\n").encode("utf-8"))


def make_observations(source):
    mutation = pa.struct([
        pa.field("position_1based", pa.int16(), nullable=False),
        pa.field("ref_aa", pa.string(), nullable=False),
        pa.field("alt_aa", pa.string(), nullable=False),
    ])
    schema = pa.schema([
        pa.field("variant_id", pa.string(), nullable=False),
        pa.field("sequence", pa.string(), nullable=False),
        pa.field("mutations", pa.list_(mutation), nullable=False),
        pa.field("mutation_count", pa.int8(), nullable=False),
        pa.field("mutation_string", pa.string(), nullable=False),
        pa.field("target", pa.float64(), nullable=False),
        pa.field("protocol_role", pa.string(), nullable=False),
    ])
    observations = []
    with gzip.open(source, "rt", encoding="ascii", newline="") as stream:
        for record in csv.DictReader(stream):
            # The upstream gzip contains the official test split. Never parse its targets.
            if record["set"] != "train":
                continue
            seq = record["sequence"]
            mutations = [
                {"position_1based": pos, "ref_aa": REFERENCE[pos - 1], "alt_aa": seq[pos - 1]}
                for pos in POSITIONS if seq[pos - 1] != REFERENCE[pos - 1]
            ]
            edits = ";".join(f"{m['ref_aa']}{m['position_1based']}{m['alt_aa']}" for m in mutations)
            variant_hash = hashlib.sha256(b"flip2-v3\0trpb\0" + seq.encode("ascii")).hexdigest()
            observations.append({
                "variant_id": "trpb_" + variant_hash, "sequence": seq, "mutations": mutations,
                "mutation_count": len(mutations), "mutation_string": edits, "target": float(record["target"]),
                "protocol_role": {"True": "dev", "False": "fit_train"}[record["validation"]],
            })
    counts = Counter(row["protocol_role"] for row in observations)
    if counts != {"fit_train": 31557, "dev": 7889}:
        raise ValueError(f"Unexpected FLIP2 split counts: {counts}")
    observations.sort(key=lambda row: row["variant_id"])
    return pa.Table.from_pylist(observations, schema=schema)


def make_prior(model_dir, device):
    import torch
    from transformers import EsmForMaskedLM, EsmTokenizer

    if model_dir is None:
        from huggingface_hub import snapshot_download
        model_dir = Path(snapshot_download(MODEL_ID, revision=MODEL_REVISION, allow_patterns=list(MODEL_FILES)))
    for name, expected in MODEL_FILES.items():
        if digest(model_dir / name) != expected:
            raise ValueError(f"Checkpoint file differs from the recorded ESM-2 model: {name}")
    tokenizer = EsmTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = EsmForMaskedLM.from_pretrained(str(model_dir), local_files_only=True, use_safetensors=True)
    model.to(device).eval()
    tokens = tokenizer(REFERENCE, return_tensors="pt")["input_ids"].to(device)
    if tokenizer.convert_ids_to_tokens(tokens[0, 1:-1].tolist()) != list(REFERENCE):
        raise ValueError("The tokenization does not match the TrpB reference numbering")
    # One leading CLS token puts each one-based residue at its own token index.
    batch = tokens.repeat(len(POSITIONS), 1)
    row = torch.arange(len(POSITIONS), device=device)
    col = torch.tensor(POSITIONS, device=device)
    batch[row, col] = tokenizer.mask_token_id
    with torch.inference_mode():
        logits = model(input_ids=batch).logits[row, col]
        log_p = logits.float().log_softmax(dim=-1)[:, tokenizer.convert_tokens_to_ids(list(AMINO_ACIDS))]
        values = log_p.cpu().tolist()

    records = []
    for pos, probs in zip(POSITIONS, values):
        parent = REFERENCE[pos - 1]
        parent_log_p = probs[AMINO_ACIDS.index(parent)]
        ordered = sorted(zip(AMINO_ACIDS, probs), key=lambda pair: -pair[1])
        for rank, (residue, value) in enumerate(ordered, start=1):
            records.append({
                "position_1based": pos, "position_0based": pos - 1, "parent_residue": parent,
                "residue": residue, "log_probability": value, "delta_from_parent": value - parent_log_p,
                "rank_at_position": rank,
            })
    schema = pa.schema([
        pa.field("position_1based", pa.int16(), nullable=False),
        pa.field("position_0based", pa.int16(), nullable=False),
        pa.field("parent_residue", pa.string(), nullable=False),
        pa.field("residue", pa.string(), nullable=False),
        pa.field("log_probability", pa.float64(), nullable=False),
        pa.field("delta_from_parent", pa.float64(), nullable=False),
        pa.field("rank_at_position", pa.int8(), nullable=False),
    ])
    return pa.Table.from_pylist(records, schema=schema)


def prepare(out, model_dir, device):
    if out.is_relative_to(HERE.parents[1]):
        raise ValueError("Choose an output directory outside the repository")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError(f"Choose a new or empty output directory: {out}")
    if digest(SOURCE) != SOURCE_SHA256:
        raise ValueError("FLIP2 v3 by_position.csv.gz checksum mismatch")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as scratch:
        inputs = Path(scratch) / "inputs"
        inputs.mkdir()
        observations = make_observations(SOURCE)
        pq.write_table(observations, inputs / "visible_observations.parquet", version="2.6",
                       compression="zstd", compression_level=9, use_dictionary=True,
                       write_statistics=False, data_page_version="1.0", row_group_size=65536)
        pq.write_table(make_prior(model_dir, device), inputs / "masked_marginals.parquet")
        shutil.copyfile(HERE / "trpb_dual_ast_v1.json", inputs / "trpb_dual_ast_v1.json")
        core = [183, 184, 227, 228]
        reference = {
            "schema_version": "dastbench.trpb.v0", "reference_id": "trpb_tm9d8star_construct_389",
            "numbering": "Tm9D8*_construct_1based", "sequence_length": len(REFERENCE),
            "sequence_sha256": hashlib.sha256(REFERENCE.encode("ascii")).hexdigest(),
            "allowed_variable_positions_1based": list(POSITIONS), "core_positions_1based": core,
            "core_parent_state": "".join(REFERENCE[i-1] for i in core),
            "validation": {
                "all_candidate_differences_within_allowed_positions": True,
                "claim": "dataset-internal canonical reference for the FLIP2 by_position adapter",
                "exact_zero_mutation_candidate_count_in_flip2": 1,
                "external_caltech_raw_fasta_crosscheck": "deferred; raw archive is not required for minimal v0",
            },
        }
        write_json(inputs / "reference.json", reference)
        manifest = {
            "official_test_labels_read": False, "source_sha256": SOURCE_SHA256,
            "prior_model": MODEL_ID, "prior_model_revision": MODEL_REVISION, "prior_device": device,
            "inputs": {p.name: {"path": p.name, "sha256": digest(p)} for p in sorted(inputs.iterdir())},
        }
        write_json(inputs / "manifest.json", manifest)
        if out.is_dir():
            out.rmdir()  # An empty user-created directory may be replaced atomically.
        inputs.rename(out)


if __name__ == "__main__":
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new or empty directory outside the checkout")
    parser.add_argument("--model-dir", type=Path, help="local copy of the pinned ESM-2 8M checkpoint")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Torch device for the masked prior (paper run used CUDA)")
    args = parser.parse_args()
    prepare(args.out.resolve(), args.model_dir, args.device)
