"""Batch generation of semantic plausibility vectors for traffic flows.

The default ``label-blind`` prompt estimates plausibility from flow evidence
without exposing the assigned dataset label. Label-informed prompts remain
available as explicit, auditable ablations.

Example:
    python main.py --dataset ISCXVPN --variants label-blind full \
        --sample-size 100 --batch-size 8 --seed 7
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import re
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np


SYSTEM_MESSAGE = (
    "You are an expert annotator for encrypted-traffic classification. "
    "Estimate a probability distribution over the supplied classes from the "
    "available evidence. Return probabilities only."
)

DATASET_CLASSES: Dict[str, Tuple[str, ...]] = {
    "ISCXVPN": (
        "VPN-filetransfer",
        "VPN-VoIP",
        "VPN-traP2P",
        "VPN-Chat",
        "VPN-Email",
        "VPN-Streaming",
        "VPN-Browse",
    ),
    "ISCXnonVPN": (
        "Filetransfer",
        "VoIP",
        "Chat",
        "Email",
        "Streaming",
        "Browse",
    ),
    "ISCXTor": ("FTP", "VoIP", "Chat", "Email", "Streaming", "Browsing", "P2P"),
    "USTCTFC": (
        "Cridex",
        "Geodo",
        "Htbot",
        "Miuref",
        "Neris",
        "Nsis-ay",
        "Shifu",
        "Tinba",
        "Virut",
        "Zeus",
        "Benign",
    ),
}

APPLICATION_BACKGROUND = """- Browsing: HTTPS web traffic.
- Email: SMTP/S, POP3/SSL, or IMAP/SSL traffic.
- Chat: instant messaging such as Facebook, Hangouts, Skype, ICQ, or AIM.
- Streaming: multimedia services such as YouTube or Vimeo.
- FileTransfer/FTP: Skype file transfer, SFTP, or FTPS.
- VoIP: voice calls such as Facebook, Hangouts, or Skype.
- P2P: peer-to-peer file sharing such as BitTorrent.
- "Not available" means that the field was absent for this flow."""

MALWARE_BACKGROUND = """- Cridex, Geodo, Zeus, Shifu, and Tinba are banking trojans that may use HTTP/HTTPS command and control.
- Htbot, Miuref, Neris, Nsis-ay, and Virut include bots, worms, and backdoors with diverse TCP/UDP behavior.
- Regular beaconing, unusual ports, stable packet sizes, and non-browser TLS may indicate malware.
- Benign traffic includes interactive web and email behavior with more variable sizes and timing.
- "Not available" means that the field was absent for this flow."""

PROMPT_VARIANTS = (
    "label-blind",
    "label-informed",
    "full",
    "no-tiebreak",
    "no-0.7",
    "label-only",
    "corrupted-label",
    "metadata-masking",
)
METADATA_COMPONENTS = ("flow_profile", "transmission_summary", "app_summary")
DEFAULT_MODELS = ("Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen3-8B-FP8")
DEFAULT_TEMPERATURES = (0.1, 0.2, 0.5, 0.7, 1.0)
DEFAULT_VOTER_SEEDS = (11, 23, 37, 53, 71)
QUERY_CACHE_SCHEMA_VERSION = 2
STRICT_PARSE_MODE = "strict-json-array-v1"
PARSER_STATUS_SUCCESS = "success"
PARSER_STATUS_FALLBACK = "fallback"
MAX_PARSE_RETRIES = 3
FALLBACK_POLICY = "uniform-after-strict-parse-failure-v1"


@dataclass(frozen=True)
class PromptPolicy:
    include_metadata: bool
    include_label: bool
    strong_label_prior: bool = False
    tie_break_to_label: bool = False
    require_dominant_class: bool = False
    corrupt_label: bool = False
    mask_components: Tuple[str, ...] = ()


@dataclass(frozen=True)
class ExperimentConfig:
    dataset: str
    input_csv: Path
    output_dir: Path
    variant: str = "label-blind"
    models: Tuple[str, ...] = DEFAULT_MODELS
    temperatures: Tuple[float, ...] = DEFAULT_TEMPERATURES
    voter_seeds: Tuple[int, ...] = DEFAULT_VOTER_SEEDS
    seed: int = 0
    model_revision: str = "main"
    aggregation: str = "weighted-topj"
    top_j: int = 3
    dirichlet_gamma: float = 0.1
    weight_temperature: float = 1.0
    agent_scores: Optional[Path] = None
    mask_components: Tuple[str, ...] = ("app_summary",)
    max_new_tokens: int = 128
    sample_size: Optional[int] = None
    batch_size: int = 8
    resume: bool = True


@dataclass
class PreparedExperiment:
    config: ExperimentConfig
    classes: Tuple[str, ...]
    flows: List[Dict[str, str]]
    prompts: List[Tuple[List[Dict[str, str]], Dict[str, Any]]]
    raw_path: Path
    cache: Dict[Any, Dict[str, Any]]
    model_artifacts: Dict[Tuple[str, str], Dict[str, Any]]
    source_sha256: str
    generation_environment: Dict[str, Any]
    agent_ids: List[str]
    outputs: Dict[str, List[Optional[List[float]]]]


def prompt_policy(variant: str, mask_components: Sequence[str] = ()) -> PromptPolicy:
    """Return the experimental factors associated with a prompt variant."""

    policies = {
        "label-blind": PromptPolicy(include_metadata=True, include_label=False),
        "label-informed": PromptPolicy(include_metadata=True, include_label=True),
        "full": PromptPolicy(
            include_metadata=True,
            include_label=True,
            strong_label_prior=True,
            tie_break_to_label=True,
            require_dominant_class=True,
        ),
        "no-tiebreak": PromptPolicy(
            include_metadata=True,
            include_label=True,
            strong_label_prior=True,
            require_dominant_class=True,
        ),
        "no-0.7": PromptPolicy(
            include_metadata=True,
            include_label=True,
            strong_label_prior=True,
            tie_break_to_label=True,
        ),
        "label-only": PromptPolicy(
            include_metadata=False,
            include_label=True,
            strong_label_prior=True,
            tie_break_to_label=True,
            require_dominant_class=True,
        ),
        "corrupted-label": PromptPolicy(
            include_metadata=True,
            include_label=True,
            strong_label_prior=True,
            tie_break_to_label=True,
            require_dominant_class=True,
            corrupt_label=True,
        ),
        "metadata-masking": PromptPolicy(
            include_metadata=True,
            include_label=False,
            mask_components=tuple(mask_components),
        ),
    }
    try:
        return policies[variant]
    except KeyError as exc:
        raise ValueError(f"unknown prompt variant: {variant}") from exc


def _optional_float(value: Any) -> Optional[float]:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _first_float(row: Mapping[str, Any], *keys: str) -> Optional[float]:
    for key in keys:
        value = _optional_float(row.get(key))
        if value is not None:
            return value
    return None


def _clean_text(value: Any, limit: int = 400) -> str:
    text = str(value or "").strip()
    if not text or text.lower() in {"nan", "none", "not available"}:
        return ""
    return text if len(text) <= limit else f"{text[:limit]}..."


def summarize_flow(row: Mapping[str, Any]) -> Dict[str, str]:
    """Convert one CSV row into the three evidence blocks used by prompts."""

    protocol = _clean_text(row.get("proto")) or "N/A"
    destination_port = _clean_text(row.get("dport")) or "N/A"
    duration = _optional_float(row.get("duration"))
    packet_count = _optional_float(row.get("packet_count"))
    average_packet_size = _optional_float(row.get("average_pkt_size"))
    packets_per_second = _optional_float(row.get("flowPktsPerSecond"))
    bytes_per_second = _optional_float(row.get("flowBytesPerSecond"))
    profile_parts = [f"Protocol {protocol}", f"destination port {destination_port}"]
    profile_parts.append(
        f"duration {duration:.3f} s" if duration is not None else "duration unavailable"
    )
    if packet_count is not None:
        profile_parts.append(f"packet count {packet_count:.0f}")
    elif duration is not None and duration > 0 and packets_per_second is not None:
        profile_parts.append(
            f"estimated packet count {round(duration * packets_per_second):d} "
            "(duration × packet rate)"
        )
    else:
        profile_parts.append("packet count unavailable")
    profile_parts.append(
        f"average packet size {average_packet_size:.1f} B"
        if average_packet_size is not None
        else "average packet size unavailable"
    )
    profile_parts.append(
        f"packet rate {packets_per_second:.3f}/s"
        if packets_per_second is not None
        else "packet rate unavailable"
    )
    profile_parts.append(
        f"byte rate {bytes_per_second:.3f} B/s"
        if bytes_per_second is not None
        else "byte rate unavailable"
    )
    flow_profile = "; ".join(profile_parts) + "."

    is_udp = protocol.upper() == "UDP"
    length_prefix = "json_udp_len" if is_udp else "json_tcp_len"
    length_mean = _first_float(row, f"{length_prefix}_mean", "tcp_len_mean")
    length_std = _first_float(row, f"{length_prefix}_std", "tcp_len_std")
    iat_mean = _first_float(row, "json_frame_time_delta_mean", "mean_flowiat")
    iat_std = _first_float(row, "json_frame_time_delta_std", "std_flowiat")
    transmission_parts = []
    if length_mean is not None and length_std is not None:
        size_pattern = (
            "highly variable"
            if length_mean != 0 and length_std / abs(length_mean) > 0.5
            else "stable"
        )
        transmission_parts.append(
            f"L4 length mean {length_mean:.3f}, standard deviation {length_std:.3f} "
            f"({size_pattern})"
        )
    else:
        transmission_parts.append("per-packet L4 length statistics unavailable")
    if iat_mean is not None and iat_std is not None:
        timing_pattern = (
            "bursty" if iat_mean != 0 and iat_std / abs(iat_mean) > 1.0 else "regular"
        )
        transmission_parts.append(
            f"flow inter-arrival mean {iat_mean:.6f}, standard deviation {iat_std:.6f} "
            f"({timing_pattern})"
        )
    else:
        transmission_parts.append("flow inter-arrival statistics unavailable")
    burstiness_rate = _optional_float(row.get("burstiness_rate"))
    if burstiness_rate is not None:
        transmission_parts.append(f"burstiness rate {burstiness_rate:.6f}")
    transmission_summary = "; ".join(transmission_parts) + "."

    semantic_fields = (
        ("SNI", "sni"),
        ("QUIC SNI", "quic_sni"),
        ("DNS", "dns_queries"),
        ("HTTP host", "http_host"),
        ("certificate DNS", "cert_dns_names"),
        ("certificate subject", "cert_subject"),
        ("certificate issuer", "cert_issuer"),
        ("HTTP user-agent", "http_user_agent"),
    )
    evidence = []
    for display_name, key in semantic_fields:
        value = _clean_text(row.get(key))
        if value:
            evidence.append(f"{display_name}: {value}")

    plaintext_fields = (
        ("HTTP", "json_http_request_uri_sequence"),
        ("STUN", "json_stun_type_sequence"),
        ("POP", "json_pop_command_sequence"),
        ("SMTP", "json_smtp_command_sequence"),
        ("AIM", "json_aim_family_sequence"),
    )
    for protocol_name, key in plaintext_fields:
        value = _clean_text(row.get(key))
        if value:
            evidence.append(f"{protocol_name} sequence: {value}")

    tls_mean = _first_float(row, "json_tls_record_length_mean", "tls_record_length_mean")
    tls_std = _first_float(row, "json_tls_record_length_std", "tls_record_length_std")
    if tls_mean is not None:
        tls_description = f"TLS record length mean {tls_mean:.3f}"
        if tls_std is not None:
            tls_description += f", standard deviation {tls_std:.3f}"
        evidence.append(tls_description)
    app_summary = "; ".join(evidence) if evidence else "No application-layer metadata available."

    return {
        "flow_profile": flow_profile,
        "transmission_summary": transmission_summary,
        "app_summary": app_summary,
    }


def corrupt_label(label: str, classes: Sequence[str], seed: int, flow_id: str) -> str:
    """Choose a deterministic incorrect label without depending on row order."""

    alternatives = [class_name for class_name in classes if class_name != label]
    if not alternatives:
        raise ValueError("corrupted-label requires at least two classes")
    digest = hashlib.sha256(f"{seed}:{flow_id}:{label}".encode("utf-8")).digest()
    return alternatives[int.from_bytes(digest[:8], "big") % len(alternatives)]


def build_prompt(
    row: Mapping[str, Any],
    dataset: str,
    classes: Sequence[str],
    variant: str = "label-blind",
    seed: int = 0,
    mask_components: Sequence[str] = ("app_summary",),
) -> Tuple[str, Dict[str, Any]]:
    """Build a prompt and return its row-level provenance context."""

    policy = prompt_policy(variant, mask_components)
    summaries = summarize_flow(row)
    if not policy.include_metadata:
        summaries = {name: "WITHHELD FOR LABEL-ONLY CONTROL" for name in METADATA_COMPONENTS}
    else:
        for component in policy.mask_components:
            summaries[component] = "MASKED FOR ABLATION"

    assigned_label = _clean_text(row.get("label"))
    prompt_label: Optional[str] = None
    if policy.include_label:
        if assigned_label not in classes:
            raise ValueError(f"assigned label {assigned_label!r} is not in the class list")
        prompt_label = assigned_label
        if policy.corrupt_label:
            flow_id = _clean_text(row.get("flow_id")) or _clean_text(row.get("_id"))
            prompt_label = corrupt_label(assigned_label, classes, seed, flow_id)

    background = MALWARE_BACKGROUND if dataset == "USTCTFC" else APPLICATION_BACKGROUND
    instructions = [
        "Infer plausible classes from the supplied evidence.",
        "Check whether multiple classes are simultaneously plausible and preserve genuine ambiguity.",
        "Reason internally, then output only the requested probability array.",
    ]
    if policy.include_label and policy.strong_label_prior:
        instructions.append(
            f"Use the assigned dataset label {prompt_label!r} as the primary prior and change it only when evidence is strong."
        )
    elif policy.include_label:
        instructions.append(
            f"The assigned dataset label is {prompt_label!r}. Treat it only as a fallible prior, not verified ground truth."
        )
    if policy.tie_break_to_label:
        instructions.append(
            f"If the strongest classes remain tied, assign the highest probability to {prompt_label!r}."
        )
    if policy.require_dominant_class:
        instructions.append("Exactly one class must receive probability greater than or equal to 0.7.")
    numbered_instructions = "\n".join(
        f"{index}. {instruction}" for index, instruction in enumerate(instructions, start=1)
    )

    prompt = f"""### TASK
APPLICATION CLASSES IN FIXED OUTPUT ORDER: {json.dumps(list(classes), ensure_ascii=False)}

### BACKGROUND
{background}

### FLOW EVIDENCE
1. Flow profile: {summaries['flow_profile']}
2. Transmission pattern: {summaries['transmission_summary']}
3. Application and encryption metadata: {summaries['app_summary']}

### INSTRUCTIONS
{numbered_instructions}

### FINAL OUTPUT
Output only one single-line JSON array of {len(classes)} non-negative probabilities that sum to 1.
The array order must exactly match APPLICATION CLASSES IN FIXED OUTPUT ORDER.
If the evidence is insufficient, express that uncertainty with a broad distribution; never return an all-zero vector.
Before answering, verify that at least one value is positive and that the values sum to 1.
"""
    context = {
        "flow_id": _clean_text(row.get("flow_id")) or _clean_text(row.get("_id")),
        "assigned_label": assigned_label,
        "prompt_label": prompt_label,
        "variant": variant,
        "masked_components": list(policy.mask_components),
    }
    return prompt, context


def hash_json(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def build_messages(
    row: Mapping[str, Any],
    dataset: str,
    classes: Sequence[str],
    variant: str = "label-blind",
    seed: int = 0,
    mask_components: Sequence[str] = ("app_summary",),
) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    prompt, context = build_prompt(row, dataset, classes, variant, seed, mask_components)
    messages = [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": prompt},
    ]
    context["prompt_hash"] = hash_json(messages)
    return messages, context


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_model_snapshot(model_name: str, revision: str) -> Path:
    local_path = Path(model_name).expanduser()
    if local_path.is_dir():
        return local_path.resolve()

    try:
        from huggingface_hub import snapshot_download
    except ImportError as error:
        raise RuntimeError(
            "huggingface_hub is required to fingerprint a remote model snapshot"
        ) from error
    return Path(snapshot_download(repo_id=model_name, revision=revision)).resolve()


def _manifest_hash(root: Path, paths: Sequence[Path]) -> Tuple[str, Dict[str, str]]:
    manifest = {
        str(path.relative_to(root)): file_sha256(path)
        for path in sorted(set(paths), key=lambda item: str(item.relative_to(root)))
    }
    return hash_json(manifest), manifest


def _is_tokenizer_or_processor_file(path: Path) -> bool:
    name = path.name.lower()
    prefixes = (
        "tokenizer",
        "vocab",
        "merges",
        "added_tokens",
        "special_tokens",
        "chat_template",
        "processor",
        "preprocessor",
        "video_preprocessor",
        "sentencepiece",
        "spiece",
    )
    return name.startswith(prefixes) or path.suffix.lower() in {".model", ".tiktoken"}


def build_model_artifact_identity(model_name: str, revision: str) -> Dict[str, Any]:
    """Hash model weights, configuration, and tokenizer/processor content."""

    root = _resolve_model_snapshot(model_name, revision)
    files = [
        path
        for path in root.rglob("*")
        if path.is_file() and ".git" not in path.relative_to(root).parts
    ]

    index_files = [
        path
        for path in files
        if path.name in {"model.safetensors.index.json", "pytorch_model.bin.index.json"}
    ]
    weight_files: set[Path] = set(index_files)
    for index_path in index_files:
        with index_path.open(encoding="utf-8") as source:
            index = json.load(source)
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict):
            raise ValueError(f"model weight index has no weight_map: {index_path}")
        for relative_name in set(weight_map.values()):
            shard_path = root / str(relative_name)
            if not shard_path.is_file():
                raise FileNotFoundError(f"model weight shard is missing: {shard_path}")
            weight_files.add(shard_path)
    if not index_files:
        weight_suffixes = {".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".gguf"}
        weight_files.update(path for path in files if path.suffix.lower() in weight_suffixes)

    tokenizer_files = {path for path in files if _is_tokenizer_or_processor_file(path)}
    configuration_files = {
        path
        for path in files
        if path not in weight_files
        and path not in tokenizer_files
        and (
            path.suffix.lower() == ".py"
            or path.name.lower().endswith("config.json")
            or path.name.lower() in {"config.json", "generation_config.json"}
        )
    }
    if not weight_files:
        raise ValueError(f"no model weight files found in {root}")
    if not configuration_files:
        raise ValueError(f"no model configuration files found in {root}")
    if not tokenizer_files:
        raise ValueError(f"no tokenizer or processor files found in {root}")

    weights_sha256, weights_manifest = _manifest_hash(root, tuple(weight_files))
    config_sha256, config_manifest = _manifest_hash(root, tuple(configuration_files))
    tokenizer_sha256, tokenizer_manifest = _manifest_hash(root, tuple(tokenizer_files))
    artifact_sha256 = hash_json(
        {
            "weights_sha256": weights_sha256,
            "config_sha256": config_sha256,
            "tokenizer_sha256": tokenizer_sha256,
        }
    )
    return {
        "model": model_name,
        "requested_revision": revision,
        "resolved_snapshot": str(root),
        "weights_sha256": weights_sha256,
        "config_sha256": config_sha256,
        "tokenizer_sha256": tokenizer_sha256,
        "artifact_sha256": artifact_sha256,
        "files": {
            "weights": weights_manifest,
            "config": config_manifest,
            "tokenizer_and_processor": tokenizer_manifest,
        },
    }


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON constant is not allowed: {value}")


def parse_probabilities(text: str, classes: Sequence[str]) -> List[float]:
    """Parse one complete JSON probability array without repairing its content."""

    try:
        parsed = json.loads(text, parse_constant=_reject_json_constant)
    except json.JSONDecodeError as error:
        raise ValueError("response must be one complete JSON array") from error
    if not isinstance(parsed, list):
        raise ValueError("response must be a JSON array, not an object or scalar")
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in parsed):
        raise ValueError("probability array entries must be JSON numbers")

    values = np.asarray(parsed, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("probability array must be one-dimensional")
    if values.size != len(classes):
        raise ValueError(f"expected {len(classes)} probabilities, received {values.size}")
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("probabilities must be finite and non-negative")
    total = float(values.sum())
    if not math.isclose(total, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError(f"probabilities must sum to 1 (received {total:.12g})")
    return (values / total).tolist()


# Compatibility for small scripts importing the former helper name.
parse_probs = parse_probabilities


def _softmax(values: Sequence[float], temperature: float) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64) / temperature
    array -= array.max()
    weights = np.exp(array)
    return weights / weights.sum()


def validation_weights(
    agent_ids: Sequence[str],
    validation_scores: Optional[Mapping[str, float]],
    temperature: float,
) -> np.ndarray:
    if not validation_scores:
        return np.full(len(agent_ids), 1.0 / len(agent_ids), dtype=np.float64)
    missing = [agent for agent in agent_ids if agent not in validation_scores]
    if missing:
        raise ValueError(f"agent score file is missing: {', '.join(missing)}")
    return _softmax([float(validation_scores[agent]) for agent in agent_ids], temperature)


def aggregate_probabilities(
    probability_vectors: Sequence[Sequence[float]],
    agent_ids: Sequence[str],
    method: str = "weighted-topj",
    top_j: int = 3,
    dirichlet_gamma: float = 0.1,
    validation_scores: Optional[Mapping[str, float]] = None,
    weight_temperature: float = 1.0,
) -> List[float]:
    """Aggregate voters by a mean or weighted top-J Dirichlet smoothing."""

    probabilities = np.asarray(probability_vectors, dtype=np.float64)
    if probabilities.ndim != 2 or probabilities.shape[0] != len(agent_ids):
        raise ValueError("probability vectors and agent IDs must describe the same voters")
    if np.any(probabilities < 0) or not np.all(np.isfinite(probabilities)):
        raise ValueError("voter probabilities must be finite and non-negative")
    row_sums = probabilities.sum(axis=1, keepdims=True)
    if np.any(row_sums <= 0):
        raise ValueError("each voter must assign positive probability mass")
    probabilities = probabilities / row_sums

    if method == "mean":
        result = probabilities.mean(axis=0)
        return (result / result.sum()).tolist()
    if method != "weighted-topj":
        raise ValueError(f"unknown aggregation method: {method}")
    if top_j <= 0 or dirichlet_gamma < 0 or weight_temperature <= 0:
        raise ValueError("top_j and weight_temperature must be positive; gamma must be non-negative")

    weights = validation_weights(agent_ids, validation_scores, weight_temperature)
    class_count = probabilities.shape[1]
    keep_count = min(top_j, class_count)
    retained = np.zeros_like(probabilities)
    top_indices = np.argpartition(probabilities, -keep_count, axis=1)[:, -keep_count:]
    for voter_index, indices in enumerate(top_indices):
        retained[voter_index, indices] = probabilities[voter_index, indices]
    raw_scores = (retained * weights[:, None]).sum(axis=0)
    smoothed = raw_scores + dirichlet_gamma / class_count
    return (smoothed / smoothed.sum()).tolist()


_MODEL_CACHE: Dict[Tuple[str, str, Optional[int]], Tuple[Any, Any, bool]] = {}


def load_model(
    model_name: str,
    revision: str,
    cuda_device_index: Optional[int] = None,
) -> Tuple[Any, Any, bool]:
    """Lazily load each model once; CPU-only analysis can import this module."""

    cache_key = (model_name, revision, cuda_device_index)
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch

    if cuda_device_index is not None:
        if not torch.cuda.is_available():
            raise RuntimeError("an explicit CUDA model load cannot fall back to CPU")
        if cuda_device_index not in range(torch.cuda.device_count()):
            raise ValueError(f"invalid logical CUDA device index: {cuda_device_index}")

    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoProcessor,
        AutoTokenizer,
        modeling_utils,
    )

    if not getattr(modeling_utils, "ALL_PARALLEL_STYLES", None):
        modeling_utils.ALL_PARALLEL_STYLES = [
            "tp",
            "none",
            "colwise",
            "rowwise",
            "local_colwise",
            "local_rowwise",
            "gather",
        ]
    model_config = AutoConfig.from_pretrained(
        model_name, revision=revision, trust_remote_code=True
    )
    is_multimodal = model_config.model_type == "qwen3_vl"
    interface_class = AutoProcessor if is_multimodal else AutoTokenizer
    interface = interface_class.from_pretrained(
        model_name, revision=revision, trust_remote_code=True
    )
    tokenizer = getattr(interface, "tokenizer", interface)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model_kwargs: Dict[str, Any] = {"revision": revision, "trust_remote_code": True}
    if cuda_device_index is not None:
        model_kwargs.update(
            dtype=torch.float16,
            device_map={"": f"cuda:{cuda_device_index}"},
        )
    elif torch.cuda.is_available():
        model_kwargs.update(dtype=torch.float16, device_map="auto")
    else:
        model_kwargs.update(dtype=torch.float32)
    model_class = AutoModelForImageTextToText if is_multimodal else AutoModelForCausalLM
    model = model_class.from_pretrained(model_name, **model_kwargs)
    model.eval()
    _MODEL_CACHE[cache_key] = interface, model, is_multimodal
    return interface, model, is_multimodal


def release_models() -> None:
    _MODEL_CACHE.clear()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def release_model(
    model_name: str,
    revision: str,
    cuda_device_index: Optional[int] = None,
) -> None:
    _MODEL_CACHE.pop((model_name, revision, cuda_device_index), None)
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def query_batch(
    interface: Any,
    model: Any,
    model_name: str,
    is_multimodal: bool,
    temperature: float,
    messages_batch: Sequence[Sequence[Mapping[str, str]]],
    classes: Sequence[str],
    seed: int,
    max_new_tokens: int,
) -> Tuple[List[List[float]], List[str]]:
    """Generate a fixed batch in one model call."""

    responses = query_batch_raw(
        interface,
        model,
        model_name,
        is_multimodal,
        temperature,
        messages_batch,
        seed,
        max_new_tokens,
    )
    return [parse_probabilities(response, classes) for response in responses], responses


def query_batch_with_failures(
    interface: Any,
    model: Any,
    model_name: str,
    is_multimodal: bool,
    temperature: float,
    messages_batch: Sequence[Sequence[Mapping[str, str]]],
    classes: Sequence[str],
    seed: int,
    max_new_tokens: int,
) -> Tuple[List[Optional[List[float]]], List[str], List[Optional[str]]]:
    """Parse a batch row by row so one malformed answer does not discard it.

    The former all-or-nothing parser regenerated every row individually when
    any response in the batch was malformed.  Besides wasting inference, that
    behavior made large-batch production runs unnecessarily slow.  This helper
    preserves valid rows and returns an error string only for rows that need a
    recorded retry.
    """

    responses = query_batch_raw(
        interface,
        model,
        model_name,
        is_multimodal,
        temperature,
        messages_batch,
        seed,
        max_new_tokens,
    )
    probabilities: List[Optional[List[float]]] = []
    errors: List[Optional[str]] = []
    for response in responses:
        try:
            probabilities.append(parse_probabilities(response, classes))
            errors.append(None)
        except (ValueError, json.JSONDecodeError) as error:
            probabilities.append(None)
            errors.append(str(error))
    return probabilities, responses, errors


def seed_generation_device(seed: int, device: Any) -> None:
    """Seed CPU and exactly the CUDA device that will run generation."""

    import torch

    torch.default_generator.manual_seed(seed)
    if device.type == "cuda":
        if device.index is None:
            raise RuntimeError("generation requires an explicitly indexed CUDA device")
        torch.cuda.default_generators[device.index].manual_seed(seed)


def query_batch_raw(
    interface: Any,
    model: Any,
    model_name: str,
    is_multimodal: bool,
    temperature: float,
    messages_batch: Sequence[Sequence[Mapping[str, str]]],
    seed: int,
    max_new_tokens: int,
) -> List[str]:
    """Generate raw responses without hiding parse failures."""

    import torch

    input_device = next(model.parameters()).device
    seed_generation_device(seed, input_device)
    template_args: Dict[str, Any] = {"add_generation_prompt": True, "tokenize": False}
    if "Qwen3" in model_name:
        template_args["enable_thinking"] = False
    template_messages = []
    for messages in messages_batch:
        if is_multimodal:
            template_messages.append(
                [
                    {
                        "role": message["role"],
                        "content": [{"type": "text", "text": message["content"]}],
                    }
                    for message in messages
                ]
            )
        else:
            template_messages.append(messages)
    rendered = [
        interface.apply_chat_template(messages, **template_args)
        for messages in template_messages
    ]
    encoded = interface(text=rendered, return_tensors="pt", padding=True)
    encoded = {key: value.to(input_device) for key, value in encoded.items()}
    generation_args: Dict[str, Any] = {
        **encoded,
        "max_new_tokens": max_new_tokens,
        "pad_token_id": getattr(interface, "tokenizer", interface).eos_token_id,
        "do_sample": temperature > 0,
    }
    if temperature > 0:
        generation_args["temperature"] = temperature
    generated = model.generate(**generation_args)
    prompt_width = encoded["input_ids"].shape[1]
    responses = interface.batch_decode(generated[:, prompt_width:], skip_special_tokens=True)
    responses = [response.strip() for response in responses]
    return responses


def retry_invalid_batch(
    interface: Any,
    model: Any,
    model_name: str,
    is_multimodal: bool,
    temperature: float,
    voter_seed: int,
    prompts: Sequence[Sequence[Mapping[str, str]]],
    contexts: Sequence[Mapping[str, Any]],
    classes: Sequence[str],
    initial_seed: int,
    max_new_tokens: int,
    failure_path: Path,
    max_attempts: int = MAX_PARSE_RETRIES,
) -> Tuple[List[Optional[List[float]]], List[str], List[Optional[int]], List[int]]:
    """Regenerate a failed batch one row at a time and audit every failure."""

    probabilities: List[Optional[List[float]]] = []
    responses: List[str] = []
    successful_attempts: List[Optional[int]] = []
    final_seeds: List[int] = []
    for row_index, (messages, context) in enumerate(zip(prompts, contexts)):
        last_error: Optional[Exception] = None
        response = ""
        retry_seed = initial_seed
        for attempt in range(1, max_attempts + 1):
            retry_seed = derive_retry_seed(initial_seed, attempt)
            response = query_batch_raw(
                interface,
                model,
                model_name,
                is_multimodal,
                temperature,
                [messages],
                retry_seed,
                max_new_tokens,
            )[0]
            try:
                parsed = parse_probabilities(response, classes)
            except (ValueError, json.JSONDecodeError) as error:
                last_error = error
                append_jsonl(
                    failure_path,
                    {
                        **context,
                        "model": model_name,
                        "temperature": temperature,
                        "voter_seed": voter_seed,
                        "attempt": attempt,
                        "retry_seed": retry_seed,
                        "parser_status": "failure",
                        "parse_mode": STRICT_PARSE_MODE,
                        "error": str(error),
                        "raw_response": response,
                        "created_at": datetime.now(timezone.utc).isoformat(),
                    },
                )
                continue
            probabilities.append(parsed)
            responses.append(response)
            successful_attempts.append(attempt)
            final_seeds.append(retry_seed)
            break
        else:
            append_jsonl(
                failure_path,
                {
                    **context,
                    "model": model_name,
                    "temperature": temperature,
                    "voter_seed": voter_seed,
                    "attempt": max_attempts,
                    "retry_seed": retry_seed,
                    "parser_status": "failure",
                    "parse_mode": STRICT_PARSE_MODE,
                    "error": str(last_error),
                    "raw_response": response,
                    "final_invalid": True,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                },
            )
            probabilities.append(None)
            responses.append(response)
            successful_attempts.append(None)
            final_seeds.append(retry_seed)
    return probabilities, responses, successful_attempts, final_seeds


def agent_id(model_name: str, temperature: float, voter_seed: int) -> str:
    return f"{model_name}@temperature={temperature:.8g}@seed={voter_seed}"


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")


def derive_flow_seed(flow_id: str, voter_seed: int, generation_config_hash: str) -> int:
    """Derive a row-order- and batch-size-invariant sampling seed."""

    digest = hashlib.sha256(
        f"{flow_id}:{voter_seed}:{generation_config_hash}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:4], "big")


def derive_retry_seed(initial_seed: int, attempt: int) -> int:
    digest = hashlib.sha256(f"{initial_seed}:retry:{attempt}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def read_flows(path: Path, sample_size: Optional[int], seed: int) -> List[Dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as source:
        flows = list(csv.DictReader(source))
    if sample_size is None or sample_size >= len(flows):
        return flows
    ranked = sorted(
        enumerate(flows),
        key=lambda pair: hashlib.sha256(
            f"{seed}:{pair[1].get('flow_id', pair[0])}".encode("utf-8")
        ).digest(),
    )[:sample_size]
    return [flow for _, flow in sorted(ranked)]


CacheKey = str


def load_query_cache(path: Path) -> Dict[CacheKey, Dict[str, Any]]:
    cache: Dict[CacheKey, Dict[str, Any]] = {}
    if not path.exists():
        return cache
    with path.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("cache_schema_version") != QUERY_CACHE_SCHEMA_VERSION:
                continue
            if record.get("parse_mode") != STRICT_PARSE_MODE:
                continue
            if record.get("parser_status") not in {
                PARSER_STATUS_SUCCESS,
                PARSER_STATUS_FALLBACK,
            }:
                continue
            request = record.get("cache_request")
            generation_identity = record.get("generation_identity")
            key = record.get("cache_request_sha256")
            if not isinstance(request, dict) or not isinstance(generation_identity, dict):
                continue
            if not isinstance(key, str) or hash_json(request) != key:
                continue
            if hash_json(generation_identity) != record.get("cache_identity_sha256"):
                continue
            fallback_used = bool(record.get("fallback_used"))
            if fallback_used != (record.get("parser_status") == PARSER_STATUS_FALLBACK):
                continue
            probabilities = record.get("probabilities")
            if not isinstance(probabilities, list) or not probabilities:
                continue
            try:
                parse_probabilities(
                    json.dumps(probabilities),
                    tuple(str(index) for index in range(len(probabilities))),
                )
            except ValueError:
                continue
            cache[key] = record
    return cache


def append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as target:
        target.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def artifact_metadata(path: Path, record_count: int) -> Dict[str, Any]:
    return {
        "path": str(path),
        "sha256": file_sha256(path),
        "size_bytes": path.stat().st_size,
        "record_count": int(record_count),
    }


def nonempty_line_count(path: Path) -> int:
    with path.open(encoding="utf-8") as source:
        return sum(1 for line in source if line.strip())


def write_probability_csv(
    path: Path,
    flows: Sequence[Mapping[str, str]],
    classes: Sequence[str],
    probabilities: Sequence[Sequence[float]],
) -> None:
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(["flow_id", *classes])
        for flow, row_probabilities in zip(flows, probabilities):
            flow_id = flow.get("flow_id") or flow.get("_id")
            writer.writerow([flow_id, *[f"{value:.10f}" for value in row_probabilities]])


def read_agent_scores(path: Optional[Path]) -> Optional[Dict[str, float]]:
    if path is None:
        return None
    with path.open(encoding="utf-8") as source:
        values = json.load(source)
    if not isinstance(values, dict):
        raise ValueError("agent score file must be a JSON object keyed by agent ID")
    return {str(key): float(value) for key, value in values.items()}


def runtime_versions() -> Dict[str, Optional[str]]:
    versions: Dict[str, Optional[str]] = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": None,
        "transformers": None,
    }
    try:
        import torch

        versions["torch"] = torch.__version__
    except ImportError:
        pass
    try:
        import transformers

        versions["transformers"] = transformers.__version__
    except ImportError:
        pass
    return versions


def generation_environment() -> Dict[str, Any]:
    environment: Dict[str, Any] = {"runtime": runtime_versions()}
    try:
        import torch

        cuda = bool(torch.cuda.is_available())
        environment.update(
            {
                "device_type": "cuda" if cuda else "cpu",
                "model_dtype": "float16" if cuda else "float32",
                "device_map": "auto" if cuda else None,
                "cuda_devices": (
                    [
                        torch.cuda.get_device_name(index)
                        for index in range(torch.cuda.device_count())
                    ]
                    if cuda
                    else []
                ),
            }
        )
    except ImportError:
        environment.update(
            {
                "device_type": "unavailable",
                "model_dtype": None,
                "device_map": None,
                "cuda_devices": [],
            }
        )
    return environment


def _artifact_summary(identity: Mapping[str, Any]) -> Dict[str, str]:
    return {
        name: str(identity[name])
        for name in (
            "weights_sha256",
            "config_sha256",
            "tokenizer_sha256",
            "artifact_sha256",
        )
    }


def _generation_config(
    experiment: PreparedExperiment,
    model_name: str,
    temperature: float,
) -> Dict[str, Any]:
    config = experiment.config
    artifact = experiment.model_artifacts[(model_name, config.model_revision)]
    return {
        "dataset": config.dataset,
        "classes": list(experiment.classes),
        "variant": config.variant,
        "prompt_policy": asdict(prompt_policy(config.variant, config.mask_components)),
        "mask_components": list(config.mask_components),
        "prompt_builder_seed": config.seed,
        "model": model_name,
        "model_revision": config.model_revision,
        "model_artifact": _artifact_summary(artifact),
        "temperature": float(temperature),
        "max_new_tokens": int(config.max_new_tokens),
        "sampling": {
            "do_sample": temperature > 0,
            "enable_thinking": False if "Qwen3" in model_name else None,
            "padding_side": "left",
        },
        "parse_mode": STRICT_PARSE_MODE,
        "max_parse_retries": MAX_PARSE_RETRIES,
        "fallback_policy": FALLBACK_POLICY,
        "source_sha256": experiment.source_sha256,
        "environment": experiment.generation_environment,
    }


def _flow_cache_request(
    experiment: PreparedExperiment,
    context: Mapping[str, Any],
    model_name: str,
    temperature: float,
    voter_seed: int,
) -> Tuple[CacheKey, Dict[str, Any], int, str]:
    generation_config = _generation_config(experiment, model_name, temperature)
    generation_config_hash = hash_json(generation_config)
    flow_seed = derive_flow_seed(
        str(context["flow_id"]), int(voter_seed), generation_config_hash
    )
    request = {
        "cache_schema_version": QUERY_CACHE_SCHEMA_VERSION,
        "flow_id": str(context["flow_id"]),
        "prompt_hash": str(context["prompt_hash"]),
        "voter_seed": int(voter_seed),
        "derived_flow_seed": flow_seed,
        "generation_config_hash": generation_config_hash,
    }
    return hash_json(request), request, flow_seed, generation_config_hash


def _generation_identity(
    request_hash: str,
    generation_config_hash: str,
    flow_seed: int,
    used_seed: int,
    attempt: Optional[int],
    fallback_used: bool,
) -> Dict[str, Any]:
    return {
        "cache_request_sha256": request_hash,
        "generation_config_hash": generation_config_hash,
        "derived_flow_seed": flow_seed,
        "used_seed": used_seed,
        "attempt": attempt,
        "query_mode": (
            "uniform-fallback"
            if fallback_used
            else "single-flow-initial" if attempt == 0 else "single-flow-retry"
        ),
        "fallback_policy": FALLBACK_POLICY if fallback_used else None,
    }


def prepare_experiment(
    config: ExperimentConfig,
    model_artifacts: Optional[Dict[Tuple[str, str], Dict[str, Any]]] = None,
    source_sha256: Optional[str] = None,
    environment: Optional[Dict[str, Any]] = None,
) -> PreparedExperiment:
    classes = DATASET_CLASSES[config.dataset]
    if model_artifacts is None:
        model_artifacts = {
            (model_name, config.model_revision): build_model_artifact_identity(
                model_name, config.model_revision
            )
            for model_name in config.models
        }
    config.output_dir.mkdir(parents=True, exist_ok=True)
    (config.output_dir / "voters").mkdir(exist_ok=True)
    raw_path = config.output_dir / "raw_outputs.jsonl"
    flows = read_flows(config.input_csv, config.sample_size, config.seed)
    if not flows:
        raise ValueError("input CSV contains no flows")
    flow_ids = [str(flow.get("flow_id") or flow.get("_id") or "") for flow in flows]
    if any(not flow_id for flow_id in flow_ids):
        raise ValueError("every input row must have a non-empty flow_id or _id")
    if len(set(flow_ids)) != len(flow_ids):
        raise ValueError("flow identifiers must be unique")
    prompts = [
        build_messages(
            flow,
            config.dataset,
            classes,
            config.variant,
            config.seed,
            config.mask_components,
        )
        for flow in flows
    ]

    context_path = config.output_dir / "flow_context.csv"
    with context_path.open("w", newline="", encoding="utf-8") as target:
        fields = (
            "flow_id",
            "assigned_label",
            "prompt_label",
            "variant",
            "masked_components",
            "prompt_hash",
        )
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        for _, context in prompts:
            context_row = dict(context)
            context_row["masked_components"] = ",".join(context_row["masked_components"])
            writer.writerow(context_row)

    cache = load_query_cache(raw_path) if config.resume else {}
    if not config.resume and raw_path.exists():
        raw_path.unlink()
    return PreparedExperiment(
        config=config,
        classes=classes,
        flows=flows,
        prompts=prompts,
        raw_path=raw_path,
        cache=cache,
        model_artifacts=model_artifacts,
        source_sha256=source_sha256 or file_sha256(Path(__file__)),
        generation_environment=environment or generation_environment(),
        agent_ids=[],
        outputs={},
    )


def generate_model_outputs(
    experiment: PreparedExperiment,
    model_name: str,
    interface: Any,
    model: Any,
    is_multimodal: bool,
) -> None:
    config = experiment.config
    artifact = experiment.model_artifacts[(model_name, config.model_revision)]
    for temperature, voter_seed in zip(config.temperatures, config.voter_seeds):
        current_agent = agent_id(model_name, temperature, voter_seed)
        experiment.agent_ids.append(current_agent)
        voter_rows: List[Optional[List[float]]] = [None] * len(experiment.flows)
        for start in range(0, len(experiment.flows), config.batch_size):
            stop = min(start + config.batch_size, len(experiment.flows))
            for row_index in range(start, stop):
                messages, context = experiment.prompts[row_index]
                key, request, flow_seed, generation_config_hash = _flow_cache_request(
                    experiment, context, model_name, temperature, voter_seed
                )
                if key not in experiment.cache:
                    generated_probabilities, generated_responses, parse_errors = (
                        query_batch_with_failures(
                            interface,
                            model,
                            model_name,
                            is_multimodal,
                            temperature,
                            [messages],
                            experiment.classes,
                            flow_seed,
                            config.max_new_tokens,
                        )
                    )
                    probabilities = generated_probabilities[0]
                    response = generated_responses[0]
                    parse_error = parse_errors[0]
                    attempt: Optional[int] = 0
                    used_seed = flow_seed
                    if parse_error is not None:
                        append_jsonl(
                            config.output_dir / "parse_failures.jsonl",
                            {
                                **context,
                                "scope": "initial_single_flow",
                                "model": model_name,
                                "temperature": temperature,
                                "voter_seed": voter_seed,
                                "derived_flow_seed": flow_seed,
                                "parser_status": "failure",
                                "parse_mode": STRICT_PARSE_MODE,
                                "error": parse_error,
                                "raw_response": response,
                                "created_at": datetime.now(timezone.utc).isoformat(),
                            },
                        )
                        (
                            retry_probabilities,
                            retry_responses,
                            retry_attempts,
                            retry_seeds,
                        ) = retry_invalid_batch(
                            interface,
                            model,
                            model_name,
                            is_multimodal,
                            temperature,
                            voter_seed,
                            [messages],
                            [context],
                            experiment.classes,
                            flow_seed,
                            config.max_new_tokens,
                            config.output_dir / "parse_failures.jsonl",
                        )
                        probabilities = retry_probabilities[0]
                        response = retry_responses[0]
                        attempt = retry_attempts[0]
                        used_seed = retry_seeds[0]

                    fallback_used = probabilities is None
                    if fallback_used:
                        probabilities = [1.0 / len(experiment.classes)] * len(
                            experiment.classes
                        )
                        parser_status = PARSER_STATUS_FALLBACK
                        fallback_reason = (
                            f"strict_parse_failed_after_{MAX_PARSE_RETRIES + 1}_attempts"
                        )
                    else:
                        parser_status = PARSER_STATUS_SUCCESS
                        fallback_reason = None
                    generation_identity = _generation_identity(
                        key,
                        generation_config_hash,
                        flow_seed,
                        used_seed,
                        attempt,
                        fallback_used,
                    )
                    record = {
                        **context,
                        "cache_schema_version": QUERY_CACHE_SCHEMA_VERSION,
                        "cache_request": request,
                        "cache_request_sha256": key,
                        "generation_identity": generation_identity,
                        "cache_identity_sha256": hash_json(generation_identity),
                        "model": model_name,
                        "model_revision": config.model_revision,
                        **_artifact_summary(artifact),
                        "temperature": temperature,
                        "voter_seed": voter_seed,
                        "max_new_tokens": config.max_new_tokens,
                        "derived_flow_seed": flow_seed,
                        "used_seed": used_seed,
                        "parser_status": parser_status,
                        "parse_mode": STRICT_PARSE_MODE,
                        "fallback_used": fallback_used,
                        "fallback_reason": fallback_reason,
                        "probabilities": probabilities,
                        "raw_response": response,
                        "created_at": datetime.now(timezone.utc).isoformat(),
                    }
                    append_jsonl(experiment.raw_path, record)
                    experiment.cache[key] = record
                voter_rows[row_index] = [
                    float(value) for value in experiment.cache[key]["probabilities"]
                ]
            print(
                f"[{config.variant} | {current_agent}] "
                f"flows {start + 1}-{stop}/{len(experiment.flows)}"
            )
        if any(row is None for row in voter_rows):
            raise RuntimeError("SPG voter output is not total over the selected flows")
        experiment.outputs[current_agent] = voter_rows
        write_probability_csv(
            config.output_dir / "voters" / f"{safe_name(current_agent)}.csv",
            experiment.flows,
            experiment.classes,
            [row for row in voter_rows if row is not None],
        )


def experiment_needs_model(experiment: PreparedExperiment, model_name: str) -> bool:
    config = experiment.config
    for temperature, voter_seed in zip(config.temperatures, config.voter_seeds):
        for _, context in experiment.prompts:
            key, _, _, _ = _flow_cache_request(
                experiment, context, model_name, temperature, voter_seed
            )
            if key not in experiment.cache:
                return True
    return False


def finalize_experiment(experiment: PreparedExperiment) -> None:
    config = experiment.config
    classes = experiment.classes
    flows = experiment.flows
    prompts = experiment.prompts
    all_agent_ids = experiment.agent_ids
    outputs = experiment.outputs
    raw_path = experiment.raw_path
    context_path = config.output_dir / "flow_context.csv"

    validation_scores = read_agent_scores(config.agent_scores)
    agent_specs = []
    for model_name in config.models:
        for temperature, voter_seed in zip(config.temperatures, config.voter_seeds):
            current_agent = agent_id(model_name, temperature, voter_seed)
            agent_specs.append((current_agent, model_name, temperature, voter_seed))
    if [spec[0] for spec in agent_specs] != all_agent_ids:
        raise RuntimeError("SPG agent order changed between generation and aggregation")

    records_by_flow: List[Dict[str, Dict[str, Any]]] = []
    for _, context in prompts:
        flow_records = {}
        for current_agent, model_name, temperature, voter_seed in agent_specs:
            key = _flow_cache_request(
                experiment,
                context,
                model_name,
                temperature,
                voter_seed,
            )[0]
            flow_records[current_agent] = experiment.cache[key]
        records_by_flow.append(flow_records)

    aggregate_rows = []
    fallback_counts_by_flow: List[int] = []
    for row_index, flow_records in enumerate(records_by_flow):
        valid_agents = [
            agent for agent in all_agent_ids if not flow_records[agent].get("fallback_used")
        ]
        fallback_counts_by_flow.append(len(all_agent_ids) - len(valid_agents))
        if valid_agents:
            valid_probabilities = [outputs[agent][row_index] for agent in valid_agents]
            if any(probabilities is None for probabilities in valid_probabilities):
                raise RuntimeError("SPG aggregation found a missing strict-valid voter")
            aggregate_rows.append(
                aggregate_probabilities(
                    [
                        probabilities
                        for probabilities in valid_probabilities
                        if probabilities is not None
                    ],
                    valid_agents,
                    method=config.aggregation,
                    top_j=config.top_j,
                    dirichlet_gamma=config.dirichlet_gamma,
                    validation_scores=validation_scores,
                    weight_temperature=config.weight_temperature,
                )
            )
        else:
            aggregate_rows.append([1.0 / len(classes)] * len(classes))
    output_path = config.output_dir / "soft_labels.csv"
    write_probability_csv(output_path, flows, classes, aggregate_rows)

    fallback_by_agent = {
        agent: sum(
            bool(flow_records[agent].get("fallback_used"))
            for flow_records in records_by_flow
        )
        for agent in all_agent_ids
    }
    fallback_count = sum(fallback_by_agent.values())
    voter_output_count = len(flows) * len(all_agent_ids)
    flow_status_path = config.output_dir / "flow_status.csv"
    with flow_status_path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(
            target,
            fieldnames=(
                "flow_id",
                "valid_voter_count",
                "fallback_voter_count",
                "aggregation_valid_voter_count",
                "all_voters_failed",
                "aggregate_fallback_used",
            ),
        )
        writer.writeheader()
        for flow, flow_fallback_count in zip(flows, fallback_counts_by_flow):
            valid_voter_count = len(all_agent_ids) - flow_fallback_count
            all_voters_failed = valid_voter_count == 0
            writer.writerow(
                {
                    "flow_id": flow.get("flow_id") or flow.get("_id"),
                    "valid_voter_count": valid_voter_count,
                    "fallback_voter_count": flow_fallback_count,
                    "aggregation_valid_voter_count": valid_voter_count,
                    "all_voters_failed": str(all_voters_failed).lower(),
                    "aggregate_fallback_used": str(all_voters_failed).lower(),
                }
            )
    fallback_flow_count = sum(count > 0 for count in fallback_counts_by_flow)
    all_fallback_flow_count = sum(
        count == len(all_agent_ids) for count in fallback_counts_by_flow
    )

    weights = validation_weights(all_agent_ids, validation_scores, config.weight_temperature)
    policy = asdict(prompt_policy(config.variant, config.mask_components))
    serializable_config = {
        **asdict(config),
        "input_csv": str(config.input_csv),
        "output_dir": str(config.output_dir),
        "agent_scores": str(config.agent_scores) if config.agent_scores else None,
    }
    provenance = {
        "schema_version": 2,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config": serializable_config,
        "classes": list(classes),
        "prompt_policy": policy,
        "prompt_policy_hash": hash_json(
            {
                "system_message": SYSTEM_MESSAGE,
                "policy": policy,
                "background": (
                    MALWARE_BACKGROUND
                    if config.dataset == "USTCTFC"
                    else APPLICATION_BACKGROUND
                ),
            }
        ),
        "selected_flow_ids_hash": hash_json([context["flow_id"] for _, context in prompts]),
        "input_sha256": file_sha256(config.input_csv),
        "source_sha256": experiment.source_sha256,
        "agent_score_sha256": file_sha256(config.agent_scores) if config.agent_scores else None,
        "model_artifacts": [
            experiment.model_artifacts[(model_name, config.model_revision)]
            for model_name in config.models
        ],
        "generation_environment": experiment.generation_environment,
        "parse_mode": STRICT_PARSE_MODE,
        "max_parse_retries": MAX_PARSE_RETRIES,
        "fallback_policy": FALLBACK_POLICY,
        "fallback_count": fallback_count,
        "voter_output_count": voter_output_count,
        "fallback_rate": fallback_count / voter_output_count if voter_output_count else 0.0,
        "fallback_count_by_agent": fallback_by_agent,
        "fallback_flow_count": fallback_flow_count,
        "fallback_flow_rate": fallback_flow_count / len(flows) if flows else 0.0,
        "all_fallback_flow_count": all_fallback_flow_count,
        "aggregate_fallback_flow_count": all_fallback_flow_count,
        "valid_voter_count": voter_output_count - fallback_count,
        "complete_voter_matrix": True,
        "aggregation_uses_strict_valid_voters_only": True,
        "voter_set": all_agent_ids,
        "agent_weights": dict(zip(all_agent_ids, weights.tolist())),
        "requested_flow_count": len(flows),
        "output_flow_count": len(flows),
        "excluded_flow_ids": [],
        "aggregation_definition": (
            "weighted top-J probability mass over strict-valid voters followed by "
            "symmetric Dirichlet smoothing; uniform aggregate only when every voter fell back"
            if config.aggregation == "weighted-topj"
            else (
                "arithmetic mean over strict-valid voters; uniform aggregate only "
                "when every voter fell back"
            )
        ),
        "runtime": runtime_versions(),
        "artifacts": {
            "aggregate": artifact_metadata(output_path, len(flows)),
            "raw_outputs": artifact_metadata(
                raw_path,
                nonempty_line_count(raw_path),
            ),
            "current_cache_record_count": voter_output_count,
            "flow_context": artifact_metadata(context_path, len(flows)),
            "flow_status": artifact_metadata(flow_status_path, len(flows)),
            "voters": {
                agent: artifact_metadata(
                    config.output_dir / "voters" / f"{safe_name(agent)}.csv",
                    len(flows),
                )
                for agent in all_agent_ids
            },
        },
    }
    with (config.output_dir / "provenance.json").open("w", encoding="utf-8") as target:
        json.dump(provenance, target, ensure_ascii=False, indent=2, sort_keys=True)
    print(f"Saved {config.variant} aggregate to {output_path}")


def run_experiments(configs: Sequence[ExperimentConfig]) -> None:
    """Load each model once, then generate every requested prompt variant."""

    model_specs: List[Tuple[str, str]] = []
    for config in configs:
        for model_name in config.models:
            spec = (model_name, config.model_revision)
            if spec not in model_specs:
                model_specs.append(spec)
    model_artifacts = {
        spec: build_model_artifact_identity(*spec)
        for spec in model_specs
    }
    source_sha256 = file_sha256(Path(__file__))
    environment = generation_environment()
    experiments = [
        prepare_experiment(
            config,
            model_artifacts=model_artifacts,
            source_sha256=source_sha256,
            environment=environment,
        )
        for config in configs
    ]
    try:
        for model_name, revision in model_specs:
            matching = [
                experiment
                for experiment in experiments
                if model_name in experiment.config.models
                and revision == experiment.config.model_revision
            ]
            requires_inference = any(
                experiment_needs_model(experiment, model_name) for experiment in matching
            )
            if requires_inference:
                interface, model, is_multimodal = load_model(model_name, revision)
            else:
                interface, model, is_multimodal = None, None, False
            for experiment in matching:
                generate_model_outputs(
                    experiment,
                    model_name,
                    interface,
                    model,
                    is_multimodal,
                )
            if requires_inference:
                release_model(model_name, revision)
        for experiment in experiments:
            finalize_experiment(experiment)
    finally:
        release_models()


def run_experiment(config: ExperimentConfig) -> None:
    run_experiments([config])


def _parse_mask_components(value: str) -> Tuple[str, ...]:
    components = tuple(component.strip() for component in value.split(",") if component.strip())
    invalid = [component for component in components if component not in METADATA_COMPONENTS]
    if invalid:
        raise argparse.ArgumentTypeError(
            f"unknown metadata components: {', '.join(invalid)}; choose from {', '.join(METADATA_COMPONENTS)}"
        )
    return components


def build_configs(argv: Optional[Sequence[str]] = None) -> List[ExperimentConfig]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=sorted(DATASET_CLASSES), default="ISCXVPN")
    parser.add_argument("--input-csv", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--variants", nargs="+", choices=PROMPT_VARIANTS, default=["label-blind"])
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--temperatures", nargs="+", type=float, default=list(DEFAULT_TEMPERATURES))
    parser.add_argument("--voter-seeds", nargs="+", type=int, default=list(DEFAULT_VOTER_SEEDS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model-revision", default="main")
    parser.add_argument("--aggregation", choices=("mean", "weighted-topj"), default="weighted-topj")
    parser.add_argument("--top-j", type=int, default=3)
    parser.add_argument("--dirichlet-gamma", type=float, default=0.1)
    parser.add_argument("--weight-temperature", type=float, default=1.0)
    parser.add_argument("--agent-scores", type=Path)
    parser.add_argument(
        "--mask-components",
        type=_parse_mask_components,
        default=("app_summary",),
        help="comma-separated evidence blocks for metadata-masking",
    )
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--sample-size", type=int)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--no-resume", action="store_false", dest="resume")
    args = parser.parse_args(argv)

    input_csv = args.input_csv or Path("data") / args.dataset / "1000" / "train.csv"
    output_root = args.output_dir or Path("runs") / "spg" / args.dataset
    base = ExperimentConfig(
        dataset=args.dataset,
        input_csv=input_csv,
        output_dir=output_root,
        models=tuple(args.models),
        temperatures=tuple(args.temperatures),
        voter_seeds=tuple(args.voter_seeds),
        seed=args.seed,
        model_revision=args.model_revision,
        aggregation=args.aggregation,
        top_j=args.top_j,
        dirichlet_gamma=args.dirichlet_gamma,
        weight_temperature=args.weight_temperature,
        agent_scores=args.agent_scores,
        mask_components=tuple(args.mask_components),
        max_new_tokens=args.max_new_tokens,
        sample_size=args.sample_size,
        batch_size=args.batch_size,
        resume=args.resume,
    )
    configs = [replace(base, variant=variant, output_dir=output_root / variant) for variant in args.variants]
    for config in configs:
        validate_config(config)
    return configs


def validate_config(config: ExperimentConfig) -> None:
    if not config.models:
        raise ValueError("at least one model is required")
    if len(config.temperatures) != len(config.voter_seeds):
        raise ValueError("temperatures and voter_seeds must have the same length")
    if not config.temperatures or any(temperature <= 0 for temperature in config.temperatures):
        raise ValueError("temperatures must be positive")
    if config.top_j <= 0 or config.weight_temperature <= 0:
        raise ValueError("top_j and weight_temperature must be positive")
    if config.dirichlet_gamma < 0:
        raise ValueError("dirichlet_gamma must be non-negative")
    if config.sample_size is not None and config.sample_size <= 0:
        raise ValueError("sample_size must be positive")
    if config.batch_size <= 0:
        raise ValueError("batch_size must be positive")


def main(argv: Optional[Sequence[str]] = None) -> None:
    configs = build_configs(argv)
    run_experiments(configs)


if __name__ == "__main__":
    main()
