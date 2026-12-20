"""Verified December 2026 edge hardware profiles, 2026 sparse/dense model presets,
and quantization specifications.

All figures are drawn from dated public specifications and match the interactive
Edge vs. Cloud AI Estimator (https://www.lawrencesu.com/tools/edge-estimator.html)
and Field Notes essays (https://www.lawrencesu.com/writing/).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ArchitectureKind = Literal["dense", "ple", "moe", "moe+ple"]
QuantizationName = Literal["FP16", "INT8", "INT4", "MIXED_Q3"]


@dataclass(frozen=True)
class HardwareProfile:
    """Edge target hardware specification including Dec 2026 list pricing."""

    id: str
    name: str
    category: str
    total_ram_gb: float
    usable_ram_gb: float
    bandwidth_gbs: float
    bw_efficiency: float
    tdp_w: int
    bom_usd: float
    pre_july_2026_bom_usd: float | None = None
    note: str = ""

    @property
    def effective_bandwidth_gbs(self) -> float:
        return self.bandwidth_gbs * self.bw_efficiency

    @property
    def repricing_pct(self) -> float | None:
        if self.pre_july_2026_bom_usd is None or self.pre_july_2026_bom_usd <= 0:
            return None
        return ((self.bom_usd - self.pre_july_2026_bom_usd) / self.pre_july_2026_bom_usd) * 100.0


@dataclass(frozen=True)
class ModelSpec:
    """Parameter breakdown for dense, Per-Layer Embedding (PLE), and MoE models.

    Parameter conservation invariant:
        total_params_b == dense_params_b + moe_expert_b + ple_params_b
    """

    id: str
    name: str
    architecture: ArchitectureKind
    active_params_b: float
    dense_params_b: float
    moe_expert_b: float
    ple_params_b: float
    default_offload_ple: bool = True
    default_resident_moe_fraction: float = 1.0
    kv_gqa_factor: float = 1.0
    sparsity_summary: str = ""
    note: str = ""

    @property
    def total_params_b(self) -> float:
        return round(self.dense_params_b + self.moe_expert_b + self.ple_params_b, 4)

    @property
    def total_to_active_ratio(self) -> float:
        return self.total_params_b / self.active_params_b

    @property
    def is_sparse(self) -> bool:
        return self.architecture != "dense"

    @property
    def kv_basis_params_b(self) -> float:
        """Parameter scale driving KV-cache size (excludes PLE lookup tables)."""
        return self.dense_params_b + self.moe_expert_b


@dataclass(frozen=True)
class QuantizationSpec:
    """Storage density and KV-cache scaling per quantization scheme."""

    id: QuantizationName
    label: str
    uniform_bytes_per_param: float
    spine_bytes_per_param: float
    sparse_bytes_per_param: float
    kv_scale: float
    is_mixed: bool = False
    note: str = ""


QUANTIZATION_PRESETS: dict[str, QuantizationSpec] = {
    "FP16": QuantizationSpec(
        id="FP16",
        label="FP16 / BF16 (16-bit)",
        uniform_bytes_per_param=2.00,
        spine_bytes_per_param=2.00,
        sparse_bytes_per_param=2.00,
        kv_scale=1.00,
        is_mixed=False,
        note="Full half-precision baseline; rarely fits mobile/edge RAM above ~3B.",
    ),
    "INT8": QuantizationSpec(
        id="INT8",
        label="INT8 (8-bit + scale overhead)",
        uniform_bytes_per_param=1.05,
        spine_bytes_per_param=1.05,
        sparse_bytes_per_param=1.05,
        kv_scale=0.80,
        is_mixed=False,
        note="Near-lossless weight compression (~1.05 B/param including group scales).",
    ),
    "INT4": QuantizationSpec(
        id="INT4",
        label="INT4 (4-bit + scale overhead)",
        uniform_bytes_per_param=0.55,
        spine_bytes_per_param=0.55,
        sparse_bytes_per_param=0.55,
        kv_scale=0.65,
        is_mixed=False,
        note="Standard edge deployment quant (~0.55 B/param); ~3.6x RAM reduction vs FP16.",
    ),
    "MIXED_Q3": QuantizationSpec(
        id="MIXED_Q3",
        label="MIXED_Q3 (8-bit <4% spine + ~3.4-bit sparse)",
        uniform_bytes_per_param=0.45,
        spine_bytes_per_param=1.05,
        sparse_bytes_per_param=0.425,
        kv_scale=0.65,
        is_mixed=True,
        note=(
            "Protects the always-active dense spine (<4% of sparse weights: attention, "
            "routers, shared experts) at 8-bit while compressing routed MoE experts and "
            "PLE tables to ~3.4 bits (0.425 B/param), cutting MoE RAM ~16-18% vs uniform INT4."
        ),
    ),
}


HARDWARE_CATALOG: dict[str, HardwareProfile] = {
    "wearable-4g": HardwareProfile(
        id="wearable-4g",
        name="Smart Glasses / Wearable NPU (4 GB)",
        category="wearable",
        total_ram_gb=4.0,
        usable_ram_gb=2.2,
        bandwidth_gbs=25.0,
        bw_efficiency=0.55,
        tdp_w=2,
        bom_usd=18.0,
        pre_july_2026_bom_usd=None,
        note="Strict 1-2W sustained thermal ceiling; favor <=2B INT4, PLE E2B, or wake-word + cloud escalation.",
    ),
    "phone-12g": HardwareProfile(
        id="phone-12g",
        name="Flagship Smartphone NPU (12 GB, BYOD)",
        category="mobile",
        total_ram_gb=12.0,
        usable_ram_gb=5.5,
        bandwidth_gbs=68.0,
        bw_efficiency=0.62,
        tdp_w=5,
        bom_usd=0.0,
        pre_july_2026_bom_usd=None,
        note="OS memory jetsam caps ML apps well below physical RAM; $0 incremental BOM on user-owned phones.",
    ),
    "orin-nano-super": HardwareProfile(
        id="orin-nano-super",
        name="NVIDIA Jetson Orin Nano Super (8 GB)",
        category="jetson",
        total_ram_gb=8.0,
        usable_ram_gb=6.2,
        bandwidth_gbs=102.0,
        bw_efficiency=0.65,
        tdp_w=25,
        bom_usd=399.0,
        pre_july_2026_bom_usd=249.0,
        note="Repriced from $249 to $399 (+60%) in July 2026; fits compact AMRs and smart cameras up to ~7B INT4.",
    ),
    "orin-nx-16g": HardwareProfile(
        id="orin-nx-16g",
        name="NVIDIA Jetson Orin NX (16 GB)",
        category="jetson",
        total_ram_gb=16.0,
        usable_ram_gb=13.0,
        bandwidth_gbs=102.0,
        bw_efficiency=0.68,
        tdp_w=25,
        bom_usd=599.0,
        pre_july_2026_bom_usd=None,
        note="Workhorse robotics module; fits 8B-14B INT4 or MIXED_Q3 26B MoE alongside perception workloads.",
    ),
    "agx-orin-32g": HardwareProfile(
        id="agx-orin-32g",
        name="NVIDIA Jetson AGX Orin (32 GB)",
        category="jetson",
        total_ram_gb=32.0,
        usable_ram_gb=26.5,
        bandwidth_gbs=204.0,
        bw_efficiency=0.70,
        tdp_w=40,
        bom_usd=1799.0,
        pre_july_2026_bom_usd=899.0,
        note="1KU+ list repriced from $899 to $1,799 (+100%) in July 2026; stepping to 64 GB now costs +$1,200/unit.",
    ),
    "agx-orin-64g": HardwareProfile(
        id="agx-orin-64g",
        name="NVIDIA Jetson AGX Orin (64 GB)",
        category="jetson",
        total_ram_gb=64.0,
        usable_ram_gb=54.0,
        bandwidth_gbs=204.0,
        bw_efficiency=0.70,
        tdp_w=45,
        bom_usd=2999.0,
        pre_july_2026_bom_usd=1599.0,
        note="1KU+ list repriced from $1,599 to $2,999 (+88%) in July 2026; supports 32B-70B INT4 or multi-model stacks.",
    ),
    "agx-thor-128g": HardwareProfile(
        id="agx-thor-128g",
        name="NVIDIA Jetson AGX Thor Dev Kit (128 GB)",
        category="jetson",
        total_ram_gb=128.0,
        usable_ram_gb=112.0,
        bandwidth_gbs=273.0,
        bw_efficiency=0.72,
        tdp_w=130,
        bom_usd=5499.0,
        pre_july_2026_bom_usd=3499.0,
        note="Repriced from $3,499 to $5,499 (+57%) in July 2026; 128 GB soldered LPDDR5X for humanoid/VLA fleets.",
    ),
    "laptop-32g": HardwareProfile(
        id="laptop-32g",
        name="AI Laptop Unified Memory (32 GB, BYOD)",
        category="laptop",
        total_ram_gb=32.0,
        usable_ram_gb=22.0,
        bandwidth_gbs=200.0,
        bw_efficiency=0.72,
        tdp_w=28,
        bom_usd=0.0,
        pre_july_2026_bom_usd=None,
        note="Fast local coding/agent throughput on user-owned unified memory with $0 incremental BOM.",
    ),
}


MODEL_CATALOG: dict[str, ModelSpec] = {
    "gemma4-e2b": ModelSpec(
        id="gemma4-e2b",
        name="Gemma 4 E2B",
        architecture="ple",
        active_params_b=2.3,
        dense_params_b=2.3,
        moe_expert_b=0.0,
        ple_params_b=2.8,
        default_offload_ple=True,
        default_resident_moe_fraction=1.0,
        kv_gqa_factor=1.0,
        sparsity_summary="Per-Layer Embeddings (2.3B active / 5.1B stored)",
        note="Mmap'd PLE tables keep resident RAM near ~1.1-1.3 GB while on-disk binary sits around ~2.3-2.8 GB.",
    ),
    "gemma4-e4b": ModelSpec(
        id="gemma4-e4b",
        name="Gemma 4 E4B",
        architecture="ple",
        active_params_b=4.5,
        dense_params_b=4.5,
        moe_expert_b=0.0,
        ple_params_b=3.5,
        default_offload_ple=True,
        default_resident_moe_fraction=1.0,
        kv_gqa_factor=1.0,
        sparsity_summary="Per-Layer Embeddings (4.5B active / 8.0B stored)",
        note="Mixed mobile quants with memory-mapped PLE tables; fits flagship phones and Jetson Orin Nano Super.",
    ),
    "gemma4-26b-a4b": ModelSpec(
        id="gemma4-26b-a4b",
        name="Gemma 4 26B-A4B",
        architecture="moe",
        active_params_b=3.8,
        dense_params_b=1.0,
        moe_expert_b=24.2,
        ple_params_b=0.0,
        default_offload_ple=True,
        default_resident_moe_fraction=1.0,
        kv_gqa_factor=0.5,
        sparsity_summary="MoE: 8 of 128 routed + 1 shared (3.8B active / 25.2B stored)",
        note="Long context (128K-256K) squeezes KV cache against ~11-14 GB expert weights on 16 GB devices.",
    ),
    "minicpm-v-35b-a3b": ModelSpec(
        id="minicpm-v-35b-a3b",
        name="MiniCPM-V 4.7 35B-A3B",
        architecture="moe",
        active_params_b=3.5,
        dense_params_b=1.4,
        moe_expert_b=33.8,
        ple_params_b=0.0,
        default_offload_ple=True,
        default_resident_moe_fraction=0.12,
        kv_gqa_factor=0.5,
        sparsity_summary="MoE + Lookahead flash streaming (~3.5B active / 35.2B stored)",
        note="Contiguous flash layout + Lookahead prefetch keeps ~12% hot experts in RAM (~3-4 GB) while storing ~16-19 GB on flash.",
    ),
    "qwen4-35b-a3b": ModelSpec(
        id="qwen4-35b-a3b",
        name="Qwen4-35B-A3B",
        architecture="moe+ple",
        active_params_b=3.8,
        dense_params_b=2.0,
        moe_expert_b=33.5,
        ple_params_b=20.5,
        default_offload_ple=True,
        default_resident_moe_fraction=1.0,
        kv_gqa_factor=0.5,
        sparsity_summary="MoE (35.5B) + N-gram PLE (20.5B) (~3.8B active / 56.0B stored)",
        note="14.7x total-to-active ratio; ~20.5B PLE table stays on SSD while MIXED_Q3 cuts resident GPU/RAM weights ~16% vs INT4.",
    ),
    "dense-3b": ModelSpec(
        id="dense-3b",
        name="Dense 3B LLM",
        architecture="dense",
        active_params_b=3.0,
        dense_params_b=3.0,
        moe_expert_b=0.0,
        ple_params_b=0.0,
        default_offload_ple=False,
        default_resident_moe_fraction=1.0,
        kv_gqa_factor=1.0,
        sparsity_summary="Dense (3.0B active / 3.0B stored)",
        note="Predictable worst-case latency and small OTA footprint for smartphones and compact edge modules.",
    ),
    "dense-8b": ModelSpec(
        id="dense-8b",
        name="Dense 8B LLM",
        architecture="dense",
        active_params_b=8.0,
        dense_params_b=8.0,
        moe_expert_b=0.0,
        ple_params_b=0.0,
        default_offload_ple=False,
        default_resident_moe_fraction=1.0,
        kv_gqa_factor=1.0,
        sparsity_summary="Dense (8.0B active / 8.0B stored)",
        note="Workhorse local reasoning baseline on Jetson Orin NX (16 GB) and 32 GB AI laptops.",
    ),
    "dense-32b": ModelSpec(
        id="dense-32b",
        name="Dense 32B LLM",
        architecture="dense",
        active_params_b=32.0,
        dense_params_b=32.0,
        moe_expert_b=0.0,
        ple_params_b=0.0,
        default_offload_ple=False,
        default_resident_moe_fraction=1.0,
        kv_gqa_factor=1.0,
        sparsity_summary="Dense (32.0B active / 32.0B stored)",
        note="Bandwidth-heavy on edge buses; INT4 vs INT8 decides whether you fit AGX Orin 32 GB or pay +$1,200/unit for 64 GB.",
    ),
}


def get_hardware(hw_id: str) -> HardwareProfile:
    key = hw_id.strip().lower()
    if key not in HARDWARE_CATALOG:
        valid = ", ".join(HARDWARE_CATALOG.keys())
        raise KeyError(f"Unknown hardware profile '{hw_id}'. Valid profiles: {valid}")
    return HARDWARE_CATALOG[key]


def get_model(model_id: str) -> ModelSpec:
    key = model_id.strip().lower()
    if key not in MODEL_CATALOG:
        valid = ", ".join(MODEL_CATALOG.keys())
        raise KeyError(f"Unknown model preset '{model_id}'. Valid presets: {valid}")
    return MODEL_CATALOG[key]


def get_quantization(quant_id: str) -> QuantizationSpec:
    key = quant_id.strip().upper().replace("-", "_")
    if key not in QUANTIZATION_PRESETS:
        valid = ", ".join(QUANTIZATION_PRESETS.keys())
        raise KeyError(f"Unknown quantization '{quant_id}'. Valid schemes: {valid}")
    return QUANTIZATION_PRESETS[key]


def list_hardware() -> list[HardwareProfile]:
    return list(HARDWARE_CATALOG.values())


def list_models() -> list[ModelSpec]:
    return list(MODEL_CATALOG.values())
