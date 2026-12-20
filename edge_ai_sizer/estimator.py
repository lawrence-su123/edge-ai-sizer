"""Core sizing and unit-economics math for edge and sparse-MoE/PLE AI deployments.

Implements the three-budget sizing framework:
  1. Active Compute / Memory-Bandwidth Floor (active params -> decode tok/s)
  2. Resident Working Set (dense spine + resident experts + GQA KV cache vs usable RAM)
  3. On-Disk / Flash Footprint (full stored binary including mmap'd PLE & offloaded experts)

Matches the interactive Estimator at https://www.lawrencesu.com/tools/edge-estimator.html
and Field Notes at https://www.lawrencesu.com/writing/.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

from .catalog import (
    HardwareProfile,
    ModelSpec,
    QuantizationSpec,
    get_hardware,
    get_model,
    get_quantization,
)

VerdictStatus = Literal["PASS", "WARN", "FAIL"]

DEFAULT_TOKENS_PER_QUERY = 1500
SENSITIVE_CORE_SHARE = 0.04
FLASH_STREAM_BW_FACTOR = 0.75


def _round(value: float, digits: int = 3) -> float:
    return round(value, digits)


def _json_safe_float(value: float | None, digits: int = 2) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return round(value, digits)


@dataclass(frozen=True)
class MemoryBudgets:
    """Three separate deployment budgets required for sparse and dense edge models."""

    # Budget 1: Active compute & memory-bandwidth floor
    active_params_b: float
    active_weights_gb: float
    decode_bytes_per_tok_gb: float
    decode_tok_per_sec: float
    offload_bw_factor: float

    # Budget 2: Resident working set in RAM / VRAM
    resident_dense_gb: float
    resident_experts_gb: float
    resident_ple_gb: float
    resident_weights_gb: float
    kv_cache_gb: float
    resident_total_gb: float
    usable_ram_gb: float
    headroom_gb: float
    ram_utilization_pct: float
    fits_ram: bool

    # Budget 3: On-disk / flash footprint (OTA, storage, cold-start I/O)
    on_disk_total_gb: float
    offloaded_gb: float
    total_params_b: float
    total_to_active_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_compute_floor": {
                "active_params_b": _round(self.active_params_b, 2),
                "active_weights_gb": _round(self.active_weights_gb, 3),
                "decode_bytes_per_tok_gb": _round(self.decode_bytes_per_tok_gb, 3),
                "decode_tok_per_sec": _round(self.decode_tok_per_sec, 2),
                "offload_bw_factor": _round(self.offload_bw_factor, 2),
            },
            "resident_working_set": {
                "dense_spine_gb": _round(self.resident_dense_gb, 3),
                "resident_experts_gb": _round(self.resident_experts_gb, 3),
                "resident_ple_gb": _round(self.resident_ple_gb, 3),
                "resident_weights_gb": _round(self.resident_weights_gb, 3),
                "kv_cache_gb": _round(self.kv_cache_gb, 3),
                "total_ram_gb": _round(self.resident_total_gb, 3),
                "usable_ram_gb": _round(self.usable_ram_gb, 2),
                "headroom_gb": _round(self.headroom_gb, 3),
                "ram_utilization_pct": _round(self.ram_utilization_pct, 1),
                "fits_ram": self.fits_ram,
            },
            "on_disk_footprint": {
                "total_gb": _round(self.on_disk_total_gb, 3),
                "offloaded_gb": _round(self.offloaded_gb, 3),
                "total_params_b": _round(self.total_params_b, 2),
                "total_to_active_ratio": _round(self.total_to_active_ratio, 2),
            },
        }


@dataclass(frozen=True)
class SizingResult:
    """Complete technical sizing verdict for one (hardware, model, quant, context) tuple."""

    hardware: HardwareProfile
    model: ModelSpec
    quant: QuantizationSpec
    context_k: float
    offload_ple: bool
    resident_moe_fraction: float
    budgets: MemoryBudgets
    status: VerdictStatus
    tag: str
    verdict: str
    notes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "hardware": {
                "id": self.hardware.id,
                "name": self.hardware.name,
                "total_ram_gb": self.hardware.total_ram_gb,
                "usable_ram_gb": self.hardware.usable_ram_gb,
                "bandwidth_gbs": self.hardware.bandwidth_gbs,
                "bw_efficiency": self.hardware.bw_efficiency,
                "tdp_w": self.hardware.tdp_w,
                "bom_usd": self.hardware.bom_usd,
                "pre_july_2026_bom_usd": self.hardware.pre_july_2026_bom_usd,
            },
            "model": {
                "id": self.model.id,
                "name": self.model.name,
                "architecture": self.model.architecture,
                "active_params_b": self.model.active_params_b,
                "total_params_b": self.model.total_params_b,
                "dense_params_b": self.model.dense_params_b,
                "moe_expert_b": self.model.moe_expert_b,
                "ple_params_b": self.model.ple_params_b,
            },
            "config": {
                "quant": self.quant.id,
                "context_k": self.context_k,
                "offload_ple": self.offload_ple,
                "resident_moe_fraction": _round(self.resident_moe_fraction, 3),
            },
            "budgets": self.budgets.to_dict(),
            "verdict": {
                "status": self.status,
                "tag": self.tag,
                "summary": self.verdict,
            },
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class StepUpComparison:
    """BOM step-up tax between a lower and higher memory hardware tier."""

    lower_hw: HardwareProfile
    upper_hw: HardwareProfile
    fleet_size: int
    delta_total_ram_gb: float
    delta_usable_ram_gb: float
    current_step_up_usd: float
    cost_per_added_total_gb_usd: float | None
    fleet_step_up_usd: float
    pre_july_step_up_usd: float | None
    step_up_increase_usd: float | None
    step_up_increase_pct: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "lower_hw_id": self.lower_hw.id,
            "upper_hw_id": self.upper_hw.id,
            "fleet_size": self.fleet_size,
            "delta_total_ram_gb": _round(self.delta_total_ram_gb, 2),
            "delta_usable_ram_gb": _round(self.delta_usable_ram_gb, 2),
            "current_step_up_usd": _round(self.current_step_up_usd, 2),
            "cost_per_added_total_gb_usd": _json_safe_float(self.cost_per_added_total_gb_usd, 2),
            "fleet_step_up_usd": _round(self.fleet_step_up_usd, 2),
            "pre_july_step_up_usd": _json_safe_float(self.pre_july_step_up_usd, 2),
            "step_up_increase_usd": _json_safe_float(self.step_up_increase_usd, 2),
            "step_up_increase_pct": _json_safe_float(self.step_up_increase_pct, 1),
        }


@dataclass(frozen=True)
class EconomicsResult:
    """12-month Edge BOM vs. Cloud API unit-economics and payback analysis."""

    sizing: SizingResult
    queries_per_day: float
    tokens_per_query: int
    fleet_size: int
    bom_usd: float
    cloud_usd_per_1m_tokens: float
    cloud_cost_per_device_yr: float
    cloud_cost_fleet_yr: float
    edge_bom_fleet: float
    yr1_net_savings: float
    yr2_plus_annual_savings: float
    payback_months: float
    step_up: StepUpComparison | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "sizing": self.sizing.to_dict(),
            "assumptions": {
                "queries_per_day": self.queries_per_day,
                "tokens_per_query": self.tokens_per_query,
                "fleet_size": self.fleet_size,
                "bom_usd_per_device": _round(self.bom_usd, 2),
                "cloud_usd_per_1m_tokens": _round(self.cloud_usd_per_1m_tokens, 4),
            },
            "unit_economics": {
                "cloud_cost_per_device_yr_usd": _round(self.cloud_cost_per_device_yr, 2),
                "cloud_cost_fleet_yr_usd": _round(self.cloud_cost_fleet_yr, 2),
                "edge_bom_fleet_usd": _round(self.edge_bom_fleet, 2),
                "yr1_net_savings_usd": _round(self.yr1_net_savings, 2),
                "yr2_plus_annual_savings_usd": _round(self.yr2_plus_annual_savings, 2),
                "payback_months": _json_safe_float(self.payback_months, 2),
                "payback_immediate": self.payback_months == 0.0,
            },
        }
        if self.step_up is not None:
            data["step_up_comparison"] = self.step_up.to_dict()
        return data


def make_custom_model(
    total_params_b: float,
    *,
    active_params_b: float | None = None,
    ple_params_b: float = 0.0,
    dense_spine_fraction: float = SENSITIVE_CORE_SHARE,
    resident_moe_fraction: float = 1.0,
    name: str | None = None,
) -> ModelSpec:
    """Build an ad-hoc ModelSpec while preserving exact parameter conservation."""
    if total_params_b <= 0:
        raise ValueError("total_params_b must be > 0.")
    if ple_params_b < 0 or ple_params_b >= total_params_b:
        raise ValueError("ple_params_b must be >= 0 and < total_params_b.")
    if not (0.0 < resident_moe_fraction <= 1.0):
        raise ValueError("resident_moe_fraction must be in (0, 1].")

    non_ple_b = total_params_b - ple_params_b
    eff_active = non_ple_b if active_params_b is None else active_params_b
    if eff_active <= 0 or eff_active > total_params_b:
        raise ValueError("active_params_b must be in (0, total_params_b].")

    is_moe = eff_active < non_ple_b - 1e-6
    if is_moe:
        dense_b = min(eff_active, max(0.2, total_params_b * dense_spine_fraction))
        moe_b = max(0.0, non_ple_b - dense_b)
        arch = "moe+ple" if ple_params_b > 0 else "moe"
        kv_gqa = 0.5
    else:
        dense_b = non_ple_b
        moe_b = 0.0
        arch = "ple" if ple_params_b > 0 else "dense"
        kv_gqa = 1.0

    label = name or (
        f"Custom {total_params_b:g}B ({eff_active:g}B active)"
        if arch != "dense"
        else f"Custom {total_params_b:g}B Dense"
    )
    return ModelSpec(
        id="custom",
        name=label,
        architecture=arch,
        active_params_b=eff_active,
        dense_params_b=round(dense_b, 4),
        moe_expert_b=round(moe_b, 4),
        ple_params_b=round(ple_params_b, 4),
        default_offload_ple=ple_params_b > 0,
        default_resident_moe_fraction=resident_moe_fraction,
        kv_gqa_factor=kv_gqa,
        sparsity_summary=f"{arch.upper()} ({eff_active:g}B active / {total_params_b:g}B stored)",
    )


def _compute_weight_bytes_gb(
    model: ModelSpec,
    quant: QuantizationSpec,
) -> tuple[float, float, float, float]:
    """Return (dense_gb, moe_gb, ple_gb, active_weights_gb)."""
    if not quant.is_mixed:
        bpp = quant.uniform_bytes_per_param
        return (
            model.dense_params_b * bpp,
            model.moe_expert_b * bpp,
            model.ple_params_b * bpp,
            model.active_params_b * bpp,
        )

    # MIXED_Q3: protect the always-active dense spine (<4% of sparse weights) at 8-bit,
    # and compress routed experts / bulk weights / PLE tables to ~3.4-bit (0.425 B/param).
    spine_bpp = quant.spine_bytes_per_param
    sparse_bpp = quant.sparse_bytes_per_param

    if model.moe_expert_b > 0:
        protected_b = model.dense_params_b
        dense_gb = protected_b * spine_bpp
        moe_gb = model.moe_expert_b * sparse_bpp
        ple_gb = model.ple_params_b * sparse_bpp
        active_spine_b = min(model.active_params_b, protected_b)
        active_routed_b = max(0.0, model.active_params_b - active_spine_b)
        active_weights_gb = active_spine_b * spine_bpp + active_routed_b * sparse_bpp
        return dense_gb, moe_gb, ple_gb, active_weights_gb

    # Dense or PLE-only model: protect top 4% sensitive core at 8-bit, remaining at 3.4-bit
    protected_b = min(model.dense_params_b, model.total_params_b * SENSITIVE_CORE_SHARE)
    bulk_dense_b = max(0.0, model.dense_params_b - protected_b)
    dense_gb = protected_b * spine_bpp + bulk_dense_b * sparse_bpp
    ple_gb = model.ple_params_b * sparse_bpp
    active_spine_b = min(model.active_params_b, protected_b)
    active_bulk_b = max(0.0, model.active_params_b - active_spine_b)
    active_weights_gb = active_spine_b * spine_bpp + active_bulk_b * sparse_bpp
    return dense_gb, 0.0, ple_gb, active_weights_gb


def estimate_sizing(
    hardware: HardwareProfile | str,
    model: ModelSpec | str,
    *,
    quant: QuantizationSpec | str = "INT4",
    context_k: float = 8.0,
    offload_ple: bool | None = None,
    resident_moe_fraction: float | None = None,
    payback_months: float | None = None,
) -> SizingResult:
    """Evaluate all three memory budgets, decode speed, and deployment verdict."""
    hw = get_hardware(hardware) if isinstance(hardware, str) else hardware
    mdl = get_model(model) if isinstance(model, str) else model
    q = get_quantization(quant) if isinstance(quant, str) else quant

    if context_k <= 0:
        raise ValueError("context_k must be > 0 (e.g. 2, 8, 32, 128).")

    eff_offload_ple = mdl.default_offload_ple if offload_ple is None else offload_ple
    eff_res_moe = (
        mdl.default_resident_moe_fraction
        if resident_moe_fraction is None
        else resident_moe_fraction
    )
    if not (0.0 < eff_res_moe <= 1.0):
        raise ValueError("resident_moe_fraction must be in (0, 1].")

    dense_gb, moe_gb, ple_gb, active_weights_gb = _compute_weight_bytes_gb(mdl, q)

    # GQA KV cache formula matching lawrencesu.com/tools/edge-estimator.html
    kv_cache_gb = (
        context_k
        * (0.038 * (mdl.kv_basis_params_b ** 0.55))
        * q.kv_scale
        * mdl.kv_gqa_factor
    )

    resident_dense_gb = dense_gb
    resident_experts_gb = moe_gb * eff_res_moe
    resident_ple_gb = 0.0 if (eff_offload_ple and mdl.ple_params_b > 0) else ple_gb
    resident_weights_gb = resident_dense_gb + resident_experts_gb + resident_ple_gb
    resident_total_gb = resident_weights_gb + kv_cache_gb
    headroom_gb = hw.usable_ram_gb - resident_total_gb
    ram_utilization_pct = (resident_total_gb / hw.usable_ram_gb) * 100.0
    fits_ram = resident_total_gb <= hw.usable_ram_gb

    on_disk_total_gb = dense_gb + moe_gb + ple_gb
    offloaded_gb = max(0.0, on_disk_total_gb - resident_weights_gb)

    flash_streaming_experts = mdl.moe_expert_b > 0 and eff_res_moe < 1.0
    offload_bw_factor = FLASH_STREAM_BW_FACTOR if flash_streaming_experts else 1.0
    decode_bytes_per_tok_gb = max(0.25, active_weights_gb + kv_cache_gb * 0.25)
    decode_tok_per_sec = (hw.effective_bandwidth_gbs * offload_bw_factor) / decode_bytes_per_tok_gb

    budgets = MemoryBudgets(
        active_params_b=mdl.active_params_b,
        active_weights_gb=active_weights_gb,
        decode_bytes_per_tok_gb=decode_bytes_per_tok_gb,
        decode_tok_per_sec=decode_tok_per_sec,
        offload_bw_factor=offload_bw_factor,
        resident_dense_gb=resident_dense_gb,
        resident_experts_gb=resident_experts_gb,
        resident_ple_gb=resident_ple_gb,
        resident_weights_gb=resident_weights_gb,
        kv_cache_gb=kv_cache_gb,
        resident_total_gb=resident_total_gb,
        usable_ram_gb=hw.usable_ram_gb,
        headroom_gb=headroom_gb,
        ram_utilization_pct=ram_utilization_pct,
        fits_ram=fits_ram,
        on_disk_total_gb=on_disk_total_gb,
        offloaded_gb=offloaded_gb,
        total_params_b=mdl.total_params_b,
        total_to_active_ratio=mdl.total_to_active_ratio,
    )

    # Verdict logic matching the interactive web Estimator
    payback_tight = payback_months is not None and payback_months > 18.0
    short_hw_name = hw.name.split(" (")[0]
    status: VerdictStatus
    if not fits_ram:
        status = "FAIL"
        tag = "EXCEEDS USABLE RAM — DISTILL OR SPLIT"
        verdict = (
            f"Needs {resident_total_gb:.1f} GB resident RAM vs. {hw.usable_ram_gb:.1f} GB usable "
            f"on {short_hw_name}. Quantize (INT4/MIXED_Q3), offload PLE/experts, distill, or route to cloud."
        )
    elif decode_tok_per_sec < 6.0:
        status = "FAIL"
        tag = "MEMORY-BANDWIDTH BOTTLENECK"
        verdict = (
            f"Fits in RAM ({resident_total_gb:.1f}/{hw.usable_ram_gb:.1f} GB), but ~{decode_tok_per_sec:.1f} tok/s "
            f"lags interactive UX on {hw.bandwidth_gbs:g} GB/s memory. Use sparse MoE or wider memory bus."
        )
    elif decode_tok_per_sec < 12.0 or ram_utilization_pct > 85.0 or payback_tight:
        status = "WARN"
        tag = "HYBRID EDGE + CLOUD RECOMMENDED"
        if ram_utilization_pct > 85.0:
            reason = f"RAM headroom ({ram_utilization_pct:.0f}% used)"
        elif payback_tight and payback_months is not None:
            pb_str = ">60 mo" if not math.isfinite(payback_months) else f"{payback_months:.0f} mo"
            reason = f"BOM payback ({pb_str})"
        else:
            reason = f"decode latency (~{decode_tok_per_sec:.1f} tok/s)"
        verdict = (
            f"Feasible (~{decode_tok_per_sec:.1f} tok/s, {ram_utilization_pct:.0f}% usable RAM), "
            f"but tight on {reason}. Run an on-device router and escalate hard queries."
        )
    else:
        status = "PASS"
        tag = "STRONG ON-DEVICE FIT"
        verdict = (
            f"Fits with {headroom_gb:.1f} GB headroom at ~{decode_tok_per_sec:.1f} tok/s "
            f"({ram_utilization_pct:.0f}% usable RAM, {on_disk_total_gb:.1f} GB on disk)."
        )

    notes: list[str] = []
    if hw.note:
        notes.append(hw.note)
    if mdl.note:
        notes.append(mdl.note)
    if q.id == "FP16" and mdl.total_params_b >= 3.0:
        notes.append("Quantizing FP16 -> INT4 cuts weight RAM ~3.6x and lifts decode throughput proportionally.")
    if q.id == "MIXED_Q3" and not mdl.is_sparse and mdl.total_params_b <= 8.0:
        notes.append(
            "Warning: sub-4-bit MIXED_Q3 carries steeper reasoning/coding degradation on small dense "
            "models than on sparse MoE architectures."
        )
    if offloaded_gb >= 1.0:
        notes.append(
            f"{offloaded_gb:.1f} GB sits on flash/SSD (PLE tables or streamed experts): benchmark "
            "cold-start latency and OS page-cache eviction under multitasking."
        )
    if context_k >= 32:
        notes.append(
            f"{context_k:g}K context consumes {kv_cache_gb:.2f} GB KV cache—consider KV quantization "
            "or sliding-window attention to prevent host spill."
        )

    return SizingResult(
        hardware=hw,
        model=mdl,
        quant=q,
        context_k=context_k,
        offload_ple=eff_offload_ple,
        resident_moe_fraction=eff_res_moe,
        budgets=budgets,
        status=status,
        tag=tag,
        verdict=verdict,
        notes=tuple(notes),
    )


def compare_hardware_step_up(
    lower_hardware: HardwareProfile | str,
    upper_hardware: HardwareProfile | str,
    *,
    fleet_size: int = 1000,
) -> StepUpComparison:
    """Quantify the BOM penalty of stepping up to a higher soldered-RAM hardware tier."""
    lower = get_hardware(lower_hardware) if isinstance(lower_hardware, str) else lower_hardware
    upper = get_hardware(upper_hardware) if isinstance(upper_hardware, str) else upper_hardware
    if fleet_size <= 0:
        raise ValueError("fleet_size must be > 0.")

    delta_total_ram = upper.total_ram_gb - lower.total_ram_gb
    delta_usable_ram = upper.usable_ram_gb - lower.usable_ram_gb
    current_step_up = upper.bom_usd - lower.bom_usd
    cost_per_gb = (current_step_up / delta_total_ram) if delta_total_ram > 0 else None
    fleet_step_up = current_step_up * fleet_size

    pre_july_step_up: float | None = None
    step_up_increase_usd: float | None = None
    step_up_increase_pct: float | None = None
    if lower.pre_july_2026_bom_usd is not None and upper.pre_july_2026_bom_usd is not None:
        pre_july_step_up = upper.pre_july_2026_bom_usd - lower.pre_july_2026_bom_usd
        step_up_increase_usd = current_step_up - pre_july_step_up
        if pre_july_step_up > 0:
            step_up_increase_pct = (step_up_increase_usd / pre_july_step_up) * 100.0

    return StepUpComparison(
        lower_hw=lower,
        upper_hw=upper,
        fleet_size=fleet_size,
        delta_total_ram_gb=delta_total_ram,
        delta_usable_ram_gb=delta_usable_ram,
        current_step_up_usd=current_step_up,
        cost_per_added_total_gb_usd=cost_per_gb,
        fleet_step_up_usd=fleet_step_up,
        pre_july_step_up_usd=pre_july_step_up,
        step_up_increase_usd=step_up_increase_usd,
        step_up_increase_pct=step_up_increase_pct,
    )


def estimate_economics(
    hardware: HardwareProfile | str,
    model: ModelSpec | str,
    *,
    quant: QuantizationSpec | str = "INT4",
    context_k: float = 8.0,
    queries_per_day: float = 100.0,
    fleet_size: int = 5000,
    cloud_usd_per_1m_tokens: float = 1.00,
    tokens_per_query: int = DEFAULT_TOKENS_PER_QUERY,
    bom_usd: float | None = None,
    offload_ple: bool | None = None,
    resident_moe_fraction: float | None = None,
    compare_hardware: HardwareProfile | str | None = None,
) -> EconomicsResult:
    """Compute 12-month Edge BOM vs. Cloud API payback and optional hardware tier step-up."""
    hw = get_hardware(hardware) if isinstance(hardware, str) else hardware
    if queries_per_day < 0:
        raise ValueError("queries_per_day must be >= 0.")
    if fleet_size <= 0:
        raise ValueError("fleet_size must be > 0.")
    if cloud_usd_per_1m_tokens < 0:
        raise ValueError("cloud_usd_per_1m_tokens must be >= 0.")
    if tokens_per_query <= 0:
        raise ValueError("tokens_per_query must be > 0.")

    eff_bom = hw.bom_usd if bom_usd is None else bom_usd
    if eff_bom < 0:
        raise ValueError("bom_usd must be >= 0.")

    cloud_per_dev_yr = (
        (queries_per_day * tokens_per_query * 365.0) / 1_000_000.0
    ) * cloud_usd_per_1m_tokens
    cloud_fleet_yr = cloud_per_dev_yr * fleet_size
    edge_bom_fleet = eff_bom * fleet_size
    yr1_net_savings = cloud_fleet_yr - edge_bom_fleet

    if eff_bom == 0.0:
        payback_months = 0.0
    elif cloud_per_dev_yr > 0.0:
        payback_months = eff_bom / (cloud_per_dev_yr / 12.0)
    else:
        payback_months = math.inf

    sizing = estimate_sizing(
        hw,
        model,
        quant=quant,
        context_k=context_k,
        offload_ple=offload_ple,
        resident_moe_fraction=resident_moe_fraction,
        payback_months=payback_months,
    )

    step_up = (
        compare_hardware_step_up(hw, compare_hardware, fleet_size=fleet_size)
        if compare_hardware is not None
        else None
    )

    return EconomicsResult(
        sizing=sizing,
        queries_per_day=queries_per_day,
        tokens_per_query=tokens_per_query,
        fleet_size=fleet_size,
        bom_usd=eff_bom,
        cloud_usd_per_1m_tokens=cloud_usd_per_1m_tokens,
        cloud_cost_per_device_yr=cloud_per_dev_yr,
        cloud_cost_fleet_yr=cloud_fleet_yr,
        edge_bom_fleet=edge_bom_fleet,
        yr1_net_savings=yr1_net_savings,
        yr2_plus_annual_savings=cloud_fleet_yr,
        payback_months=payback_months,
        step_up=step_up,
    )
