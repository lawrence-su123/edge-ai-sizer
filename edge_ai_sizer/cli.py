"""Zero-dependency CLI for edge-ai-sizer (`edge-sizer`).

Subcommands:
  list       Show verified Dec 2026 hardware profiles and 2026 sparse/dense model presets.
  check      Inspect the 3 deployment budgets (active floor, resident RAM, on-disk flash).
  economics  Evaluate 12-month Edge BOM vs. Cloud API payback and optional RAM step-up tax.
  matrix     Render a hardware x model fit & decode-throughput matrix.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Sequence

from . import __version__
from .catalog import (
    HARDWARE_CATALOG,
    MODEL_CATALOG,
    QUANTIZATION_PRESETS,
    HardwareProfile,
    ModelSpec,
    get_hardware,
    get_model,
    list_hardware,
    list_models,
)
from .estimator import (
    DEFAULT_TOKENS_PER_QUERY,
    EconomicsResult,
    SizingResult,
    estimate_economics,
    estimate_sizing,
    make_custom_model,
)


def _fmt_money(amount: float) -> str:
    sign = "-" if amount < 0 else ""
    v = abs(amount)
    if v >= 1e9:
        return f"{sign}${v / 1e9:.2f}B"
    if v >= 1e6:
        return f"{sign}${v / 1e6:.2f}M"
    if v >= 1e4:
        return f"{sign}${v / 1e3:,.1f}K"
    return f"{sign}${v:,.0f}"


def _fmt_payback(months: float) -> str:
    if months == 0.0:
        return "Day 1 ($0 BOM)"
    if not math.isfinite(months) or months > 60.0:
        return ">5 yrs (Cloud cheaper)"
    return f"{months:.1f} mo"


def _render_table(headers: list[str], rows: list[list[str]], align_right: set[int] | None = None) -> str:
    right = align_right or set()
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def fmt_row(cells: list[str]) -> str:
        parts = []
        for i, cell in enumerate(cells):
            parts.append(cell.rjust(widths[i]) if i in right else cell.ljust(widths[i]))
        return "  ".join(parts)

    sep = "  ".join("-" * w for w in widths)
    lines = [fmt_row(headers), sep]
    lines.extend(fmt_row(r) for r in rows)
    return "\n".join(lines)


def _render_bar(pct: float, width: int = 28) -> str:
    clamped = max(0.0, min(pct, 100.0))
    filled = int(round((clamped / 100.0) * width))
    marker = "!" if pct > 100.0 else ""
    return f"[{'#' * filled}{'.' * (width - filled)}] {pct:5.1f}%{marker}"


def _resolve_model_from_args(args: argparse.Namespace) -> ModelSpec:
    if getattr(args, "model", None):
        return get_model(args.model)
    if getattr(args, "params", None) is not None:
        return make_custom_model(
            total_params_b=args.params,
            active_params_b=getattr(args, "active_params", None),
            ple_params_b=getattr(args, "ple_params", 0.0),
        )
    raise ValueError("Provide either --model <preset> or --params <billions>.")


def _emit_json(payload: object) -> None:
    print(json.dumps(payload, indent=2, allow_nan=False))


def _cmd_list(args: argparse.Namespace) -> int:
    hws = list_hardware()
    mdls = list_models()

    if args.json:
        payload: dict[str, object] = {}
        if args.kind in ("all", "hardware"):
            payload["hardware"] = [
                {
                    "id": h.id,
                    "name": h.name,
                    "category": h.category,
                    "total_ram_gb": h.total_ram_gb,
                    "usable_ram_gb": h.usable_ram_gb,
                    "bandwidth_gbs": h.bandwidth_gbs,
                    "bw_efficiency": h.bw_efficiency,
                    "tdp_w": h.tdp_w,
                    "bom_usd": h.bom_usd,
                    "pre_july_2026_bom_usd": h.pre_july_2026_bom_usd,
                    "repricing_pct": round(h.repricing_pct, 1) if h.repricing_pct is not None else None,
                    "note": h.note,
                }
                for h in hws
            ]
        if args.kind in ("all", "models"):
            payload["models"] = [
                {
                    "id": m.id,
                    "name": m.name,
                    "architecture": m.architecture,
                    "active_params_b": m.active_params_b,
                    "total_params_b": m.total_params_b,
                    "total_to_active_ratio": round(m.total_to_active_ratio, 2),
                    "dense_params_b": m.dense_params_b,
                    "moe_expert_b": m.moe_expert_b,
                    "ple_params_b": m.ple_params_b,
                    "default_offload_ple": m.default_offload_ple,
                    "default_resident_moe_fraction": m.default_resident_moe_fraction,
                    "sparsity_summary": m.sparsity_summary,
                }
                for m in mdls
            ]
            payload["quantizations"] = [
                {"id": q.id, "label": q.label, "kv_scale": q.kv_scale}
                for q in QUANTIZATION_PRESETS.values()
            ]
        _emit_json(payload)
        return 0

    if args.kind in ("all", "hardware"):
        print("HARDWARE PROFILES (Dec 2026 List Pricing)")
        hw_rows = []
        for h in hws:
            pre = f"${h.pre_july_2026_bom_usd:,.0f}" if h.pre_july_2026_bom_usd is not None else "-"
            chg = f"+{h.repricing_pct:.0f}%" if h.repricing_pct is not None else "-"
            hw_rows.append(
                [
                    h.id,
                    f"{h.total_ram_gb:g} / {h.usable_ram_gb:g} GB",
                    f"{h.bandwidth_gbs:g} GB/s",
                    f"{h.tdp_w}W",
                    f"${h.bom_usd:,.0f}",
                    pre,
                    chg,
                ]
            )
        print(
            _render_table(
                ["ID", "RAM (Tot/Use)", "BW", "TDP", "Dec-26 BOM", "Pre-Jul", "Change"],
                hw_rows,
                align_right={1, 2, 3, 4, 5, 6},
            )
        )

    if args.kind == "all":
        print()

    if args.kind in ("all", "models"):
        print("2026 MODEL PRESETS (Active vs. Total Stored Parameters)")
        mdl_rows = []
        for m in mdls:
            mdl_rows.append(
                [
                    m.id,
                    m.architecture.upper(),
                    f"{m.active_params_b:g}B",
                    f"{m.total_params_b:g}B",
                    f"{m.total_to_active_ratio:.1f}x",
                    m.sparsity_summary,
                ]
            )
        print(
            _render_table(
                ["ID", "Arch", "Active", "Total", "Ratio", "Mechanism"],
                mdl_rows,
                align_right={2, 3, 4},
            )
        )
        print()
        print("Quantization schemes: " + ", ".join(QUANTIZATION_PRESETS.keys()))

    return 0


def _print_sizing_report(res: SizingResult) -> None:
    b = res.budgets
    print(f"edge-ai-sizer v{__version__}  |  {res.model.name} on {res.hardware.name}")
    print(
        f"Config: {res.quant.id} · {res.context_k:g}K ctx · "
        f"Arch={res.model.architecture.upper()} · "
        f"PLE offload={'on' if res.offload_ple else 'off'} · "
        f"Resident MoE={res.resident_moe_fraction * 100:.0f}%"
    )
    print("-" * 78)
    print(f"VERDICT [{res.status}]: {res.tag}")
    print(f"  {res.verdict}")
    print()

    print("1. Active Compute & Memory-Bandwidth Floor")
    print(
        f"   Active params / tok : {b.active_params_b:g}B "
        f"({b.active_weights_gb:.2f} GB weights + {b.kv_cache_gb * 0.25:.2f} GB KV read/tok)"
    )
    print(
        f"   Est. decode speed   : ~{b.decode_tok_per_sec:.1f} tok/s "
        f"(eff. BW {res.hardware.effective_bandwidth_gbs * b.offload_bw_factor:.1f} GB/s)"
    )
    print()

    print("2. Resident Working Set (RAM / VRAM)")
    print(f"   Dense spine         : {b.resident_dense_gb:6.2f} GB")
    if res.model.moe_expert_b > 0:
        print(
            f"   Resident MoE experts: {b.resident_experts_gb:6.2f} GB "
            f"({res.resident_moe_fraction * 100:.0f}% of {res.model.moe_expert_b:g}B routed)"
        )
    if b.resident_ple_gb > 0:
        print(f"   Pinned PLE tables   : {b.resident_ple_gb:6.2f} GB")
    print(f"   KV cache ({res.context_k:g}K ctx)   : {b.kv_cache_gb:6.2f} GB")
    print(
        f"   Total resident RAM  : {b.resident_total_gb:6.2f} GB / {b.usable_ram_gb:.1f} GB usable "
        f"({'+' if b.headroom_gb >= 0 else ''}{b.headroom_gb:.2f} GB headroom)"
    )
    print(f"   Utilization         : {_render_bar(b.ram_utilization_pct)}")
    print()

    print("3. On-Disk / Flash Footprint (OTA & Cold-Start I/O)")
    print(
        f"   Total stored binary : {b.on_disk_total_gb:6.2f} GB "
        f"({b.total_params_b:g}B total, {b.total_to_active_ratio:.1f}x active)"
    )
    print(f"   Offloaded to flash  : {b.offloaded_gb:6.2f} GB (mmap'd PLE / streamed experts)")

    if res.notes:
        print()
        print("Notes:")
        for note in res.notes:
            print(f"  - {note}")


def _cmd_check(args: argparse.Namespace) -> int:
    model = _resolve_model_from_args(args)
    offload_ple = False if args.no_offload else None
    resident_moe_fraction = 1.0 if args.no_offload else args.resident_moe_fraction

    res = estimate_sizing(
        args.hw,
        model,
        quant=args.quant,
        context_k=args.ctx,
        offload_ple=offload_ple,
        resident_moe_fraction=resident_moe_fraction,
    )

    if args.json:
        _emit_json(res.to_dict())
    else:
        _print_sizing_report(res)
    return 0


def _print_economics_report(econ: EconomicsResult) -> None:
    _print_sizing_report(econ.sizing)
    print()
    print("=" * 78)
    print("UNIT ECONOMICS (12-Month Edge BOM vs. Cloud API)")
    print(
        f"Assumptions: {econ.fleet_size:,} devices · {econ.queries_per_day:g} queries/day · "
        f"{econ.tokens_per_query:,} tok/query · ${econ.cloud_usd_per_1m_tokens:.2f}/1M tok"
    )
    rows = [
        ["Per-device Edge BOM (Dec 2026)", f"${econ.bom_usd:,.2f}"],
        ["Per-device Cloud API / yr", f"${econ.cloud_cost_per_device_yr:,.2f}"],
        [f"Fleet Edge BOM ({econ.fleet_size:,} units)", _fmt_money(econ.edge_bom_fleet)],
        [f"Fleet Cloud API / yr ({econ.fleet_size:,} units)", f"{_fmt_money(econ.cloud_cost_fleet_yr)}/yr"],
        ["Year-1 Net Savings (Cloud - BOM)", _fmt_money(econ.yr1_net_savings)],
        ["Year-2+ Annual Cloud Avoidance", f"{_fmt_money(econ.yr2_plus_annual_savings)}/yr"],
        ["Hardware BOM Payback", _fmt_payback(econ.payback_months)],
    ]
    print(_render_table(["Metric", "Value"], rows, align_right={1}))

    if econ.step_up is not None:
        su = econ.step_up
        print()
        print(f"MEMORY TIER STEP-UP TAX ({su.lower_hw.id} -> {su.upper_hw.id})")
        su_rows = [
            ["Added RAM (Total / Usable)", f"+{su.delta_total_ram_gb:g} GB / +{su.delta_usable_ram_gb:g} GB"],
            ["Dec 2026 Step-Up BOM / unit", f"{_fmt_money(su.current_step_up_usd)}/unit"],
        ]
        if su.cost_per_added_total_gb_usd is not None:
            su_rows.append(["Marginal Cost per Added GB", f"${su.cost_per_added_total_gb_usd:,.2f}/GB"])
        if su.pre_july_step_up_usd is not None and su.step_up_increase_usd is not None:
            pct = f" (+{su.step_up_increase_pct:.1f}%)" if su.step_up_increase_pct is not None else ""
            su_rows.append(["Pre-July 2026 Step-Up / unit", f"{_fmt_money(su.pre_july_step_up_usd)}/unit"])
            su_rows.append(["Step-Up Tax Increase", f"+${su.step_up_increase_usd:,.0f}/unit{pct}"])
        su_rows.append(
            [f"Fleet COGS Saved by Staying on {su.lower_hw.id}", _fmt_money(su.fleet_step_up_usd)]
        )
        print(_render_table(["Step-Up Metric", "Value"], su_rows, align_right={1}))


def _cmd_economics(args: argparse.Namespace) -> int:
    model = _resolve_model_from_args(args)
    offload_ple = False if args.no_offload else None
    resident_moe_fraction = 1.0 if args.no_offload else args.resident_moe_fraction

    econ = estimate_economics(
        args.hw,
        model,
        quant=args.quant,
        context_k=args.ctx,
        queries_per_day=args.queries,
        fleet_size=args.fleet,
        cloud_usd_per_1m_tokens=args.cloud_price,
        tokens_per_query=args.tokens_per_query,
        bom_usd=args.bom,
        offload_ple=offload_ple,
        resident_moe_fraction=resident_moe_fraction,
        compare_hardware=args.compare_hw,
    )

    if args.json:
        _emit_json(econ.to_dict())
    else:
        _print_economics_report(econ)
    return 0


def _parse_csv_ids(raw: str | None, valid_keys: Sequence[str], label: str) -> list[str]:
    if not raw:
        return list(valid_keys)
    ids = [part.strip().lower() for part in raw.split(",") if part.strip()]
    unknown = [x for x in ids if x not in valid_keys]
    if unknown:
        raise KeyError(f"Unknown {label}: {', '.join(unknown)}. Valid: {', '.join(valid_keys)}")
    return ids


def _format_matrix_cell(res: SizingResult) -> str:
    b = res.budgets
    if not b.fits_ram:
        return f"X OOM {b.ram_utilization_pct:.0f}%"
    if res.status == "FAIL":
        return f"X {b.decode_tok_per_sec:.1f}t/s"
    mark = "~" if res.status == "WARN" else "OK"
    tps = f"{b.decode_tok_per_sec:.0f}" if b.decode_tok_per_sec >= 12.0 else f"{b.decode_tok_per_sec:.1f}"
    return f"{mark} {tps}t/s ({b.ram_utilization_pct:.0f}%)"


def _cmd_matrix(args: argparse.Namespace) -> int:
    hw_ids = _parse_csv_ids(args.hw, list(HARDWARE_CATALOG.keys()), "hardware profile(s)")
    mdl_ids = _parse_csv_ids(args.models, list(MODEL_CATALOG.keys()), "model preset(s)")

    offload_ple = False if args.no_offload else None
    resident_moe_fraction = 1.0 if args.no_offload else None

    matrix_results: dict[str, dict[str, SizingResult]] = {}
    for hw_id in hw_ids:
        matrix_results[hw_id] = {}
        for mdl_id in mdl_ids:
            matrix_results[hw_id][mdl_id] = estimate_sizing(
                hw_id,
                mdl_id,
                quant=args.quant,
                context_k=args.ctx,
                offload_ple=offload_ple,
                resident_moe_fraction=resident_moe_fraction,
            )

    if args.json:
        payload = {
            "quant": args.quant.upper(),
            "context_k": args.ctx,
            "offload_enabled": not args.no_offload,
            "matrix": {
                hw_id: {
                    mdl_id: {
                        "status": res.status,
                        "fits_ram": res.budgets.fits_ram,
                        "resident_ram_gb": round(res.budgets.resident_total_gb, 2),
                        "usable_ram_gb": res.budgets.usable_ram_gb,
                        "ram_utilization_pct": round(res.budgets.ram_utilization_pct, 1),
                        "on_disk_gb": round(res.budgets.on_disk_total_gb, 2),
                        "decode_tok_per_sec": round(res.budgets.decode_tok_per_sec, 1),
                    }
                    for mdl_id, res in row.items()
                }
                for hw_id, row in matrix_results.items()
            },
        }
        _emit_json(payload)
        return 0

    print(
        f"COMPATIBILITY & DECODE MATRIX  |  quant={args.quant.upper()} · ctx={args.ctx:g}K · "
        f"offload={'off' if args.no_offload else 'default'}"
    )
    print("Legend: OK = strong fit | ~ = tight RAM/latency | X = OOM or <6 tok/s")
    print()

    headers = ["Hardware (Usable)"] + mdl_ids
    rows: list[list[str]] = []
    for hw_id in hw_ids:
        hw: HardwareProfile = get_hardware(hw_id)
        row = [f"{hw.id} ({hw.usable_ram_gb:g}G)"]
        for mdl_id in mdl_ids:
            row.append(_format_matrix_cell(matrix_results[hw_id][mdl_id]))
        rows.append(row)

    print(_render_table(headers, rows, align_right=set(range(1, len(headers)))))
    return 0


def _parse_context_k(raw: str) -> float:
    text = raw.strip().lower()
    if text.endswith("k"):
        val = float(text[:-1])
        if val <= 0:
            raise argparse.ArgumentTypeError("context length must be > 0")
        return val
    val = float(text)
    if val <= 0:
        raise argparse.ArgumentTypeError("context length must be > 0")
    return val / 1024.0 if val >= 1024 else val


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="edge-sizer",
        description=(
            "Edge & Sparse-MoE On-Device AI Memory, Decode Speed & Unit-Economics Sizer "
            "(https://www.lawrencesu.com/tools/edge-estimator.html)"
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # list
    p_list = sub.add_parser("list", help="List verified Dec 2026 hardware profiles and 2026 model presets.")
    p_list.add_argument(
        "--kind",
        choices=("all", "hardware", "models"),
        default="all",
        help="Filter catalog section to display (default: all).",
    )
    p_list.add_argument("--json", action="store_true", help="Emit strict JSON output.")
    p_list.set_defaults(func=_cmd_list)

    # shared model/sizing flags helper
    def add_sizing_flags(p: argparse.ArgumentParser) -> None:
        p.add_argument("--hw", required=True, help="Hardware profile ID (run `edge-sizer list`).")
        p.add_argument("--model", help="Model preset ID (run `edge-sizer list`).")
        p.add_argument("--params", type=float, help="Ad-hoc total model parameters in billions (if --model omitted).")
        p.add_argument("--active-params", type=float, help="Ad-hoc active parameters/token in billions.")
        p.add_argument("--ple-params", type=float, default=0.0, help="Ad-hoc PLE table parameters in billions.")
        p.add_argument(
            "--quant",
            default="INT4",
            help="Quantization scheme: FP16, INT8, INT4, MIXED_Q3 (default: INT4).",
        )
        p.add_argument(
            "--ctx",
            type=_parse_context_k,
            default=8.0,
            help="Context window in K tokens (e.g. 8, 32k) or raw tokens >=1024 (e.g. 32768). Default: 8.",
        )
        p.add_argument(
            "--no-offload",
            action="store_true",
            help="Pin all PLE tables and MoE experts in RAM (disable mmap/flash streaming).",
        )
        p.add_argument(
            "--resident-moe-fraction",
            type=float,
            default=None,
            help="Override fraction of routed MoE experts kept resident in RAM (0 < f <= 1).",
        )
        p.add_argument("--json", action="store_true", help="Emit strict JSON output.")

    # check
    p_check = sub.add_parser("check", help="Check the 3 memory budgets and decode throughput for a deployment.")
    add_sizing_flags(p_check)
    p_check.set_defaults(func=_cmd_check)

    # economics
    p_econ = sub.add_parser(
        "economics",
        help="Evaluate 12-month Edge BOM vs. Cloud API unit economics and optional RAM step-up tax.",
    )
    add_sizing_flags(p_econ)
    p_econ.add_argument("--queries", type=float, default=180.0, help="Queries per device per day (default: 180).")
    p_econ.add_argument("--fleet", type=int, default=5000, help="Fleet size in devices (default: 5000).")
    p_econ.add_argument(
        "--cloud-price",
        type=float,
        default=1.20,
        help="Blended cloud API cost in USD per 1M tokens (default: 1.20).",
    )
    p_econ.add_argument(
        "--tokens-per-query",
        type=int,
        default=DEFAULT_TOKENS_PER_QUERY,
        help=f"Total tokens per query (default: {DEFAULT_TOKENS_PER_QUERY}).",
    )
    p_econ.add_argument("--bom", type=float, default=None, help="Override incremental hardware BOM in USD.")
    p_econ.add_argument(
        "--compare-hw",
        default=None,
        help="Optional higher-tier hardware ID to quantify RAM step-up BOM tax (e.g. agx-orin-64g).",
    )
    p_econ.set_defaults(func=_cmd_economics)

    # matrix
    p_mat = sub.add_parser("matrix", help="Render a hardware x model compatibility & decode-speed matrix.")
    p_mat.add_argument(
        "--quant",
        default="INT4",
        help="Quantization scheme: FP16, INT8, INT4, MIXED_Q3 (default: INT4).",
    )
    p_mat.add_argument(
        "--ctx",
        type=_parse_context_k,
        default=8.0,
        help="Context window in K tokens (e.g. 8, 32k) or raw tokens >=1024 (e.g. 32768). Default: 8.",
    )
    p_mat.add_argument("--hw", default=None, help="Comma-separated subset of hardware IDs.")
    p_mat.add_argument("--models", default=None, help="Comma-separated subset of model IDs.")
    p_mat.add_argument(
        "--no-offload",
        action="store_true",
        help="Pin all PLE tables and MoE experts in RAM.",
    )
    p_mat.add_argument("--json", action="store_true", help="Emit strict JSON output.")
    p_mat.set_defaults(func=_cmd_matrix)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
