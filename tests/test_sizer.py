"""Comprehensive unit tests for edge-ai-sizer (zero third-party test dependencies)."""

from __future__ import annotations

import contextlib
import io
import json
import math
import unittest

from edge_ai_sizer import (
    HARDWARE_CATALOG,
    MODEL_CATALOG,
    QUANTIZATION_PRESETS,
    compare_hardware_step_up,
    estimate_economics,
    estimate_sizing,
    get_hardware,
    get_model,
    make_custom_model,
)
from edge_ai_sizer.cli import main as cli_main


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = cli_main(argv)
    return code, stdout.getvalue(), stderr.getvalue()


class TestCatalogIntegrity(unittest.TestCase):
    def test_expected_hardware_profiles_and_dec_2026_prices(self) -> None:
        expected_ids = {
            "wearable-4g",
            "phone-12g",
            "orin-nano-super",
            "orin-nx-16g",
            "agx-orin-32g",
            "agx-orin-64g",
            "agx-thor-128g",
            "laptop-32g",
        }
        self.assertEqual(set(HARDWARE_CATALOG.keys()), expected_ids)

        # Verified Dec 2026 repriced Jetson list prices
        self.assertEqual(get_hardware("orin-nano-super").bom_usd, 399.0)
        self.assertEqual(get_hardware("orin-nano-super").pre_july_2026_bom_usd, 249.0)
        self.assertEqual(get_hardware("agx-orin-32g").bom_usd, 1799.0)
        self.assertEqual(get_hardware("agx-orin-32g").pre_july_2026_bom_usd, 899.0)
        self.assertEqual(get_hardware("agx-orin-64g").bom_usd, 2999.0)
        self.assertEqual(get_hardware("agx-orin-64g").pre_july_2026_bom_usd, 1599.0)
        self.assertEqual(get_hardware("agx-thor-128g").bom_usd, 5499.0)
        self.assertEqual(get_hardware("agx-thor-128g").pre_july_2026_bom_usd, 3499.0)

        for hw in HARDWARE_CATALOG.values():
            self.assertGreater(hw.total_ram_gb, 0)
            self.assertGreater(hw.usable_ram_gb, 0)
            self.assertLessEqual(hw.usable_ram_gb, hw.total_ram_gb)
            self.assertGreater(hw.bandwidth_gbs, 0)
            self.assertTrue(0 < hw.bw_efficiency <= 1.0)

    def test_expected_model_presets_and_parameter_conservation(self) -> None:
        expected_ids = {
            "gemma4-e2b",
            "gemma4-e4b",
            "gemma4-26b-a4b",
            "minicpm-v-35b-a3b",
            "qwen4-35b-a3b",
            "dense-3b",
            "dense-8b",
            "dense-32b",
        }
        self.assertEqual(set(MODEL_CATALOG.keys()), expected_ids)
        self.assertEqual(set(QUANTIZATION_PRESETS.keys()), {"FP16", "INT8", "INT4", "MIXED_Q3"})

        for mdl in MODEL_CATALOG.values():
            self.assertAlmostEqual(
                mdl.total_params_b,
                mdl.dense_params_b + mdl.moe_expert_b + mdl.ple_params_b,
                places=4,
            )
            self.assertGreater(mdl.active_params_b, 0)
            self.assertLessEqual(mdl.active_params_b, mdl.total_params_b)

        qwen = get_model("qwen4-35b-a3b")
        self.assertAlmostEqual(qwen.total_params_b, 56.0, places=2)
        self.assertAlmostEqual(qwen.active_params_b, 3.8, places=2)
        self.assertAlmostEqual(qwen.ple_params_b, 20.5, places=2)
        self.assertGreater(qwen.total_to_active_ratio, 14.0)


class TestMemoryBudgetsAndDecode(unittest.TestCase):
    def test_dense_3b_phone_matches_web_estimator_exact_formula(self) -> None:
        res = estimate_sizing("phone-12g", "dense-3b", quant="INT4", context_k=8)
        b = res.budgets
        expected_weights = 3.0 * 0.55
        expected_kv = 8.0 * (0.038 * (3.0 ** 0.55)) * 0.65
        expected_total = expected_weights + expected_kv
        expected_tps = (68.0 * 0.62) / max(0.25, expected_weights + expected_kv * 0.25)

        self.assertAlmostEqual(b.resident_weights_gb, expected_weights, places=5)
        self.assertAlmostEqual(b.kv_cache_gb, expected_kv, places=5)
        self.assertAlmostEqual(b.resident_total_gb, expected_total, places=5)
        self.assertAlmostEqual(b.on_disk_total_gb, expected_weights, places=5)
        self.assertAlmostEqual(b.offloaded_gb, 0.0, places=5)
        self.assertAlmostEqual(b.decode_tok_per_sec, expected_tps, places=5)
        self.assertTrue(b.fits_ram)
        self.assertEqual(res.status, "PASS")

    def test_ple_offload_separates_resident_ram_from_on_disk_footprint(self) -> None:
        offloaded = estimate_sizing("wearable-4g", "gemma4-e2b", quant="INT4", context_k=2)
        pinned = estimate_sizing(
            "wearable-4g", "gemma4-e2b", quant="INT4", context_k=2, offload_ple=False
        )

        # On-disk size is identical regardless of runtime PLE mmap
        self.assertAlmostEqual(
            offloaded.budgets.on_disk_total_gb,
            pinned.budgets.on_disk_total_gb,
            places=5,
        )
        # Offloading 2.8B PLE keeps Gemma 4 E2B inside 2.2 GB usable RAM; pinning OOMs
        self.assertTrue(offloaded.budgets.fits_ram)
        self.assertFalse(pinned.budgets.fits_ram)
        self.assertGreater(offloaded.budgets.offloaded_gb, 1.4)
        self.assertAlmostEqual(pinned.budgets.offloaded_gb, 0.0, places=5)

    def test_minicpm_lookahead_flash_streaming_vs_pinned(self) -> None:
        streamed = estimate_sizing("phone-12g", "minicpm-v-35b-a3b", quant="INT4", context_k=8)
        pinned = estimate_sizing(
            "phone-12g", "minicpm-v-35b-a3b", quant="INT4", context_k=8, resident_moe_fraction=1.0
        )

        # Streamed mode fits ~3-4 GB RAM on phone-12g while storing >19 GB on flash
        self.assertTrue(streamed.budgets.fits_ram)
        self.assertLess(streamed.budgets.resident_total_gb, 4.5)
        self.assertGreater(streamed.budgets.on_disk_total_gb, 18.0)
        self.assertLess(streamed.budgets.offload_bw_factor, 1.0)

        # Pinned mode overflows 5.5 GB phone usable RAM
        self.assertFalse(pinned.budgets.fits_ram)
        self.assertEqual(pinned.status, "FAIL")
        self.assertAlmostEqual(pinned.budgets.offload_bw_factor, 1.0, places=5)

    def test_mixed_q3_cuts_qwen4_resident_ram_approx_16_pct_vs_int4(self) -> None:
        int4 = estimate_sizing("laptop-32g", "qwen4-35b-a3b", quant="INT4", context_k=8)
        mixed = estimate_sizing("laptop-32g", "qwen4-35b-a3b", quant="MIXED_Q3", context_k=8)

        reduction_pct = (
            (int4.budgets.resident_weights_gb - mixed.budgets.resident_weights_gb)
            / int4.budgets.resident_weights_gb
        ) * 100.0
        self.assertGreater(reduction_pct, 15.0)
        self.assertLess(reduction_pct, 18.0)
        # PLE table (~20.5B) stays offloaded on disk in both modes
        self.assertGreater(mixed.budgets.offloaded_gb, 8.0)
        self.assertGreater(mixed.budgets.on_disk_total_gb, 24.0)
        self.assertTrue(mixed.budgets.fits_ram)

    def test_mixed_q3_unlocks_gemma4_26b_on_orin_nx_16g(self) -> None:
        int4 = estimate_sizing("orin-nx-16g", "gemma4-26b-a4b", quant="INT4", context_k=8)
        mixed = estimate_sizing("orin-nx-16g", "gemma4-26b-a4b", quant="MIXED_Q3", context_k=8)

        self.assertFalse(int4.budgets.fits_ram)
        self.assertEqual(int4.status, "FAIL")
        self.assertTrue(mixed.budgets.fits_ram)
        self.assertIn(mixed.status, ("PASS", "WARN"))

    def test_sparse_moe_decode_vastly_outpaces_dense_same_total_scale(self) -> None:
        dense_32 = estimate_sizing("agx-orin-32g", "dense-32b", quant="INT4", context_k=8)
        qwen_moe = estimate_sizing("agx-orin-32g", "qwen4-35b-a3b", quant="MIXED_Q3", context_k=8)

        self.assertTrue(dense_32.budgets.fits_ram)
        self.assertTrue(qwen_moe.budgets.fits_ram)
        # Active 3.8B vs 32B dense gives >4x decode throughput advantage
        self.assertGreater(
            qwen_moe.budgets.decode_tok_per_sec,
            dense_32.budgets.decode_tok_per_sec * 4.0,
        )

    def test_bandwidth_bottleneck_verdict_triggers_below_6_tok_s(self) -> None:
        # Dense 32B FP16 fits on agx-thor-128g (64 GB weights + KV < 112 GB)
        # but 273*0.72 / (64 + kv*0.25) ~= 3.0 tok/s -> FAIL bandwidth bottleneck!
        res = estimate_sizing("agx-thor-128g", "dense-32b", quant="FP16", context_k=8)
        self.assertTrue(res.budgets.fits_ram)
        self.assertLess(res.budgets.decode_tok_per_sec, 6.0)
        self.assertEqual(res.status, "FAIL")
        self.assertIn("BANDWIDTH", res.tag)

    def test_small_dense_mixed_q3_emits_quality_warning_note(self) -> None:
        res = estimate_sizing("phone-12g", "dense-3b", quant="MIXED_Q3", context_k=8)
        self.assertTrue(any("sub-4-bit" in n.lower() for n in res.notes))

    def test_custom_model_builder_and_validation(self) -> None:
        custom = make_custom_model(40.0, active_params_b=4.0, ple_params_b=10.0)
        self.assertEqual(custom.architecture, "moe+ple")
        self.assertAlmostEqual(custom.total_params_b, 40.0, places=3)
        self.assertAlmostEqual(custom.ple_params_b, 10.0, places=3)

        with self.assertRaises(ValueError):
            make_custom_model(0.0)
        with self.assertRaises(ValueError):
            make_custom_model(10.0, active_params_b=12.0)


class TestUnitEconomicsAndStepUp(unittest.TestCase):
    def test_byod_day_one_payback(self) -> None:
        econ = estimate_economics(
            "phone-12g",
            "dense-3b",
            quant="INT4",
            context_k=8,
            queries_per_day=35,
            fleet_size=100_000,
            cloud_usd_per_1m_tokens=0.60,
        )
        self.assertEqual(econ.bom_usd, 0.0)
        self.assertEqual(econ.payback_months, 0.0)
        self.assertEqual(econ.edge_bom_fleet, 0.0)
        self.assertGreater(econ.yr1_net_savings, 1_000_000.0)
        self.assertEqual(econ.sizing.status, "PASS")

    def test_jetson_bom_payback_and_zero_query_infinite_payback(self) -> None:
        econ = estimate_economics(
            "orin-nx-16g",
            "dense-8b",
            quant="INT4",
            context_k=8,
            queries_per_day=180,
            fleet_size=5000,
            cloud_usd_per_1m_tokens=1.20,
        )
        expected_cloud_dev = ((180 * 1500 * 365) / 1_000_000.0) * 1.20
        self.assertAlmostEqual(econ.cloud_cost_per_device_yr, expected_cloud_dev, places=4)
        self.assertAlmostEqual(econ.edge_bom_fleet, 599.0 * 5000, places=2)
        self.assertAlmostEqual(
            econ.payback_months, 599.0 / (expected_cloud_dev / 12.0), places=4
        )
        # Payback > 18 months downgrades PASS to WARN (hybrid recommended)
        self.assertGreater(econ.payback_months, 18.0)
        self.assertEqual(econ.sizing.status, "WARN")

        zero_q = estimate_economics(
            "orin-nano-super",
            "dense-3b",
            queries_per_day=0,
            fleet_size=1000,
            cloud_usd_per_1m_tokens=1.0,
        )
        self.assertTrue(math.isinf(zero_q.payback_months))
        # Strict JSON serialization converts inf -> None
        serialized = json.dumps(zero_q.to_dict(), allow_nan=False)
        parsed = json.loads(serialized)
        self.assertIsNone(parsed["unit_economics"]["payback_months"])

    def test_jetson_agx_orin_32g_to_64g_step_up_math(self) -> None:
        su = compare_hardware_step_up("agx-orin-32g", "agx-orin-64g", fleet_size=1000)
        # Essay #1 verified figures:
        # Pre-July: $1,599 - $899 = $700/unit
        # Dec 2026: $2,999 - $1,799 = $1,200/unit (+$500/unit, +71.4%)
        self.assertEqual(su.delta_total_ram_gb, 32.0)
        self.assertEqual(su.current_step_up_usd, 1200.0)
        self.assertEqual(su.pre_july_step_up_usd, 700.0)
        self.assertEqual(su.step_up_increase_usd, 500.0)
        self.assertAlmostEqual(su.step_up_increase_pct or 0.0, (500.0 / 700.0) * 100.0, places=3)
        self.assertAlmostEqual(su.cost_per_added_total_gb_usd or 0.0, 37.5, places=3)
        self.assertEqual(su.fleet_step_up_usd, 1_200_000.0)

        # Confirm dense-32b INT8 vs INT4 forces that exact 32GB -> 64GB jump
        int8_32g = estimate_sizing("agx-orin-32g", "dense-32b", quant="INT8", context_k=8)
        int4_32g = estimate_sizing("agx-orin-32g", "dense-32b", quant="INT4", context_k=8)
        self.assertFalse(int8_32g.budgets.fits_ram)
        self.assertTrue(int4_32g.budgets.fits_ram)


class TestCliSubcommands(unittest.TestCase):
    def test_cli_list_text_and_json(self) -> None:
        code, out, err = _run_cli(["list"])
        self.assertEqual(code, 0, err)
        self.assertIn("agx-thor-128g", out)
        self.assertIn("qwen4-35b-a3b", out)

        code_j, out_j, err_j = _run_cli(["list", "--json"])
        self.assertEqual(code_j, 0, err_j)
        data = json.loads(out_j)
        self.assertEqual(len(data["hardware"]), 8)
        self.assertEqual(len(data["models"]), 8)

    def test_cli_check_text_and_json(self) -> None:
        code, out, err = _run_cli(
            ["check", "--hw", "laptop-32g", "--model", "qwen4-35b-a3b", "--quant", "MIXED_Q3", "--ctx", "8"]
        )
        self.assertEqual(code, 0, err)
        self.assertIn("Active Compute & Memory-Bandwidth Floor", out)
        self.assertIn("Resident Working Set", out)
        self.assertIn("On-Disk / Flash Footprint", out)

        code_j, out_j, err_j = _run_cli(
            [
                "check",
                "--hw",
                "laptop-32g",
                "--model",
                "qwen4-35b-a3b",
                "--quant",
                "MIXED_Q3",
                "--ctx",
                "8",
                "--json",
            ]
        )
        self.assertEqual(code_j, 0, err_j)
        data = json.loads(out_j)
        self.assertEqual(data["hardware"]["id"], "laptop-32g")
        self.assertEqual(data["model"]["id"], "qwen4-35b-a3b")
        self.assertTrue(data["budgets"]["resident_working_set"]["fits_ram"])

    def test_cli_economics_with_step_up_json(self) -> None:
        code, out, err = _run_cli(
            [
                "economics",
                "--hw",
                "agx-orin-32g",
                "--model",
                "dense-32b",
                "--quant",
                "INT4",
                "--queries",
                "300",
                "--fleet",
                "1000",
                "--cloud-price",
                "2.00",
                "--compare-hw",
                "agx-orin-64g",
                "--json",
            ]
        )
        self.assertEqual(code, 0, err)
        data = json.loads(out)
        self.assertEqual(data["step_up_comparison"]["current_step_up_usd"], 1200.0)
        self.assertEqual(data["step_up_comparison"]["pre_july_step_up_usd"], 700.0)
        self.assertEqual(data["step_up_comparison"]["fleet_step_up_usd"], 1_200_000.0)

    def test_cli_matrix_text_and_json(self) -> None:
        code, out, err = _run_cli(
            [
                "matrix",
                "--quant",
                "MIXED_Q3",
                "--hw",
                "phone-12g,orin-nx-16g,laptop-32g",
                "--models",
                "gemma4-e2b,gemma4-26b-a4b,qwen4-35b-a3b",
            ]
        )
        self.assertEqual(code, 0, err)
        self.assertIn("COMPATIBILITY & DECODE MATRIX", out)
        self.assertIn("orin-nx-16g", out)

        code_j, out_j, err_j = _run_cli(
            [
                "matrix",
                "--quant",
                "INT4",
                "--hw",
                "phone-12g,laptop-32g",
                "--models",
                "dense-3b,qwen4-35b-a3b",
                "--json",
            ]
        )
        self.assertEqual(code_j, 0, err_j)
        data = json.loads(out_j)
        self.assertTrue(data["matrix"]["phone-12g"]["dense-3b"]["fits_ram"])
        self.assertFalse(data["matrix"]["phone-12g"]["qwen4-35b-a3b"]["fits_ram"])

    def test_cli_invalid_id_returns_exit_code_2(self) -> None:
        code, _, err = _run_cli(["check", "--hw", "nonexistent-gpu", "--model", "dense-3b"])
        self.assertEqual(code, 2)
        self.assertIn("Unknown hardware profile", err)


if __name__ == "__main__":
    unittest.main()
