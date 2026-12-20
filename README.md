# edge-ai-sizer

**Zero-dependency Python CLI & library for sizing edge and sparse-MoE/PLE on-device AI memory budgets, decode throughput, and 12-month Edge BOM vs. Cloud API unit economics.**

Built by [Lawrence Su](https://www.lawrencesu.com/) · Companion CLI to the [Interactive Edge vs. Cloud AI Estimator](https://www.lawrencesu.com/tools/edge-estimator.html) and [Field Notes](https://www.lawrencesu.com/writing/).

---

## Why this tool exists

Two shifts in late 2026 broke naive on-device AI sizing spreadsheets:

1. **The quiet repricing of edge compute.** In July 2026, NVIDIA repriced its entire Jetson lineup—lifting Jetson AGX Orin 32 GB from \$899 to \$1,799 (+100%), AGX Orin 64 GB from \$1,599 to \$2,999 (+88%), Orin Nano Super from \$249 to \$399 (+60%), and AGX Thor Dev Kit from \$3,499 to \$5,499 (+57%). Stepping from 32 GB to 64 GB of soldered DRAM on AGX Orin jumped from **\$700/unit to \$1,200/unit** (+71.4%). Memory optimization is now direct COGS engineering: *the cheapest gigabyte is the one your model never needs.*
2. **Active parameters are not free.** Late-2026 edge models shifted from small dense checkpoints to sparse Mixture-of-Experts (MoE) and Per-Layer Embedding (PLE) architectures—such as `Gemma 4 E2B/E4B`, `Gemma 4 26B-A4B`, `MiniCPM-V 4.7 35B-A3B`, and `Qwen4-35B-A3B` (3.8B active / 56B stored, a 14.7× ratio). Sizing hardware from a single `"A3B"` or `"E2B"` label misses the real systems bill.

`edge-ai-sizer` budgets **three separate numbers** for every deployment:

1. **Active Compute & Bandwidth Floor** — per-token active parameters and effective memory bandwidth (`tok/s`).
2. **Resident Working Set (RAM / VRAM)** — always-active dense spine + resident routed experts + GQA KV cache vs. OS-usable RAM.
3. **On-Disk / Flash Footprint** — full stored binary size including mmap'd PLE tables and flash-streamed experts (OTA size, flash wear, cold-start I/O).

Zero third-party runtime dependencies. Python 3.10+ standard library only.

---

## Quickstart

```bash
# Install editable locally (zero runtime dependencies)
pip install -e .

# Or run directly without installing
python3 -m edge_ai_sizer --help
```

Four subcommands—every command supports `--json` for CI checks and scripting:

| Subcommand | Purpose |
| :--- | :--- |
| `edge-sizer list` | Show verified Dec 2026 hardware profiles & 2026 sparse/dense model presets |
| `edge-sizer check` | Inspect all 3 memory budgets, decode speed, and fit verdict (`--model` or custom `--params`) |
| `edge-sizer economics` | Run 12-month Edge BOM vs. Cloud API payback + optional RAM tier step-up tax (`--compare-hw`) |
| `edge-sizer matrix` | Render a hardware × model compatibility & decode-throughput matrix |

---

## Real CLI Output

### 1. Catalog (`edge-sizer list`)

```text
HARDWARE PROFILES (Dec 2026 List Pricing)
ID               RAM (Tot/Use)        BW   TDP  Dec-26 BOM  Pre-Jul  Change
---------------  -------------  --------  ----  ----------  -------  ------
wearable-4g         4 / 2.2 GB   25 GB/s    2W         $18        -       -
phone-12g          12 / 5.5 GB   68 GB/s    5W          $0        -       -
orin-nano-super     8 / 6.2 GB  102 GB/s   25W        $399     $249    +60%
orin-nx-16g         16 / 13 GB  102 GB/s   25W        $599        -       -
agx-orin-32g      32 / 26.5 GB  204 GB/s   40W      $1,799     $899   +100%
agx-orin-64g        64 / 54 GB  204 GB/s   45W      $2,999   $1,599    +88%
agx-thor-128g     128 / 112 GB  273 GB/s  130W      $5,499   $3,499    +57%
laptop-32g          32 / 22 GB  200 GB/s   28W          $0        -       -

2026 MODEL PRESETS (Active vs. Total Stored Parameters)
ID                 Arch     Active  Total  Ratio  Mechanism
-----------------  -------  ------  -----  -----  --------------------------------------------------------------
gemma4-e2b         PLE        2.3B   5.1B   2.2x  Per-Layer Embeddings (2.3B active / 5.1B stored)
gemma4-e4b         PLE        4.5B     8B   1.8x  Per-Layer Embeddings (4.5B active / 8.0B stored)
gemma4-26b-a4b     MOE        3.8B  25.2B   6.6x  MoE: 8 of 128 routed + 1 shared (3.8B active / 25.2B stored)
minicpm-v-35b-a3b  MOE        3.5B  35.2B  10.1x  MoE + Lookahead flash streaming (~3.5B active / 35.2B stored)
qwen4-35b-a3b      MOE+PLE    3.8B    56B  14.7x  MoE (35.5B) + N-gram PLE (20.5B) (~3.8B active / 56.0B stored)
dense-3b           DENSE        3B     3B   1.0x  Dense (3.0B active / 3.0B stored)
dense-8b           DENSE        8B     8B   1.0x  Dense (8.0B active / 8.0B stored)
dense-32b          DENSE       32B    32B   1.0x  Dense (32.0B active / 32.0B stored)
```

### 2. Three-Budget Check (`edge-sizer check --hw laptop-32g --model qwen4-35b-a3b --quant MIXED_Q3 --ctx 8`)

```text
edge-ai-sizer v0.1.0  |  Qwen4-35B-A3B on AI Laptop Unified Memory (32 GB, BYOD)
Config: MIXED_Q3 · 8K ctx · Arch=MOE+PLE · PLE offload=on · Resident MoE=100%
------------------------------------------------------------------------------
VERDICT [PASS]: STRONG ON-DEVICE FIT
  Fits with 5.0 GB headroom at ~47.4 tok/s (77% usable RAM, 25.0 GB on disk).

1. Active Compute & Memory-Bandwidth Floor
   Active params / tok : 3.8B (2.87 GB weights + 0.18 GB KV read/tok)
   Est. decode speed   : ~47.4 tok/s (eff. BW 144.0 GB/s)

2. Resident Working Set (RAM / VRAM)
   Dense spine         :   2.10 GB
   Resident MoE experts:  14.24 GB (100% of 33.5B routed)
   KV cache (8K ctx)   :   0.70 GB
   Total resident RAM  :  17.04 GB / 22.0 GB usable (+4.96 GB headroom)
   Utilization         : [######################......]  77.5%

3. On-Disk / Flash Footprint (OTA & Cold-Start I/O)
   Total stored binary :  25.05 GB (56B total, 14.7x active)
   Offloaded to flash  :   8.71 GB (mmap'd PLE / streamed experts)
```

### 3. Unit Economics & Jetson 32 GB → 64 GB Step-Up Tax

```bash
edge-sizer economics \
  --hw agx-orin-32g --model dense-32b --quant INT4 \
  --queries 300 --fleet 1000 --cloud-price 2.00 \
  --compare-hw agx-orin-64g
```

```text
UNIT ECONOMICS (12-Month Edge BOM vs. Cloud API)
Assumptions: 1,000 devices · 300 queries/day · 1,500 tok/query · $2.00/1M tok
Metric                                               Value
----------------------------------  ----------------------
Per-device Edge BOM (Dec 2026)                   $1,799.00
Per-device Cloud API / yr                          $328.50
Fleet Edge BOM (1,000 units)                        $1.80M
Fleet Cloud API / yr (1,000 units)              $328.5K/yr
Year-1 Net Savings (Cloud - BOM)                   -$1.47M
Year-2+ Annual Cloud Avoidance                  $328.5K/yr
Hardware BOM Payback                >5 yrs (Cloud cheaper)

MEMORY TIER STEP-UP TAX (agx-orin-32g -> agx-orin-64g)
Step-Up Metric                                             Value
-------------------------------------------  -------------------
Added RAM (Total / Usable)                     +32 GB / +27.5 GB
Dec 2026 Step-Up BOM / unit                          $1,200/unit
Marginal Cost per Added GB                             $37.50/GB
Pre-July 2026 Step-Up / unit                           $700/unit
Step-Up Tax Increase                         +$500/unit (+71.4%)
Fleet COGS Saved by Staying on agx-orin-32g               $1.20M
```

### 4. Hardware × Model Compatibility Matrix

```bash
edge-sizer matrix --quant MIXED_Q3 --ctx 8 \
  --models gemma4-e2b,gemma4-26b-a4b,minicpm-v-35b-a3b,qwen4-35b-a3b,dense-8b,dense-32b
```

```text
COMPATIBILITY & DECODE MATRIX  |  quant=MIXED_Q3 · ctx=8K · offload=default
Legend: OK = strong fit | ~ = tight RAM/latency | X = OOM or <6 tok/s

Hardware (Usable)            gemma4-e2b  gemma4-26b-a4b  minicpm-v-35b-a3b   qwen4-35b-a3b         dense-8b       dense-32b
----------------------  ---------------  --------------  -----------------  --------------  ---------------  --------------
wearable-4g (2.2G)      ~ 11.6t/s (64%)      X OOM 542%         X OOM 177%      X OOM 775%       X OOM 192%      X OOM 715%
phone-12g (5.5G)         OK 36t/s (26%)      X OOM 217%     OK 12t/s (71%)      X OOM 310%  ~ 11.2t/s (77%)      X OOM 286%
orin-nano-super (6.2G)   OK 56t/s (23%)      X OOM 192%     OK 20t/s (63%)      X OOM 275%   OK 18t/s (68%)      X OOM 254%
orin-nx-16g (13G)        OK 59t/s (11%)   ~ 29t/s (92%)     OK 20t/s (30%)      X OOM 131%   OK 18t/s (32%)      X OOM 121%
agx-orin-32g (26.5G)     OK 121t/s (5%)  OK 60t/s (45%)     OK 42t/s (15%)  OK 47t/s (64%)   OK 38t/s (16%)  ~ 9.7t/s (59%)
agx-orin-64g (54G)       OK 121t/s (3%)  OK 60t/s (22%)      OK 42t/s (7%)  OK 47t/s (32%)    OK 38t/s (8%)  ~ 9.7t/s (29%)
agx-thor-128g (112G)     OK 166t/s (1%)  OK 82t/s (11%)      OK 58t/s (3%)  OK 65t/s (15%)    OK 52t/s (4%)  OK 13t/s (14%)
laptop-32g (22G)         OK 122t/s (6%)  OK 60t/s (54%)     OK 43t/s (18%)  OK 47t/s (77%)   OK 38t/s (19%)  ~ 9.8t/s (71%)
```

---

## Formula Transparency

All sizing equations are first-order analytical bounds designed to match the web [Edge vs. Cloud AI Estimator](https://www.lawrencesu.com/tools/edge-estimator.html) and give architecture reviews an auditable baseline before silicon bring-up:

- **Parameter conservation:** `total_params_b = dense_params_b + moe_expert_b + ple_params_b`.
- **Uniform quantization (`FP16`, `INT8`, `INT4`):**
  - `FP16`: `2.00 B/param` (`kv_scale = 1.00`)
  - `INT8`: `1.05 B/param` (`kv_scale = 0.80`)
  - `INT4`: `0.55 B/param` (`kv_scale = 0.65`) — includes quantization group scale/zero-point overhead.
- **Mixed precision (`MIXED_Q3`):**
  - For sparse MoE models, protects the always-active dense spine (attention, routers, shared experts — `<4%` of weights) at `1.05 B/param` (8-bit) and compresses routed experts and PLE tables to `0.425 B/param` (~3.4-bit), cutting resident MoE weights **~16–18%** vs. uniform `INT4`.
  - For dense/PLE-only models, protects the top 4% sensitive core at 8-bit and compresses remaining weights to ~3.4-bit (emitting a quality-degradation warning on small dense checkpoints).
- **GQA KV cache:**
  - `kv_gb = ctx_k × (0.038 × kv_basis_params_b^0.55) × kv_scale × kv_gqa_factor`
  - `kv_basis_params_b` excludes PLE lookup tables (which do not add KV states). `kv_gqa_factor = 1.0` for dense/PLE models (exact match with the web Estimator) and `0.5` for late-2026 GQA/sliding-window sparse MoE models.
- **Bandwidth-bound decode throughput:**
  - `decode_tok_s = (bandwidth_gbs × bw_efficiency × offload_bw_factor) / max(0.25, active_weights_gb + 0.25 × kv_gb)`
  - `offload_bw_factor = 1.0` when all MoE experts reside in RAM, and `0.75` when routed experts stream from flash via Lookahead prefetch.
- **12-month Edge BOM vs. Cloud API payback:**
  - `cloud_per_dev_yr = ((queries_per_day × tokens_per_query × 365) / 1e6) × cloud_usd_per_1m_tokens`
  - `payback_months = 0` when `bom_usd == 0` (BYOD), else `bom_usd / (cloud_per_dev_yr / 12)`.

---

## Python Library Usage

```python
from edge_ai_sizer import compare_hardware_step_up, estimate_economics, estimate_sizing

sizing = estimate_sizing("orin-nx-16g", "gemma4-26b-a4b", quant="MIXED_Q3", context_k=8)
print(sizing.status, sizing.budgets.resident_total_gb, sizing.budgets.decode_tok_per_sec)

step_up = compare_hardware_step_up("agx-orin-32g", "agx-orin-64g", fleet_size=1000)
print(f"Step-up tax: ${step_up.current_step_up_usd:,.0f}/unit (${step_up.fleet_step_up_usd:,.0f} fleet)")

econ = estimate_economics(
    "phone-12g", "minicpm-v-35b-a3b", quant="INT4", queries_per_day=50, fleet_size=100_000
)
print(econ.to_dict()["unit_economics"])
```

---

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

---

## Links & Sources

- **Website:** [lawrencesu.com](https://www.lawrencesu.com/)
- **Interactive Web Estimator:** [lawrencesu.com/tools/edge-estimator.html](https://www.lawrencesu.com/tools/edge-estimator.html)
- **Field Notes & Essays:** [lawrencesu.com/writing/](https://www.lawrencesu.com/writing/)

All hardware pricing and model architecture figures come from dated public specifications (NVIDIA Embedded FAQ, CNX Software, Google Gemma 4 / LiteRT-LM releases, OpenBMB MiniCPM-V 4.7, Hugging Face Qwen 4). Licensed under [MIT](LICENSE).
