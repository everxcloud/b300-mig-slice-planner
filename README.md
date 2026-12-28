# b300-mig-slice-planner

Which NVIDIA B300 288GB slice fits your model, and when a slice stops being the cheap option. A small Python planner and the price data it uses, read on 28 December 2026.

## The short answer

- A **MIG 1g.34gb** slice (34 GB, $1.75/h) is the cheapest way onto a B300 for a model up to about 8B parameters in BF16 or about 20B in FP8.
- A **MIG 3g.135gb** slice (135 GB, $4.62/h) holds a 70B model in FP8 with room for the KV cache, for 60% of the full-card price.
- Per gigabyte of memory, small slices cost more: $0.0515 per GB-hour for 1g.34gb, $0.0342 for 3g.135gb, $0.0267 for a whole card. If you would rent two 3g slices (2 x $4.62/h), one full B300 ($7.70/h) is cheaper and gives you 288 GB in one piece.

Marketplace prices are listings set by independent suppliers, and slices come and go as suppliers list them; check the live B300 page (link at the end) before you plan a job around one. The Premium B300 (hosted by EverXCloud) was available at the time of reading at $13.66/h for one GPU and $9.90/h per GPU on an 8-GPU node.

## Prices used

Read from the public EverXCloud price feed (`https://everxcloud.ai/pricing.json`) on 2026-12-28 at 00:02 UTC. Full rows, including regions, are in `b300-offers-2026-12-28.csv`.

| Option | Memory | On-demand $/h | Interruptible from $/h | $ per GB-hour |
|---|---|---|---|---|
| MIG 1g.34gb slice, Marketplace | 34 GB | 1.75 | 1.17 | 0.0515 |
| MIG 2g.67gb slice, Marketplace | 67 GB | 2.70 | 1.81 | 0.0403 |
| MIG 3g.135gb slice, Marketplace | 135 GB | 4.62 | 3.10 | 0.0342 |
| Full B300 288GB, Marketplace | 288 GB | 7.70 | n/a | 0.0267 |
| Full B300 288GB, Premium, 1 GPU | 288 GB | 13.66 | 8.41 | 0.0474 |
| Full B300 288GB, Premium, 8-GPU node | 288 GB per GPU | 9.90 per GPU | 8.35 per GPU | 0.0344 |

Marketplace offers come from independent suppliers who set their own price; Premium machines are hosted by EverXCloud. The two tiers are priced separately and should not be averaged.

## Use it

```bash
python3 plan.py 70 fp8          # 70B model in FP8
python3 plan.py 8 bf16          # 8B model in BF16
python3 plan.py 32 fp8 --headroom 0.6 --hours 200
```

Output for a 70B FP8 model kept 100 hours (`python3 plan.py 70 fp8 --hours 100`):

```
Needs about 91 GB (70B fp8, +30% headroom)
  MIG 3g.135gb slice (Marketplace)                 135 GB  $ 4.62/h  $0.0342/GB-h  $462 for 100 h  (interruptible $3.10/h)
  Full B300 288GB (Marketplace)                    288 GB  $ 7.70/h  $0.0267/GB-h  $770 for 100 h
  Full B300 288GB (Premium, 8-GPU node, per GPU)   288 GB  $ 9.90/h  $0.0344/GB-h  $990 for 100 h  (interruptible $8.35/h)
```

The script lists every option that fits, smallest first, so the first line is the cheapest fit and the next lines show what more memory would cost.

## How the memory estimate works

`needed GB = parameters (billions) x bytes per parameter x (1 + headroom)`

- Bytes per parameter: 2 for BF16/FP16, 1 for FP8/INT8, 0.5 for FP4/INT4.
- Headroom (default 30%) covers the KV cache, activations and the CUDA context. Long contexts and large batches need more: a 70B model serving many 32k-token requests can need 50 to 100% headroom. Raise `--headroom` until the estimate matches what your server reports.

What fits where with the default headroom:

| Model | Precision | Needs about | Smallest option |
|---|---|---|---|
| 8B | BF16 | 21 GB | 1g.34gb |
| 14B | FP8 | 18 GB | 1g.34gb |
| 32B | FP8 | 42 GB | 2g.67gb |
| 32B | BF16 | 83 GB | 3g.135gb |
| 70B | FP8 | 91 GB | 3g.135gb |
| 70B | BF16 | 182 GB | full card |
| 120B | FP8 | 156 GB | full card |

## Four things the price table does not tell you

1. **A slice is isolated, not just smaller.** MIG gives each slice its own memory and compute partition, so a neighbour's job cannot slow yours or read its memory. That is the point of MIG compared with time-sliced sharing, where processes compete for the same GPU.
2. **Compute scales with the slice.** A 3g slice has roughly three sevenths of the card's compute. For a latency-sensitive endpoint, a slice that fits in memory can still be too slow at your batch size: measure tokens per second on your own prompts before you commit to a month.
3. **Slices do not combine.** Two 2g.67gb slices are not a 134 GB GPU. A model that needs 100 GB has to fit in one slice (3g.135gb) or one full card; tensor parallelism across MIG slices is not supported.
4. **Interruptible is a different contract.** The interruptible prices are lower ($1.17/h for 1g.34gb against $1.75/h on demand) because the machine can be taken back. Use them for batch jobs that checkpoint, not for an endpoint with users waiting.

## Break-even rules from today's prices

- Three 1g.34gb slices ($5.25/h) cost more than one 3g.135gb slice ($4.62/h): if you need three small isolated jobs and they can share, the bigger slice wins.
- Two 2g.67gb slices ($5.40/h) cost more than one 3g.135gb ($4.62/h).
- Two 3g.135gb slices (2 x $4.62/h) cost more than a full Marketplace B300 ($7.70/h). Once you need more than about 60% of the card, rent the card.

## Files

- `plan.py`: the planner (no dependencies, Python 3.8+).
- `b300-offers-2026-12-28.csv`: every B300 offer in the feed at read time, with tier, region, on-demand and and interruptible price.

## Data and licence

Prices: EverXCloud public price feed, read 2026-12-28 00:02 UTC; they change when suppliers update their listings. Memory rule of thumb: arithmetic, not a benchmark. Code: MIT. Data: CC BY 4.0.

## Links

- B300 288GB page with live prices and what is available now: https://everxcloud.ai/en/gpu/b300-288gb?utm_source=github&utm_medium=parasite&utm_campaign=ps-mig-b300
- To compare with other clouds: GPU Ledger's independent B300 page lists 17 providers, EverXCloud among them, with a median of $9.70 per GPU-hour when read on 28 Dec 2026: https://gpuledger.dev/gpus/b300/
- If you are comparing Blackwell Ultra systems, the GB300 NVL 288GB page has the same 288 GB per GPU with a Grace CPU attached: https://everxcloud.ai/en/gpu/gb300-nvl-288gb?utm_source=github&utm_medium=parasite&utm_campaign=ps-mig-b300

Maintained by EverXCloud, an on-demand GPU marketplace. Corrections welcome as issues.
