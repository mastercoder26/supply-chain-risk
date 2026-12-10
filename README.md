# Supply Chain Risk — Monte Carlo disruption modelling, mitigation strategies, and a GNN criticality surrogate

A research-grade simulation study of disruption risk in a multi-tier supply chain:

1. a synthetic 6-tier supply network (raw-material suppliers → component makers → tier-1
   module suppliers → assemblers → distribution centres → markets) is simulated weekly over
   one year under supplier outages, transport-lane failures, regionally correlated
   catastrophic events (Gaussian copula), stochastic demand and commodity-price fluctuation;
2. Monte Carlo (20,000 scenarios per strategy, vectorised NumPy) yields profit-loss
   distributions, VaR95/CVaR95, and the disruption-caused loss isolated by replaying every
   scenario with identical demand/price paths but no outages;
3. four mitigation strategies — dual sourcing, safety stock, regional diversification,
   capacity-reserve contracts — each with an explicit cost, are compared on the same random
   numbers;
4. a directed GraphSAGE network (PyTorch Geometric) is trained on 480 simulated networks to
   predict node criticality (expected profit loss when a node fails) from structural features
   alone, and evaluated against betweenness, PageRank, degree and throughput baselines on 120
   held-out networks.

All numbers below are outputs of the committed full run (`results/metrics.json`,
wall time 10.1 min on an Apple M3 Pro, CPU, 4 torch threads). Nothing is hardcoded.

![Dashboard](results/dashboard.png)

## Model

### Network generation (`src/supply_chain_risk/network.py`)

Random DAGs with 6 tiers. Every non-raw node needs one unit of each of its *input families*
per unit of output (Leontief bill of materials); suppliers inside a family are substitutes
with nominal allocation shares (55% of families are single-sourced). Nodes carry a region
(East Asia / SE Asia / Europe / N. America), capacity slack (10–40% over nominal flow),
production cost, inventory cover and a weekly outage hazard. Edges are transport lanes with
mode-dependent lead time, cost and failure rate (sea 5 wk / air 1 wk / rail 3 wk / truck 1 wk).
The focal network has 35 nodes, 46 lanes; training networks vary from 24 to 44 nodes.

### Weekly flow dynamics (`simulator.py`)

Per week, vectorised over all scenarios:

1. in-transit shipments arrive into input-family buffers;
2. nodes produce `min(effective capacity, base-stock target, scarcest input family)`;
   markets sell `min(demand, shelf stock)` and unmet demand is **lost** (with a penalty);
3. every input family orders up to its inventory-position target (cover weeks × throughput
   + pipeline), split among the family's *currently available* suppliers by allocation
   share — so volume automatically re-routes when a supplier or lane fails;
4. suppliers ship pro-rata from on-hand stock into lane pipelines (lead times 1–5 weeks).

### Shocks (`shocks.py`)

- **Supplier outages**: weekly Bernoulli onsets (tier-dependent hazard 0.05–0.3%/wk),
  Weibull(k = 1.3, scale = 5 wk) durations; a down node neither produces nor ships.
- **Lane failures**: mode-dependent hazards, shorter Weibull durations.
- **Regional events**: correlated across regions by a **Gaussian copula** (Li 2000);
  an event in a region hits each node there with probability 0.5, latched for the event duration.
- **Demand**: AR(1) log-normal per market, CV 15%, cross-market correlation 0.3 via a common factor.
- **Commodity price**: GBM index (20% annual vol) multiplying raw-material cost; selling price fixed.

### Economics

`profit = revenue − production cost − transport − expediting (25% of item value on shipments
above 125% of nominal lane flow) − stockout penalty (30% of price per lost unit) − holding
(25%/yr of inventory value) − reserve-contract exercise premium + terminal inventory change
− fixed mitigation fees`. Selling price is a 25% markup over the demand-weighted landed cost
of the baseline network and is held fixed across strategies.

## Method

- **Monte Carlo**: 20,000 scenarios per strategy in chunks of 2,500; every lane/node/region
  draws from a key-seeded stream so all strategies see **common random numbers** (verified in tests).
- **Risk metrics**: loss = profit in a disruption-free reference year − scenario profit.
  VaR95 is the empirical 95% quantile; CVaR95 uses the Rockafellar–Uryasev tail-mean form
  (validated against analytic normal/exponential cases in tests). The *disruption-caused* loss
  is isolated per scenario by subtracting a paired replay without outages.
- **Criticality**: expected profit loss when a node (or lane) is forced down for 6 weeks
  starting week 10, estimated with 1,000 paired scenarios per target on the focal network —
  impact given failure, in the spirit of Simchi-Levi et al. (2014).
- **Strategy targeting**: the top-5 critical *supplier-side* nodes (raw → assembler tiers)
  of the focal network: `A2, A1, A3, T5, T7`.
- **GNN surrogate** (`gnn.py`): GraphSAGE with separate upstream/downstream aggregators and
  jumping-knowledge readout, 4 layers × hidden 64, trained (MSE, Adam, early stopping on
  validation Spearman) on 480 networks labelled by forced-outage Monte Carlo
  (160 scenarios/node). Evaluation on 120 held-out networks: per-graph Spearman ρ and top-10
  precision vs centrality baselines. Baselines computed on structure only; ties handled by
  expected precision under uniform tie-breaking.
- **Cascade** (`cascade`): the most critical tier-1 node (`T5`) is forced down for 8 weeks
  from week 4; mean weekly demand fulfilment over 5,000 scenarios per strategy.

## Results

### Focal network

Annual revenue $58.78M; disruption-free-year profit $9.25M. Most critical nodes overall are
distribution centres (`D4` $1.12M/yr impact, `D3` $0.72M, `D2` $0.57M) followed by assembler
`A2` ($0.43M) — single points of failure between the network and specific markets. A few
redundant upstream nodes show small *negative* impacts (down to −$36k): their volume re-routes
to cheaper substitutable suppliers and inventory holding drops, an honest model artefact of
cost-heterogeneous substitutes, kept as-is.

### Strategy comparison (20,000 scenarios each, common random numbers)

Losses in $M/yr. "Total" = vs baseline disruption-free year; "disruption" = vs the same
scenario without outages (paired). RAP = risk-adjusted profit `E[P] − 0.5·(CVaR95 − E[loss])` on total loss.

| strategy | mitigation cost | E[profit] | E[loss] tot | VaR95 tot | CVaR95 tot | RAP | E[loss] dis | VaR95 dis | CVaR95 dis | fill rate |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 0.000 | 8.586 ± 0.008 | 0.665 | 2.609 | 3.263 | 7.287 | 0.586 ± 0.004 | 1.747 | 2.403 | 99.14% |
| dual sourcing | 0.965 | 7.629 | 1.623 | 3.530 | 4.172 | 6.354 | 0.578 | 1.628 | 2.290 | 99.26% |
| safety stock | 1.163 | 7.465 | 1.787 | 3.695 | 4.334 | 6.192 | 0.544 | 1.596 | 2.254 | 99.26% |
| regional diversif. | 2.243 | 6.415 | 2.837 | 4.724 | 5.422 | 5.122 | 0.512 | 1.592 | 2.295 | 99.17% |
| capacity reserve | 0.656 | 7.983 | 1.268 | 3.166 | 3.814 | 6.711 | 0.533 | 1.571 | 2.236 | 99.24% |

Findings:

- Disruptions cost the baseline chain **$0.586M/yr in expectation ≈ 6.8% of expected profit**,
  with a heavy tail (CVaR95 $2.40M). McKinsey Global Institute (2020) estimates companies lose
  on average 42% of one year's earnings per decade (≈4.2%/yr) to supply-chain shocks — the
  model's figure is the same order of magnitude.
- All four mitigations reduce the disruption tail (CVaR95 down 5–7%, expected disruption loss
  down 1–13%), but **none pays back its cost in expected profit** at this network's disruption
  rates: expected disruption loss is small precisely because severe events are rare. Capacity
  reserve is the most cost-efficient (cost $0.66M, best risk-adjusted profit among mitigations),
  regional diversification the least ($2.24M/yr, dominated). Mitigation here is insurance —
  the decision hinges on risk aversion, which is why we report the mean-CVaR criterion.
- Average fulfilment rises from 99.14% to ~99.25% and the 5th-percentile fill rate from 96.1%
  to ~96.4% under the three cheapest mitigations.

### Cascade after an 8-week outage of tier-1 supplier T5

Weekly fulfilment dips to a minimum of **97.2% (baseline)** at week 18 after disruption start —
long after the outage ends, as depleted buffers refill — and recovered fulfilment is visibly
better under mitigation: dual sourcing 99.06%, safety stock 99.05%, capacity reserve 99.03%.
Cumulative lost fulfilment over the year falls from 52.8 to 38.1–39.2 %-weeks (−26 to −28%).
Regional diversification barely helps (97.4% minimum): it moves nodes but offers no extra
capacity or redundancy *during* a forced outage of this particular node.

### GNN criticality surrogate vs centrality baselines (120 held-out graphs, mean ± std)

| method | Spearman ρ | top-10 precision |
|---|---|---|
| **GNN (directed GraphSAGE)** | **0.816 ± 0.098** | **0.819 ± 0.103** |
| PageRank (material-flow direction) | 0.683 ± 0.145 | 0.728 ± 0.114 |
| betweenness | 0.587 ± 0.148 | 0.637 ± 0.124 |
| degree | 0.402 ± 0.226 | 0.547 ± 0.128 |
| PageRank (reversed) | 0.171 ± 0.165 | 0.446 ± 0.118 |
| throughput (volume) | 0.125 ± 0.208 | 0.398 ± 0.141 |

On the focal network the GNN reaches ρ = 0.714 against the Monte Carlo criticality and its
**top-5 is exactly the MC top-5** (`D4, D3, D2, A2, D5`). Inference costs ~1.3 ms/graph on CPU
vs ~470 ms for the Monte Carlo labelling pass (~370× speedup, before parallelisation). Pure
topology heuristics miss what the GNN exploits: buffer cover, capacity slack, single-sourcing,
lead times and hazard rates. A decision-value check targeting capacity reserves by each ranking
(expected profit / disruption CVaR95, $M): MC-targeted 7.98/2.24, GNN-targeted 7.83/2.26,
betweenness-targeted 7.86/2.24 — GNN targeting is within $0.16M/yr of the MC oracle.

## Input assumptions and sources

Inputs are modelling assumptions, not measurements; literature anchors:

| assumption | value | source / rationale |
|---|---|---|
| disruption frequency | node outage onsets 0.05–0.3%/wk (one per 6–38 yr per node, more at chain level) | order-of-magnitude consistency with McKinsey Global Institute (2020): month-long disruptions every ~3.7 yr per chain |
| outage duration | Weibull k = 1.3, scale 5 wk (mean ≈ 4.6 wk) | random recovery times as in Snyder et al. (2016); shape from McKinsey duration-frequency mix |
| regional co-movement | Gaussian copula, ρ = 0.5 within Asia / 0.3 EU–US / 0.1 cross | copula approach to correlated rare events (Li 2000); geographic clustering assumption |
| holding cost | 25%/yr of inventory value | Silver, Pyke & Thomas (2017): typical carrying charges 15–35%/yr |
| base-stock policy | order-up-to inventory position, cover 0.5–3 wk + pipeline | standard (s,S)-style echelon policy, Silver et al. (2017) |
| stockout penalty | 30% of unit price per lost unit | shortage/goodwill cost assumption (Silver et al.) |
| expediting premium | 25% of item value above 125% of nominal lane flow | assumption (emergency freight premium) |
| commodity volatility | 20%/yr, zero drift | diversified materials basket assumption |
| demand | CV 15%, AR(1) φ = 0.5, cross-market ρ = 0.3 | assumption; stationary log-normal noise |
| markup | 25% over demand-weighted landed cost | yields ~15% operating margin in the calm year |
| dual sourcing | backup takes 30% share, +5% unit premium, fixed fee 1% of annual family flow value | 70/30 splits common in practice; fee/premium assumptions |
| safety stock | +4 weeks input cover at customers of critical nodes | one month of extra buffer |
| regional diversification | relocate to lowest-risk region, +12% production cost, fee 1% of annual output value | reshoring cost-premium assumption |
| capacity reserve | 60% of nominal output at contract manufacturer, 2-wk activation lag, fee 8%/yr of reserved value-added, +30% exercise premium | backup-capacity contract assumption |
| risk aversion λ | 0.5 in the mean-CVaR criterion | reporting choice |
| criticality definition | expected loss given failure (impact), not probability-weighted | Simchi-Levi, Schmidt & Wei (2014, HBR) |

References: McKinsey Global Institute (2020) *Risk, resilience, and rebalancing in global value
chains*; Simchi-Levi, Schmidt & Wei (2014) *From superstorms to factory fires*, Harvard Business
Review 92(1); Snyder et al. (2016) *OR/MS models for supply chain disruptions: a review*, IIE
Transactions 48(2); Silver, Pyke & Thomas (2017) *Inventory and Production Management in Supply
Chains*, CRC Press; Li (2000) *On default correlation: a copula function approach*, Journal of
Fixed Income 9(4); Rockafellar & Uryasev (2000) *Optimization of conditional value-at-risk*,
Journal of Risk 2(3); Hamilton, Ying & Leskovec (2017) *Inductive representation learning on
large graphs* (GraphSAGE), NeurIPS; Fey & Lenssen (2019) *Fast graph representation learning
with PyTorch Geometric*, ICLR RLGM workshop.

## Reproduce

```bash
# Python 3.12 environment (the committed run used /tmp/projects1-venv)
pip install torch==2.15.0 numpy==2.5.5 scipy==1.18.1 networkx==3.7 torch_geometric==2.8.1 matplotlib==3.11.2 pytest

python experiments/run_all.py              # full run (~10 min on Apple M3 Pro CPU) -> results/
python experiments/run_all.py --quick      # smoke-test sized run (< 1 min)
python experiments/run_all.py --device cpu # explicit device (default: auto cuda->mps->cpu)
python -m pytest -q                        # 40 tests
```

The committed results were produced with `--device cpu` (CPU is faster than MPS for this small
model; the machine's GPU was also in use). `run_all` writes `results/metrics.json` (full raw
data: seeds, versions, hardware, wall time, per-scenario profits), `results/chart_data.json`
(6 panels per the shared chart contract) and renders `results/dashboard.png` via the verbatim
shared renderer `scripts/render_dashboard.py`. Seeds: master 20260; per-stage seeds are
recorded in `metrics.json`.

## Repository layout

```
src/supply_chain_risk/
  config.py      frozen dataclasses with every assumption        network.py     multi-tier network generator
  compiled.py    array compilation of flows/capacities/values    shocks.py      copula, outages, demand, GBM
  simulator.py   vectorised weekly flow simulation               risk.py        VaR/CVaR estimators
  montecarlo.py  chunked MC drivers, criticality, cascades       strategies.py  the 5 mitigation strategies
  features.py    GNN node features                               dataset.py     MC-labelled graph dataset
  centrality.py  baselines + ranking metrics                     gnn.py         directed GraphSAGE + training
  charts.py      chart_data.json assembly                        pipeline.py    experiment stages
  runtime.py     device/versions/rounding helpers
experiments/run_all.py   single entry point     scripts/render_dashboard.py  verbatim shared renderer
tests/                   40 pytest tests        results/                     committed run artefacts
```

## Testing

40 tests pass (`python -m pytest -q`, ~13 s): deterministic steady-state and flow conservation
(node/lane/slot balances), inventory non-negativity under 20× stress hazards, VaR/CVaR against
analytic normal/exponential cases, Gaussian-copula joint exceedance vs the bivariate-normal
orthant probability, Weibull/GBM/demand moments, common-random-number keying across strategies,
strategy cost accounting (reserve fee exact; safety-stock holding cost exact to 1e-6; share
sums preserved), GNN forward shapes and training-loss decrease, centrality tie handling, and a
quick end-to-end smoke test of `run_all` including chart-contract validation.

## Limitations

- **Synthetic networks**: no public dataset was used; the generator is stylised (single
  product family, one-unit Leontief BOM, 4 regions). Absolute dollar figures are
  scale-dependent; ratios and rankings are the robust outputs.
- **Lost sales, no backlog**; fixed selling price (no price pass-through of commodity or
  scarcity); transport capacity unlimited.
- **One-year horizon**: long-tail events rarer than ~1/decade are under-sampled even at 20k
  scenarios; terminal inventory valuation partially compensates end effects.
- **MC label noise**: criticality labels carry Monte Carlo error. On the focal network the
  standard error is ≈0.5–1% of the impact for the most critical nodes (median SE/mean 2.8%
  across all supply nodes), but
  since half the nodes have impacts below 0.035% of annual revenue, noise is comparable to the
  signal for the bulk of the ranking — this caps achievable ranking fidelity, and the GNN
  partly learns the noise floor.
- **Impact-not-risk targeting**: strategies target high-impact nodes regardless of their
  failure probability (Simchi-Levi-style exposure), which over-weights rare-but-severe nodes.
- **Mean-CVaR criterion with λ = 0.5** is a reporting choice; other risk attitudes reorder
  strategies.
- No parallelisation beyond NumPy/torch threading (4 threads), per project constraints.

## Deviations from the original spec

- Panel (e) shows six methods rather than four: PageRank is reported in **both** edge
  directions (they differ hugely: 0.68 vs 0.17 Spearman) plus a throughput-volume baseline.
- Panel (c) shows the **disruption-caused** loss (paired scenarios without outages) rather
  than total loss, because commodity-price noise dominates the unpaired tail and would hide
  the strategies' effect; total-loss figures are all in `metrics.json` and the cost side is
  panel (d).
- Strategies target the top-5 critical *supplier-tier* nodes (raw → assembler): dual sourcing
  and capacity-reserve contracts are supplier-side instruments and cannot cover the most
  critical nodes overall (the distribution centres). Panel (a) still flags the true top-5.
- 20,000 scenarios per strategy are used (spec minimum 10,000) — the full run still finishes
  in ~10 minutes, well inside the time budget.
- `--device cpu` was used for the committed run (allowed override); auto selection remains
  cuda → mps → cpu.
