# blueprinter

blueprinter generates electrical substation designs as programs in a small domain-specific language (DSL). A structured request goes in: voltages, bus arrangements, numbers of lines, transformers and feeders, ratings and a reliability target. A program of actions such as `ADD_BUS`, `ADD_BREAKER` and `CONNECT` comes out. A grammar constrains decoding so that the output is always a well-formed program.

The model is a 1.06-million-parameter transformer decoder with cross-attention to the request, trained from scratch on synthetic designs. On 500 held-out test requests, with greedy decoding and no repair:
- 99.2% of outputs are complete, grammatical programs;
- 79.2% pass every engineering design rule;
- 78.4% match the reference design exactly.

## Status

| Part | State |
| --- | --- |
| Request → design model | Working; trained checkpoint in `models/` |
| Grammar-constrained decoding | Working |
| DSL parser and validator (`src/dsl/`) | Working |
| Design-rule checker | Working; judges any design against its request |
| Requirements-driven design (next stage) | Specified, not built; see [What's next](#whats-next) |
| DSL → physical layout and single-line diagram | Not built; planned as a separate layer |

## Quick start

Requires Python 3.10 or later (tested on 3.14).

```bash
git clone https://github.com/gordoncd/blueprinter.git
cd blueprinter
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/generate.py examples/intent.json --out blueprint.dsl
```

This prints the generated program and writes it to `blueprint.dsl`.

To rebuild everything from scratch:

```bash
python scripts/data/corpus_generator.py   # 10,000 designs -> data/corpus.jsonl (about a minute)
python scripts/train.py                   # writes models/blueprinter.pt (about 3.5 hours on a laptop CPU)
python scripts/evaluate.py                # test-set metrics -> results/ (about 20 minutes)
python scripts/plot_results.py            # figures -> docs/figures/ (needs matplotlib)
pytest
```

## Example

The input is a held-out test request ([`examples/intent.json`](examples/intent.json)): a 138/13.8 kV station with a ring bus on the high side and main-tie-main switchgear on the low side.

```json
{
  "kv_in": "138kv", "kv_out": "13.8kv", "hv_scheme": "RING_BUS", "lv_scheme": "MAIN_TIE_MAIN",
  "num_lines": "2", "num_transformers": "2", "num_feeders": "2", "rated_MVA": "50mva",
  "percentZ": "10percentZ", "hv_interrupting_kA": "31.5kA", "feeder_thermal_A": "1200A",
  "line_length_km": "20km", "reliability_target": "N_1"
}
```

The model writes a 44-statement program ([`examples/blueprint.dsl`](examples/blueprint.dsl)) that matches the reference design exactly. It begins:

```
ADD_BUS id=bus100, kv=138
...
ADD_LINE id=line701, kv=138, kind=OHL, length_km=20, thermal_A=600
ADD_TRANSFORMER id=transformer601, kind=TWO_WINDING, kv_in=138, kv_out=13.8, tert_kv=13.8, rated_MVA=50, vector_group="Dyn1", percentZ=10
ADD_DISCONNECTOR id=disconnector501, kv=138, kind=CENTER_BREAK, continuous_A=1200
ADD_BREAKER id=breaker201, kv=138, interrupting_kA=31.5, kind=SF6, continuous_A=1200
ADD_DISCONNECTOR id=disconnector502, kv=138, kind=CENTER_BREAK, continuous_A=1200
CONNECT series=[bus100, disconnector501, breaker201, disconnector502, bus101]
...
```

Ratings in the program are worked out, not copied from the request. Examples:
- The 13.8 kV main breakers are 3000 A, the next standard rating above 125% of one transformer's full-load current.
- The low-side interrupting rating comes from the fault current of one 50 MVA, 10% transformer, because the tie is normally open.

## How it works

**Action language.** The vocabulary is the language itself: 392 tokens for actions (`ADD_BREAKER`), parameter names (`kv=`), values (`138kv`, `31.5kA`), component ids (`breaker201`) and list punctuation. The actions and their parameters are listed in [docs/actions.md](docs/actions.md).

**Data.** There are no public datasets of substation designs in this form, so training data comes from a rule-based generator.
- **Bus arrangements:** five high-side arrangements and three low-side ones.
- **Equipment:** lines, transformers, breakers, disconnectors, couplers and feeders.
- **Ratings:** computed from load and fault current.
- **Coverage:** every request has exactly one correct design, and every generated design passes its own checks.

The rules are in [docs/data_generation.md](docs/data_generation.md).

**Model** ([`src/specgen/model.py`](src/specgen/model.py)). Each request field becomes one value token (for example `138kv` or `RING_BUS`). It is embedded with the same table as the output tokens, plus a learned slot embedding. A 4-layer decoder (width 128, 4 heads) runs causal self-attention over the program so far and cross-attention over the request. Because request values and output values share embeddings, the model can copy values straight from the request.

**Grammar** ([`src/specgen/grammar_enforcer.py`](src/specgen/grammar_enforcer.py)). An incremental state machine gives the set of legal next tokens at every position. It follows the DSL grammar: parameter order, value types, list syntax, and `EMIT_SPEC` at the end. It also enforces two declaration rules:
- an `ADD_*` statement must declare the next unused id of its own type;
- `CONNECT` may only reference ids already declared.

Together these fix about 48% of the tokens in a design. The grammar is used in two places:
- **Training:** the loss is cross-entropy plus 0.1 × the probability the model assigns to tokens the grammar forbids.
- **Generation:** forbidden tokens are masked at every step. Outputs are not repaired afterwards, so every reported number reflects what the model produced.

**Checker** ([`check_design`](src/specgen/designs.py)). It judges a finished design against its request, without knowing how the reference was built. It checks:
- equipment counts and transformer data;
- voltage consistency along every connection;
- breaker interrupting and continuous ratings, and breaker type;
- disconnectors on both sides of every breaker at air-insulated voltages;
- line ampacity;
- that every item is connected, and every bus is fed from a line.

## Results

These are results on the held-out test set: 500 requests that never appear in training (the corpus is split by request, 90/5/5). Decoding is greedy, with no repair. The numbers come from `python scripts/evaluate.py`; the figures and examples of errors are in [docs/results.md](docs/results.md).

| Metric | With grammar mask | Without mask |
| --- | --- | --- |
| Complete, grammatical program | 496/500 (99.2%) | 426/500 (85.2%) |
| Parses and passes the DSL validator | 477/500 (95.4%) | 420/500 (84.0%) |
| Passes every engineering design rule | 396/500 (79.2%) | 374/500 (74.8%) |
| Exact match to the reference design | 392/500 (78.4%) | 372/500 (74.4%) |

![Effect of the grammar mask](docs/figures/grammar_mask.png)

How to read this:
- **The grammar mask guarantees a well-formed program; it cannot guarantee a good design.** Without the mask, 15% of outputs never become a complete program. With it, 99% do, and 4.4 points more designs pass the design rules.
- **Errors are bookkeeping slips near the end of long designs.** Typical slips are a breaker declared but never connected, one feeder too many, or a missing disconnector. In the median failing design, the first difference from the reference comes 96% of the way through. Values copied from the request are almost always right.
- **Larger stations fail more often.** Exact match is about 92% for designs under 55 statements and 53% above 70. The weakest classes are those with a sectionalized low-side bus (69 kV and above), which are both the largest designs and the rarest in the corpus.

![Exact match by design size](docs/figures/by_length.png)

## Limitations

- **All data is synthetic, from one generator.** The test set comes from the same generator, so these numbers measure how well the model learned the generator's rules, not how it would do on real stations.
- **The rule-based generator already gets every request in this corpus right**, because each request fully specifies its design. On this task the model reproduces rules that exist in code. The next stage is designed to remove that limitation.
- **The design rules are simplified and have not been reviewed by a power engineer.** There is no source impedance, X/R ratio, protection, grounding or station service. The simplifications are listed in [docs/data_generation.md](docs/data_generation.md).
- **No physical layout or diagram** is produced.

## What's next

The next stage changes the task so that a learned model is actually needed.
- **Requirements, not designs.** Requests state only what a station must achieve: load, lines, feeders, fault limits and reliability criteria. The model chooses the arrangement, the transformers, where breakers go and the ratings.
- **A judge, not an answer key.** Many designs can meet a request, so a judge checks each one. It applies the design rules, a failure analysis based on the planning events in NERC TPL-001-5.1, and a cost model based on MISO's transmission cost-estimation guide.
- **Comparison with search.** The model is trained on judged designs, improved by rounds of self-training against the judge, and compared with standard arrangements (USDA RUS Bulletin 1724E-300) and with search methods under equal time budgets.
- **Success criteria fixed in advance.** At least 98% valid designs, and cheaper designs than local search at equal time.

## Repository layout

```
├── data/splits.json            train/val/test indices (split by request; rebuilt if the corpus changes)
├── docs/                       action language, data generation rules, results and figures
├── examples/                   example request and generated program
├── models/blueprinter.pt       trained checkpoint
├── results/evaluation.json     test-set metrics
├── scripts/                    train, generate, evaluate, plot_results, data/corpus_generator
├── src/dsl/                    DSL grammar (Lark), parser and validator
├── src/specgen/                vocabulary, grammar, design generator and checker, model, data loading
└── tests/
```

The corpus (`data/corpus.jsonl`, about 50 MB) is not committed; `scripts/data/corpus_generator.py` rebuilds it exactly from its seed.
