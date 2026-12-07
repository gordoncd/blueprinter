# blueprinter

blueprinter generates electrical substation designs as programs in a small domain-specific language (DSL). A structured intent (voltages, number of transformers, ratings, reliability target) goes in; a sequence of actions such as `ADD_BUS`, `ADD_TRANSFORMER` and `CONNECT` comes out. A grammar can constrain decoding so that the output is always a well-formed program.

The model is a 313k-parameter transformer decoder with cross-attention to the intent, trained from scratch on synthetic data.

## Status

| Part | State |
| --- | --- |
| Intent → action sequence model | Working; trained checkpoint in `models/` |
| Grammar-constrained decoding | Working |
| DSL parser and validator (`src/dsl/`) | Working for the statements the corpus uses |
| Text prompt → intent (via a general LLM) | Not built |
| DSL → single-line diagram renderer | Not built |

## Quick start

Requires Python 3.10 or later (tested on 3.14).

```bash
git clone https://github.com/gordoncd/blueprinter.git
cd blueprinter
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python scripts/generate.py examples/intent.json --out blueprint.dsl
```

This prints the generated DSL program and writes it to `blueprint.dsl`. To retrain and re-evaluate (about 15 minutes on a laptop CPU):

```bash
python scripts/train.py        # writes models/blueprinter.pt
python scripts/evaluate.py     # writes results/evaluation.json and results/test_outputs.json
pytest
```

## Example

Input, a held-out test intent the model never saw in training ([`examples/intent.json`](examples/intent.json)):

```json
{
  "kv_in": ["69kv"], "kv_out": ["13.8kv"], "num_transformers": "2",
  "rated_MVA": "300mva", "percentZ": "6percentZ",
  "hv_interrupting_kA": "40kA", "feeder_thermal_A": "10A", "reliability_target": "REDUNDANT"
}
```

Output of `python scripts/generate.py examples/intent.json` ([`examples/blueprint.dsl`](examples/blueprint.dsl)):

```
ADD_BUS id=bus100, kv=69
ADD_BUS id=bus101, kv=69
ADD_BUS id=bus102, kv=13.8
ADD_BREAKER id=breaker201, kv=69, interrupting_kA=40, kind=SF6, continuous_A=10
ADD_BREAKER id=breaker202, kv=69, interrupting_kA=40, kind=SF6, continuous_A=10
ADD_BREAKER id=breaker203, kv=69, interrupting_kA=40, kind=SF6, continuous_A=10
ADD_TRANSFORMER id=transformer601, kind=TWO_WINDING, kv_in=69, kv_out=13.8, tert_kv=13.8, rated_MVA=300, vector_group="Dd0", percentZ=6
ADD_TRANSFORMER id=transformer602, kind=TWO_WINDING, kv_in=69, kv_out=13.8, tert_kv=13.8, rated_MVA=300, vector_group="Dd0", percentZ=6
CONNECT series=[bus100, breaker201, transformer601, breaker202, bus102]
CONNECT series=[bus101, breaker202, transformer602, breaker203, bus102]
EMIT_SPEC
```

This is the breaker-and-a-half layout the data generator produces for this intent, and it matches the reference exactly. No diagram is shown because the renderer is not built yet.

## How it works

**Action language.** Rather than words or subwords, the vocabulary is the language itself: 324 tokens for actions (`ADD_BUS`), parameter names (`kv=`), values (`69kv`, `300mva`), component ids (`bus100`) and list punctuation. The actions and their parameters are listed in [docs/actions.md](docs/actions.md).

**Data.** There are no public datasets of substation designs in this form, so the 10,000 training examples come from a rule-based generator with six substation architectures (radial, dual transformer, triple transformer, ring bus, double busbar, breaker-and-a-half). See [docs/data_generation.md](docs/data_generation.md).

**Model** ([`src/specgen/model.py`](src/specgen/model.py)). Each intent field becomes one value token (for example `69kv` or `REDUNDANT`), embedded with the same table as the output tokens plus a learned slot embedding. A 2-layer decoder (d=96, 4 heads) runs causal self-attention over the actions so far and cross-attention over the intent tokens. Because intent values and output values share embeddings, the model can copy ratings straight from the intent into the program.

**Grammar** ([`src/specgen/grammar_enforcer.py`](src/specgen/grammar_enforcer.py)). An incremental state machine gives the set of legal next tokens at every position. It follows the DSL grammar (parameter order, list syntax, `EMIT_SPEC` at the end) and two declaration rules: an `ADD_*` statement must declare a new id of its own type, and `CONNECT` may only reference ids already declared. The grammar is used in two places:

- **Training:** the loss is cross-entropy plus 0.1 × the probability the model assigns to tokens the grammar forbids. The logits are not masked during training.
- **Generation:** forbidden tokens are masked at every step. Outputs are not repaired afterwards, so every reported number reflects what the model produced.

## Results

Held-out test set: 503 examples whose intents never appear in training (the corpus is split by intent, 90/5/5). Greedy decoding, no repair. Produced by `python scripts/evaluate.py`.

| Metric | With grammar mask | Without mask |
| --- | --- | --- |
| Complete, grammatical program | 503/503 (100%) | 503/503 (100%) |
| Parses as DSL | 503/503 (100%) | 503/503 (100%) |
| Passes DSL validator (unique ids, connected breakers, voltage checks) | 503/503 (100%) | 503/503 (100%) |
| Exact match to the reference sequence | 386/503 (76.7%) | 386/503 (76.7%) |
| Matches the generator's output for some architecture consistent with the intent | 503/503 (100%) | 503/503 (100%) |
| Bus, transformer, breaker and connection counts match the reference | 386/503 (76.7%) | 386/503 (76.7%) |

How to read this:

- **Exact match is capped by the data, not the model.** Several architectures share reliability targets and transformer counts, so 2 in 3 test intents have two or three correct answers and the corpus keeps only one. On the 165 intents with a single correct answer the model matches all 165; on the rest it picks a valid alternative (for example a ring bus where the reference is a dual-transformer layout).
- **The grammar mask makes no difference once the model is trained.** The synthetic data is regular enough that the model learns the grammar on its own. The mask guarantees well-formed output by construction, which matters for an undertrained model or for data that varies more.
- **The task is close to solved because the data is narrow.** These numbers show the model learned the generator's rules, not that it designs substations.

No comparison with a general-purpose LLM prompted with the grammar has been run yet.

## Limitations

- All data is synthetic, from one generator; the test set comes from the same generator, so it overstates how the model would do on real requests.
- The generator draws breaker interrupting and continuous ratings at random, so outputs can pair a 300 MVA transformer with a 10 A breaker; the model copies these values faithfully.
- The corpus uses only buses, transformers and breakers, and every transformer is `TWO_WINDING` with vector group `Dd0`.
- Nothing has been reviewed by a power engineer.
- The prompt-to-intent step and the diagram renderer are not built.

## Repository layout

```
├── data/training_corpus.json   synthetic corpus (10,000 examples)
├── data/splits.json            train/val/test indices (split by intent)
├── docs/                       action language and data generation
├── examples/                   example intent and generated DSL
├── models/blueprinter.pt       trained checkpoint
├── results/evaluation.json     test-set metrics
├── scripts/                    train.py, generate.py, evaluate.py, data/corpus_generator.py
├── src/dsl/                    DSL grammar (Lark), parser and validator
├── src/specgen/                vocabulary, grammar, model, data loading
└── tests/
```
