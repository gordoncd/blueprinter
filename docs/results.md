# Results

All numbers are from the held-out test set: 500 intents that never appear in training or validation. The model is the checkpoint in [`models/blueprinter.pt`](../models/blueprinter.pt): 4 decoder layers, width 128, about 1.06 million parameters, trained for 12 epochs on 9,000 designs. Decoding is greedy, with no repair and no retries.

To reproduce:

```bash
python scripts/evaluate.py --split test      # about 20 minutes on a laptop CPU
python scripts/plot_results.py               # needs matplotlib
```

## Training

![Training and validation loss per epoch](figures/training.png)

Validation loss falls from 0.92 to 0.0101 and is nearly flat for the last three epochs. It stays below training loss because training loss is averaged over each epoch with dropout on.

Two changes made this model work where an earlier one did not:

- **The next-ID rule.** The grammar requires each new component to take the lowest unused ID of its type, so the model never has to choose IDs. Together with the rest of the grammar, this fixes about 48% of all tokens in a design.
- **A larger model:** 4 layers at width 128, against 2 layers at width 96.

The earlier model, without the rule, stopped at a validation loss of 0.270, and none of its designs passed the design rules.

## The grammar mask

![Test metrics with and without the grammar mask](figures/grammar_mask.png)

At each step, the grammar mask removes every token that would make the program invalid before the next token is picked. It guarantees a well-formed program, but not a correct design. The same model is run twice, once with the mask and once without.

- **With the mask, 99.2% of outputs are complete programs; without it, 85.2%.** Most of the difference is designs that never reach `EMIT_SPEC`.
- **The mask adds 4.4 points on the design rules** (79.2% against 74.8%) and 4 points on exact match.
- **The model also learns the grammar on its own.** Training includes a small penalty on the probability it gives to illegal tokens, which is why 85% of outputs are complete even without the mask.

This is grammar-constrained decoding, an established technique.

## Where it fails

![Exact match by HV and LV scheme](figures/by_class.png)

Most scheme combinations score 80–97% exact match. The four combinations with a sectionalized LV bus score 21–64%. These are the largest stations, with an LV side of 69 kV or above: they carry the most equipment per design and have the fewest training examples, because the feasibility rules reject more of them.

![Exact match by design size](figures/by_length.png)

Exact match falls with design size: about 92% under 55 statements, 53% above 70. Failures cluster at the end of a design. In the median failing design, the first difference from the correct design comes 96% of the way through, in the last feeders or the last LV bay. The model loses track of what it still has to connect.

![Problems in failing designs](figures/errors.png)

### Examples

These are real test-set outputs, shown as a diff against the correct design (`-` correct, `+` generated).

**Breaker missing a disconnector.** 345/115 kV, single bus, 2 × 300 MVA. Every breaker at 46 kV and above needs a disconnector on each side; the model left out the bus-side one on the last LV breaker:

```diff
 ADD_DISCONNECTOR id=disconnector520, kv=115, kind=EARTH_SWITCH_COMBINED, continuous_A=2000
-CONNECT series=[bus101, disconnector519, breaker210, disconnector520]
+CONNECT series=[bus101, breaker210, disconnector520]
 EMIT_SPEC
```

**Wrong number of feeders.** 46/13.8 kV; the intent asks for 2 feeders. The model added a third before finishing:

```diff
 CONNECT series=[bus101, breaker207]
+ADD_BREAKER id=breaker208, kv=13.8, interrupting_kA=63, kind=VACUUM, continuous_A=1200
+CONNECT series=[bus101, breaker208]
 EMIT_SPEC
```

**Voltage mismatch.** 230/69 kV ring bus. The model gave a 69 kV transformer-bay disconnector the 230 kV values of the disconnectors written just before it:

```diff
 ADD_DISCONNECTOR id=disconnector520, kv=230, kind=CENTER_BREAK, continuous_A=1200
-ADD_DISCONNECTOR id=disconnector521, kv=69, kind=DOUBLE_BREAK, continuous_A=2000
+ADD_DISCONNECTOR id=disconnector521, kv=230, kind=CENTER_BREAK, continuous_A=1200
 ADD_BREAKER id=breaker208, kv=69, interrupting_kA=31.5, kind=SF6, continuous_A=2000
```

**Breaker declared but never connected.** 345/138 kV, 300 MVA. The model declared the breaker and both disconnectors, then left the breaker out of the connection:

```diff
-CONNECT series=[bus105, disconnector525, breaker211, disconnector526]
+CONNECT series=[bus105, disconnector525, disconnector526]
```

All four mistakes are bookkeeping near the end of a long design, not wrong engineering values. Values copied from the intent, such as voltages, MVA and impedance, are almost always right.

## From research prototype to a workable system

The most important limitation comes first. For every intent in this corpus, the rule-based generator ([`build_design`](../src/specgen/designs.py)) already produces the correct design, because the training data comes from those rules. On this task, the model reproduces rules that already exist in code. A model is only worth having where rules run out: real designs that follow a utility's own practice, incomplete or loosely written requests, or adapting an existing station. Getting there is most of the remaining work.

```mermaid
flowchart LR
    subgraph today[Built and tested]
        A[Intent: 13 fields] --> B[Transformer decoder]
        B --> C[Grammar mask]
        C --> D[Action program]
        D --> E[DSL parser and validator]
        E --> F[Design-rule checker]
    end
    subgraph next[Next run]
        G[More examples for weak classes]
        H[Grammar: everything connected before EMIT_SPEC]
        I[Sample several designs, keep one that passes the checker]
    end
    subgraph system[Needed for real use]
        J[Rules reviewed by a power engineer]
        K[Real designs from utility standards]
        L[Natural-language or partial intents]
        M[Protection, grounding, station service, layout]
        N[Output a single-line diagram or IEC 61850 SCL file]
        O[Engineer review and sign-off]
    end
    today --> next --> system
```

| Stage | Work | Why |
| --- | --- | --- |
| **Next run** | Add training examples to the classes the model gets wrong, keeping the rest unchanged | The sectionalized-LV classes are both the hardest and the rarest |
| | Grammar rule: `EMIT_SPEC` only once every declared breaker, disconnector, transformer and line is in a connection | Removes "declared but never connected", the second most common problem (44 test designs), by construction |
| | Generate several candidates and keep the first that passes the checker | The checker already exists. A fully valid output is still not guaranteed, but failures should become much rarer |
| **Engineering validity** | Review the rules in [data_generation.md](data_generation.md) with a power engineer | None of the rules has been reviewed |
| | Add source impedance, X/R ratio, motor contribution, protection, grounding, station service and physical layout | The fault calculations and equipment list are simplified |
| **Real data** | Train or fine-tune on real designs, such as a utility's standard station configurations | This is where a model can add something the rules cannot |
| | Evaluate with engineers rating designs, not only exact match to one reference | Real design problems have more than one acceptable answer |
| **Product** | Accept requests in plain language or partly specified, and ask for missing fields | Engineers do not write 13-field intents |
| | Export a single-line diagram, or a substation description in IEC 61850 SCL | Engineers work from drawings and standard files, not action programs |
| | Keep an engineer in the loop for review and sign-off | Substation design is safety-critical |
