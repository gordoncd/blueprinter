# Synthetic data generation

There are no public datasets of substation designs written as action sequences, so training and test data come from rules in [`src/specgen/designs.py`](../src/specgen/designs.py). The rules are simplified versions of common utility practice and **have not been reviewed by a power engineer**; every number below is a choice that can be changed in that file.

```bash
python scripts/data/corpus_generator.py              # 10,000 examples, seed 0 -> data/corpus.jsonl (about 50 seconds)
```

The corpus is not committed because it is about 50 MB; the seed makes it reproducible.

## Intent

An intent fully specifies a design, so each intent has exactly one correct output.

| Field | Meaning | Values |
| --- | --- | --- |
| `kv_in`, `kv_out` | HV and LV voltage | Allowed pairs below |
| `hv_scheme` | HV bus arrangement | `SINGLE_BUS`, `SECTIONALIZED_BUS`, `RING_BUS`, `BREAKER_AND_HALF`, `DOUBLE_BUS` |
| `lv_scheme` | LV bus arrangement | `SINGLE_BUS`, `MAIN_TIE_MAIN` (metal-clad, below 46 kV), `SECTIONALIZED_BUS` (46 kV and above) |
| `num_lines` | Incoming HV lines | 1–4 |
| `num_transformers` | Power transformers | 1–4 |
| `num_feeders` | Outgoing LV feeders | 2–8 below 46 kV, 1–4 at 46 kV and above |
| `rated_MVA`, `percentZ` | Rating and impedance of each transformer | Ranges by voltage below |
| `hv_interrupting_kA` | Utility fault level at the HV bus | By HV voltage below |
| `feeder_thermal_A` | Feeder breaker rating | 600 or 1200 A below 46 kV; 1200 or 2000 A above |
| `line_length_km` | Length of the incoming lines | 2–20 km below 230 kV; 20–100 km at 230 kV and above |
| `reliability_target` | Derived from the scheme and counts | `N_0`, `N_1`, `N_2` |

**Voltage pairs:** 345/138, 345/115, 230/138, 230/115, 230/69, 230/34.5, 138/69, 138/34.5, 138/25, 138/13.8, 115/34.5, 115/25, 115/13.8, 69/13.8, 69/4.16, 46/13.8, 46/4.16 kV.

**Transformer rating by LV voltage:** 4.16 kV: 5–10 MVA; 13.8–25 kV: 10–50 MVA; 34.5 kV: 25–75 MVA; 69 kV: 75–150 MVA; 115–138 kV: 100–300 MVA. Impedance 6–8% up to 10 MVA, 8–10% above.

**HV fault level:** 345 and 230 kV: 40–63 kA; 138 kV: 31.5–50 kA; 115 kV: 31.5–40 kA; 69 kV: 25–40 kA; 46 kV: 20–31.5 kA.

**Reliability target:** `N_0` with one transformer or one line; `N_2` for breaker-and-a-half or double bus with at least three lines and three transformers; otherwise `N_1`.

## Feasibility rules

Intents are sampled with the HV scheme chosen uniformly, then rejected unless all of these hold:

- **Scheme limits:** single bus up to 2 lines and 2 transformers; sectionalized bus and double bus 2–4 of each; ring bus 2–4 lines and 3–6 positions in total; breaker-and-a-half 115 kV and above, at least 2 lines and 2 transformers, 4, 6 or 8 positions. Double bus is 69 kV and above.
- **LV limits:** a single LV bus takes at most 2 transformers; main-tie-main and a sectionalized LV bus take 2 or 4, split between two sections.
- **Fault current:** LV fault current from the transformers alone (infinite source) is `transformers in parallel × MVA / (√3 × kV × Z)`. With main-tie-main the tie is normally open, so only half the transformers are in parallel. It must not exceed 63 kA.
- **Load current:** breakers carrying transformer current must be rated for 125% of it, within the 4000 A largest standard rating.
- **Feeder capacity:** total feeder capacity must cover the firm capacity (installed MVA minus the largest transformer) and be at most three times the installed MVA.
- **Feeder vs main breaker:** a feeder breaker may not be rated above the LV main breaker that supplies its bus section.
- **Incoming lines vs station size:** at most 2 lines up to 50 MVA installed, 3 up to 200 MVA, 4 above.

## Design rules

The builder writes the design in a fixed order: HV buses, LV buses, lines, transformers, HV switching, line bays, transformer bays, LV bus tie, feeders, `EMIT_SPEC`. Component ids are numbered in order of declaration, and the action grammar enforces this: each new component must take the lowest unused id of its type, so about half of all tokens in a design are fixed by the grammar.

- **Topology.** Single bus: every line and transformer through its own breaker. Sectionalized bus: circuits alternate between two sections joined by a bus coupler and tie breaker. Double bus: every circuit breaker reaches the main bus and, through a second selector disconnector, the second bus, plus a coupler breaker between the buses. Ring bus: one node per position, a breaker between each pair of adjacent nodes, and each line or transformer tapped from its node through a disconnector. Breaker-and-a-half: two main buses with one diameter of three breakers per pair of positions. Lines and transformers are interleaved around the ring and in diameters.
- **Isolation.** At 46 kV and above (air-insulated), each breaker has a disconnector on both sides; the disconnector toward a line or feeder includes an earth switch. Below 46 kV, breakers are draw-out metal-clad switchgear without separate disconnectors.
- **Breakers.** SF6 at 46 kV and above, vacuum below. Interrupting rating: the HV fault level on the HV side; the next standard rating (16, 20, 25, 31.5, 40, 50, 63 kA) above the computed fault current on the LV side. Continuous rating: the next standard rating (600, 1200, 2000, 3000, 4000 A) above 125% of the current carried: all HV breakers use the total transformer current with a 1200 A minimum; LV main and tie breakers use one transformer's current; feeder breakers use the feeder rating.
- **Disconnectors.** Center-break at 115 kV and above, double-break below, rated like their breaker.
- **Lines.** Overhead, sized (400–3000 A steps) to carry the full transformer load with one line out of service.
- **Transformers.** Autotransformer (vector group `YN0`, standing in for YNa0) when both sides are 69 kV or above and the ratio is at most 3; otherwise two-winding, `Dyn1` with an LV side of 34.5 kV or below and `YNd1` above. `tert_kv` repeats `kv_out` because there are no tertiary windings.

## Checks

[`check_design`](../src/specgen/designs.py) judges any design against its intent without looking at how it was built: equipment counts, transformer data, voltage consistency along every connection, breaker interrupting and continuous ratings, breaker type, isolation on both sides at air-insulated voltages, disconnector ratings, feeder breakers not above the main breaker, line ampacity, and that every bus connects back to an incoming line. The generator refuses to write a design that fails this check, the action grammar, or the DSL validator. [`scripts/evaluate.py`](../scripts/evaluate.py) applies the same check to the model's outputs.

## Corpus statistics (seed 0, 10,000 examples)

- Sequence length: median 536 tokens, maximum 1,182.
- Every one of the 15 HV/LV scheme combinations is present (172 to 1,251 examples each); combinations are uneven because the feasibility rules reject more of some.

## Known simplifications

- No source impedance in fault calculations, no motor contribution, no X/R ratio.
- No protection, metering, capacitor banks, station service, grounding or physical layout.
- One transformer size per design; all lines identical.
- Test intents come from the same rules as training intents, so test results measure how well the model learned these rules, not real-world design quality.
