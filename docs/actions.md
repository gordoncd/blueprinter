# Action language

The model writes a blueprint as a sequence of action tokens. This page lists the actions, their parameters, and the values each parameter accepts. It is generated from `ACTION_PARAMS` in [`src/specgen/grammar_enforcer.py`](../src/specgen/grammar_enforcer.py), which is also what constrains decoding.

A program is `<START>`, one or more statements, then `EMIT_SPEC <END>`.

## Actions

| Action | Parameters, in order |
| --- | --- |
| `ADD_BUS` | `id=` NEW_ID:bus, `kv=` VOLTAGE |
| `ADD_BAY` | `id=` NEW_ID:bay, `kind=` BAY_KIND, `kv=` VOLTAGE, `bus=` REF_ID |
| `ADD_COUPLER` | `id=` NEW_ID:coupler, `kv=` VOLTAGE, `from_bus=` REF_ID, `to_bus=` REF_ID |
| `ADD_BREAKER` | `id=` NEW_ID:breaker, `kv=` VOLTAGE, `interrupting_kA=` KA, `kind=` BREAKER_KIND, `continuous_A=` CURRENT |
| `ADD_DISCONNECTOR` | `id=` NEW_ID:disconnector, `kv=` VOLTAGE, `kind=` DISCONNECTOR_KIND, `continuous_A=` CURRENT |
| `ADD_TRANSFORMER` | `id=` NEW_ID:transformer, `kind=` TRANSFORMER_KIND, `kv_in=` VOLTAGE, `kv_out=` VOLTAGE, `tert_kv=` VOLTAGE, `rated_MVA=` MVA, `vector_group=` VECTOR_GROUP, `percentZ=` PERCENTZ |
| `ADD_LINE` | `id=` NEW_ID:line, `kv=` VOLTAGE, `kind=` LINE_KIND, `length_km=` NUMBER, `thermal_A=` CURRENT |
| `APPEND_TO_BAY` | `bay_id=` REF_ID, `object_id=` REF_ID |
| `CONNECT` | `series=` LIST |
| `VALIDATE` | (none) |
| `EMIT_SPEC` | (none) |

The synthetic corpus currently uses only `ADD_BUS`, `ADD_TRANSFORMER`, `ADD_BREAKER`, `CONNECT` and `EMIT_SPEC`.

## Value types

| Type | Allowed tokens |
| --- | --- |
| VOLTAGE | 11 values: `115kv`, `13.8kv`, `138kv`, `230kv`, `25kv`, `34.5kv`, `345kv`, `4.16kv`, `46kv`, `66kv`, `69kv` |
| MVA | 10 values: `100mva`, `10mva`, `150mva`, `1mva`, `2.5mva`, `25mva`, `300mva`, `50mva`, `5mva`, `75mva` |
| PERCENTZ | 7 values: `0.5percentZ`, `10percentZ`, `1percentZ`, `2percentZ`, `4percentZ`, `6percentZ`, `8percentZ` |
| KA | 23 values: `0.016kA`, `0.025kA`, `0.04kA`, `0.063kA`, `0.16kA`, `0.1kA`, `0.25kA`, `0.4kA`, `0.63kA`, `1.6kA`, `10kA`, `12.5kA` ... |
| CURRENT | 36 values: `0.016kA`, `0.025kA`, `0.04kA`, `0.063kA`, `0.16kA`, `0.1kA`, `0.25kA`, `0.4kA`, `0.63kA`, `1.6kA`, `1000A`, `100A` ... |
| NUMBER | 10 values: `1`, `10`, `2`, `3`, `4`, `5`, `6`, `7`, `8`, `9` |
| VECTOR_GROUP | 23 values: `Dd0`, `Dd12`, `Dd6`, `Dyn1`, `Dyn11`, `Dyn5`, `Dyn7`, `Dzn1`, `Dzn11`, `Dzn5`, `Dzn7`, `YN0` ... |
| BAY_KIND | 6 values: `COUPLER`, `FEEDER`, `GENERATOR`, `LINE`, `SHUNT`, `TRANSFORMER` |
| BREAKER_KIND | 4 values: `AIRBLAST`, `OIL`, `SF6`, `VACUUM` |
| DISCONNECTOR_KIND | 4 values: `CENTER_BREAK`, `DOUBLE_BREAK`, `EARTH_SWITCH_COMBINED`, `PANTOGRAPH` |
| TRANSFORMER_KIND | 4 values: `AUTO`, `GROUNDING`, `THREE_WINDING`, `TWO_WINDING` |
| LINE_KIND | 2 values: `OHL`, `UGC` |
| NEW_ID:*type* | an id of that component type not yet declared, e.g. `bus100`, `transformer601`, `breaker201` |
| REF_ID | any id declared earlier in the program |
| LIST | `[` id `,` id ... `]`: 2 or more distinct declared ids |

## Rules beyond the parameter order

- An `ADD_*` statement must declare a new id of its own component type.
- `CONNECT`, `APPEND_TO_BAY`, `ADD_BAY` and `ADD_COUPLER` may only reference ids declared earlier.
- An id appears at most once in a single `CONNECT` series.

## Example

```
ADD_BUS id= bus100 kv= 46kv
ADD_BUS id= bus101 kv= 13.8kv
ADD_TRANSFORMER id= transformer601 kind= TWO_WINDING kv_in= 46kv kv_out= 13.8kv tert_kv= 13.8kv rated_MVA= 300mva vector_group= Dd0 percentZ= 0.5percentZ
CONNECT series= [ bus100 , transformer601 , bus101 ]
EMIT_SPEC
```

Converted to DSL text (`GrammarEnforcer.tokens_to_dsl`), which the parser in `src/dsl/` reads:

```
ADD_BUS id=bus100, kv=46
ADD_BUS id=bus101, kv=13.8
ADD_TRANSFORMER id=transformer601, kind=TWO_WINDING, kv_in=46, kv_out=13.8, tert_kv=13.8, rated_MVA=300, vector_group="Dd0", percentZ=0.5
CONNECT series=[bus100, transformer601, bus101]
EMIT_SPEC
```
