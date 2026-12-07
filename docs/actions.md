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
| `ADD_LINE` | `id=` NEW_ID:line, `kv=` VOLTAGE, `kind=` LINE_KIND, `length_km=` LENGTH, `thermal_A=` CURRENT |
| `APPEND_TO_BAY` | `bay_id=` REF_ID, `object_id=` REF_ID |
| `CONNECT` | `series=` LIST |
| `VALIDATE` | (none) |
| `EMIT_SPEC` | (none) |

The synthetic corpus uses every action except `ADD_BAY`, `APPEND_TO_BAY` and `VALIDATE`.

## Value types

| Type | Allowed tokens |
| --- | --- |
| VOLTAGE | 11 values: `115kv`, `13.8kv`, `138kv`, `230kv`, `25kv`, `34.5kv`, `345kv`, `4.16kv`, `46kv`, `66kv`, `69kv` |
| MVA | 10 values: `100mva`, `10mva`, `150mva`, `1mva`, `2.5mva`, `25mva`, `300mva`, `50mva`, `5mva`, `75mva` |
| PERCENTZ | 7 values: `0.5percentZ`, `10percentZ`, `1percentZ`, `2percentZ`, `4percentZ`, `6percentZ`, `8percentZ` |
| KA | 23 values: `0.016kA`, `0.025kA`, `0.04kA`, `0.063kA`, `0.16kA`, `0.1kA`, `0.25kA`, `0.4kA`, `0.63kA`, `1.6kA`, `10kA`, `12.5kA` ... |
| CURRENT | 38 values: `0.016kA`, `0.025kA`, `0.04kA`, `0.063kA`, `0.16kA`, `0.1kA`, `0.25kA`, `0.4kA`, `0.63kA`, `1.6kA`, `1000A`, `100A` ... |
| NUMBER | 10 values: `1`, `10`, `2`, `3`, `4`, `5`, `6`, `7`, `8`, `9` |
| LENGTH | 13 values: `0.01km`, `0.02km`, `0.05km`, `0.1km`, `0.2km`, `0.5km`, `100km`, `10km`, `1km`, `20km`, `2km`, `50km` ... |
| VECTOR_GROUP | 23 values: `Dd0`, `Dd12`, `Dd6`, `Dyn1`, `Dyn11`, `Dyn5`, `Dyn7`, `Dzn1`, `Dzn11`, `Dzn5`, `Dzn7`, `YN0` ... |
| BAY_KIND | 6 values: `COUPLER`, `FEEDER`, `GENERATOR`, `LINE`, `SHUNT`, `TRANSFORMER` |
| BREAKER_KIND | 4 values: `AIRBLAST`, `OIL`, `SF6`, `VACUUM` |
| DISCONNECTOR_KIND | 4 values: `CENTER_BREAK`, `DOUBLE_BREAK`, `EARTH_SWITCH_COMBINED`, `PANTOGRAPH` |
| TRANSFORMER_KIND | 4 values: `AUTO`, `GROUNDING`, `THREE_WINDING`, `TWO_WINDING` |
| LINE_KIND | 2 values: `OHL`, `UGC` |
| NEW_ID:*type* | an id of that component type not yet declared, e.g. `bus100`, `breaker201`, `disconnector501` |
| REF_ID | any id declared earlier in the program |
| LIST | `[` id `,` id ... `]`: 2 or more distinct declared ids |

## Rules beyond the parameter order

- An `ADD_*` statement must declare the next unused id of its own component type (`bus100`, then `bus101`, ...).
- `CONNECT`, `APPEND_TO_BAY`, `ADD_BAY` and `ADD_COUPLER` may only reference ids declared earlier.
- An id appears at most once in a single `CONNECT` series.

## Example

The smallest kind of design: one 69 kV line, one 10 MVA transformer, two 13.8 kV feeders.

Tokens:

```
ADD_BUS id= bus100 kv= 69kv
ADD_BUS id= bus101 kv= 13.8kv
ADD_LINE id= line701 kv= 69kv kind= OHL length_km= 5km thermal_A= 400A
ADD_TRANSFORMER id= transformer601 kind= TWO_WINDING kv_in= 69kv kv_out= 13.8kv tert_kv= 13.8kv rated_MVA= 10mva vector_group= Dyn1 percentZ= 8percentZ
ADD_DISCONNECTOR id= disconnector501 kv= 69kv kind= DOUBLE_BREAK continuous_A= 1200A
ADD_BREAKER id= breaker201 kv= 69kv interrupting_kA= 25kA kind= SF6 continuous_A= 1200A
ADD_DISCONNECTOR id= disconnector502 kv= 69kv kind= EARTH_SWITCH_COMBINED continuous_A= 1200A
CONNECT series= [ bus100 , disconnector501 , breaker201 , disconnector502 , line701 ]
ADD_DISCONNECTOR id= disconnector503 kv= 69kv kind= DOUBLE_BREAK continuous_A= 1200A
ADD_BREAKER id= breaker202 kv= 69kv interrupting_kA= 25kA kind= SF6 continuous_A= 1200A
ADD_DISCONNECTOR id= disconnector504 kv= 69kv kind= DOUBLE_BREAK continuous_A= 1200A
ADD_BREAKER id= breaker203 kv= 13.8kv interrupting_kA= 16kA kind= VACUUM continuous_A= 600A
CONNECT series= [ bus100 , disconnector503 , breaker202 , disconnector504 , transformer601 , breaker203 , bus101 ]
ADD_BREAKER id= breaker204 kv= 13.8kv interrupting_kA= 16kA kind= VACUUM continuous_A= 600A
CONNECT series= [ bus101 , breaker204 ]
ADD_BREAKER id= breaker205 kv= 13.8kv interrupting_kA= 16kA kind= VACUUM continuous_A= 600A
CONNECT series= [ bus101 , breaker205 ]
EMIT_SPEC
```

As DSL text (`GrammarEnforcer.tokens_to_dsl`), which the parser in `src/dsl/` reads:

```
ADD_BUS id=bus100, kv=69
ADD_BUS id=bus101, kv=13.8
ADD_LINE id=line701, kv=69, kind=OHL, length_km=5, thermal_A=400
ADD_TRANSFORMER id=transformer601, kind=TWO_WINDING, kv_in=69, kv_out=13.8, tert_kv=13.8, rated_MVA=10, vector_group="Dyn1", percentZ=8
ADD_DISCONNECTOR id=disconnector501, kv=69, kind=DOUBLE_BREAK, continuous_A=1200
ADD_BREAKER id=breaker201, kv=69, interrupting_kA=25, kind=SF6, continuous_A=1200
ADD_DISCONNECTOR id=disconnector502, kv=69, kind=EARTH_SWITCH_COMBINED, continuous_A=1200
CONNECT series=[bus100, disconnector501, breaker201, disconnector502, line701]
ADD_DISCONNECTOR id=disconnector503, kv=69, kind=DOUBLE_BREAK, continuous_A=1200
ADD_BREAKER id=breaker202, kv=69, interrupting_kA=25, kind=SF6, continuous_A=1200
ADD_DISCONNECTOR id=disconnector504, kv=69, kind=DOUBLE_BREAK, continuous_A=1200
ADD_BREAKER id=breaker203, kv=13.8, interrupting_kA=16, kind=VACUUM, continuous_A=600
CONNECT series=[bus100, disconnector503, breaker202, disconnector504, transformer601, breaker203, bus101]
ADD_BREAKER id=breaker204, kv=13.8, interrupting_kA=16, kind=VACUUM, continuous_A=600
CONNECT series=[bus101, breaker204]
ADD_BREAKER id=breaker205, kv=13.8, interrupting_kA=16, kind=VACUUM, continuous_A=600
CONNECT series=[bus101, breaker205]
EMIT_SPEC
```
