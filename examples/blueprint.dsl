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
