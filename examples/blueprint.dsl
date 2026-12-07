ADD_BUS id=bus100, kv=138
ADD_BUS id=bus101, kv=138
ADD_BUS id=bus102, kv=138
ADD_BUS id=bus103, kv=138
ADD_BUS id=bus104, kv=13.8
ADD_BUS id=bus105, kv=13.8
ADD_LINE id=line701, kv=138, kind=OHL, length_km=20, thermal_A=600
ADD_LINE id=line702, kv=138, kind=OHL, length_km=20, thermal_A=600
ADD_TRANSFORMER id=transformer601, kind=TWO_WINDING, kv_in=138, kv_out=13.8, tert_kv=13.8, rated_MVA=50, vector_group="Dyn1", percentZ=10
ADD_TRANSFORMER id=transformer602, kind=TWO_WINDING, kv_in=138, kv_out=13.8, tert_kv=13.8, rated_MVA=50, vector_group="Dyn1", percentZ=10
ADD_DISCONNECTOR id=disconnector501, kv=138, kind=CENTER_BREAK, continuous_A=1200
ADD_BREAKER id=breaker201, kv=138, interrupting_kA=31.5, kind=SF6, continuous_A=1200
ADD_DISCONNECTOR id=disconnector502, kv=138, kind=CENTER_BREAK, continuous_A=1200
CONNECT series=[bus100, disconnector501, breaker201, disconnector502, bus101]
ADD_DISCONNECTOR id=disconnector503, kv=138, kind=CENTER_BREAK, continuous_A=1200
ADD_BREAKER id=breaker202, kv=138, interrupting_kA=31.5, kind=SF6, continuous_A=1200
ADD_DISCONNECTOR id=disconnector504, kv=138, kind=CENTER_BREAK, continuous_A=1200
CONNECT series=[bus101, disconnector503, breaker202, disconnector504, bus102]
ADD_DISCONNECTOR id=disconnector505, kv=138, kind=CENTER_BREAK, continuous_A=1200
ADD_BREAKER id=breaker203, kv=138, interrupting_kA=31.5, kind=SF6, continuous_A=1200
ADD_DISCONNECTOR id=disconnector506, kv=138, kind=CENTER_BREAK, continuous_A=1200
CONNECT series=[bus102, disconnector505, breaker203, disconnector506, bus103]
ADD_DISCONNECTOR id=disconnector507, kv=138, kind=CENTER_BREAK, continuous_A=1200
ADD_BREAKER id=breaker204, kv=138, interrupting_kA=31.5, kind=SF6, continuous_A=1200
ADD_DISCONNECTOR id=disconnector508, kv=138, kind=CENTER_BREAK, continuous_A=1200
CONNECT series=[bus103, disconnector507, breaker204, disconnector508, bus100]
ADD_DISCONNECTOR id=disconnector509, kv=138, kind=EARTH_SWITCH_COMBINED, continuous_A=1200
CONNECT series=[bus100, disconnector509, line701]
ADD_DISCONNECTOR id=disconnector510, kv=138, kind=EARTH_SWITCH_COMBINED, continuous_A=1200
CONNECT series=[bus102, disconnector510, line702]
ADD_DISCONNECTOR id=disconnector511, kv=138, kind=CENTER_BREAK, continuous_A=1200
ADD_BREAKER id=breaker205, kv=13.8, interrupting_kA=25, kind=VACUUM, continuous_A=3000
CONNECT series=[bus101, disconnector511, transformer601, breaker205, bus104]
ADD_DISCONNECTOR id=disconnector512, kv=138, kind=CENTER_BREAK, continuous_A=1200
ADD_BREAKER id=breaker206, kv=13.8, interrupting_kA=25, kind=VACUUM, continuous_A=3000
CONNECT series=[bus103, disconnector512, transformer602, breaker206, bus105]
ADD_COUPLER id=coupler301, kv=13.8, from_bus=bus104, to_bus=bus105
ADD_BREAKER id=breaker207, kv=13.8, interrupting_kA=25, kind=VACUUM, continuous_A=3000
CONNECT series=[bus104, breaker207, bus105]
ADD_BREAKER id=breaker208, kv=13.8, interrupting_kA=25, kind=VACUUM, continuous_A=1200
CONNECT series=[bus104, breaker208]
ADD_BREAKER id=breaker209, kv=13.8, interrupting_kA=25, kind=VACUUM, continuous_A=1200
CONNECT series=[bus105, breaker209]
EMIT_SPEC
