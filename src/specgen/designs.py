"""
designs.py

Rule-based substation designs: sample an intent, build the design it specifies,
and check any design against the same engineering rules.

The rules are simplified versions of common utility practice. They have not
been reviewed by a power engineer. See docs/data_generation.md.

An intent fully determines its design: there is exactly one correct output.
"""

import math
import random
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

INTENT_KEYS = ['kv_in', 'kv_out', 'hv_scheme', 'lv_scheme', 'num_lines', 'num_transformers', 'num_feeders',
               'rated_MVA', 'percentZ', 'hv_interrupting_kA', 'feeder_thermal_A', 'line_length_km',
               'reliability_target']

# ---------------------------------------------------------------- engineering tables
# Allowed (HV, LV) voltage pairs
VOLTAGE_PAIRS = {
    '345kv': ['138kv', '115kv'],
    '230kv': ['138kv', '115kv', '69kv', '34.5kv'],
    '138kv': ['69kv', '34.5kv', '25kv', '13.8kv'],
    '115kv': ['34.5kv', '25kv', '13.8kv'],
    '69kv': ['13.8kv', '4.16kv'],
    '46kv': ['13.8kv', '4.16kv'],
}
AIS_MIN_KV = 46.0          # at or above: air-insulated, disconnectors on both sides of each breaker
SF6_MIN_KV = 46.0          # at or above: SF6 breakers, below: vacuum
CENTER_BREAK_MIN_KV = 115.0

INTERRUPTING_KA = [16, 20, 25, 31.5, 40, 50, 63]                 # standard breaker interrupting ratings
BREAKER_CONTINUOUS_A = [600, 1200, 2000, 3000, 4000]             # standard breaker continuous ratings
LINE_AMPACITY_A = [400, 600, 800, 1000, 1200, 1500, 2000, 3000]  # conductor ampacity steps
HV_BREAKER_MIN_A = 1200
MAIN_BREAKER_FACTOR = 1.25  # breakers carrying transformer current are sized for 125% of its rating
# Most incoming lines a station of a given installed capacity justifies: (max installed MVA, max lines)
MAX_LINES_BY_MVA = [(50, 2), (200, 3), (float('inf'), 4)]

HV_FAULT_KA = {'345kv': [40, 50, 63], '230kv': [40, 50, 63], '138kv': [31.5, 40, 50],
               '115kv': [31.5, 40], '69kv': [25, 31.5, 40], '46kv': [20, 25, 31.5]}
LINE_LENGTHS = {'high': ['20km', '50km', '100km'], 'low': ['2km', '5km', '10km', '20km']}

HV_SCHEMES = ['SINGLE_BUS', 'SECTIONALIZED_BUS', 'RING_BUS', 'BREAKER_AND_HALF', 'DOUBLE_BUS']
LV_SCHEMES = ['SINGLE_BUS', 'MAIN_TIE_MAIN', 'SECTIONALIZED_BUS']


def kv_of(tok: str) -> float:
    return float(tok[:-2])


def amps_of(tok: str) -> float:
    return float(tok[:-2]) * 1000 if tok.endswith('kA') else float(tok[:-1])


def ka_token(value: float) -> str:
    return f'{value:g}kA'


def amp_token(value: float) -> str:
    return '4kA' if value == 4000 else f'{value:g}A'


def next_standard(value: float, steps: List[float]) -> Optional[float]:
    for s in steps:
        if s >= value - 1e-9:
            return s
    return None


def mva_options(lv: str) -> List[str]:
    v = kv_of(lv)
    if v <= 4.16:
        return ['5mva', '10mva']
    if v <= 25:
        return ['10mva', '25mva', '50mva']
    if v <= 34.5:
        return ['25mva', '50mva', '75mva']
    if v <= 69:
        return ['75mva', '100mva', '150mva']
    return ['100mva', '150mva', '300mva']


def percentz_options(mva: str) -> List[str]:
    return ['6percentZ', '8percentZ'] if float(mva[:-3]) <= 10 else ['8percentZ', '10percentZ']


def feeder_options(lv: str) -> List[str]:
    return ['600A', '1200A'] if kv_of(lv) <= 34.5 else ['1200A', '2000A']


def lv_sections(intent: Dict) -> int:
    return 1 if intent['lv_scheme'] == 'SINGLE_BUS' else 2


def parallel_transformers(intent: Dict) -> int:
    """Transformers feeding one LV bus section at the same time (the main-tie-main tie is normally open)."""
    n = int(intent['num_transformers'])
    return n // 2 if intent['lv_scheme'] == 'MAIN_TIE_MAIN' else n


def lv_fault_ka(intent: Dict) -> float:
    """LV fault current from the transformers alone (infinite source), in kA."""
    mva, z, lv = float(intent['rated_MVA'][:-3]), float(intent['percentZ'][:-8]) / 100, kv_of(intent['kv_out'])
    return parallel_transformers(intent) * mva / (math.sqrt(3) * lv * z)


def transformer_current_a(intent: Dict, side: str) -> float:
    mva = float(intent['rated_MVA'][:-3])
    return mva * 1000 / (math.sqrt(3) * kv_of(intent['kv_in' if side == 'hv' else 'kv_out']))


def derived_ratings(intent: Dict) -> Optional[Dict]:
    """Ratings the design must use, or None if the intent is infeasible."""
    n_tx, n_lines = int(intent['num_transformers']), int(intent['num_lines'])
    hv_total = n_tx * transformer_current_a(intent, 'hv')
    hv_breaker = next_standard(max(MAIN_BREAKER_FACTOR * hv_total, HV_BREAKER_MIN_A), BREAKER_CONTINUOUS_A)
    lv_main = next_standard(MAIN_BREAKER_FACTOR * transformer_current_a(intent, 'lv'), BREAKER_CONTINUOUS_A)
    lv_int = next_standard(lv_fault_ka(intent), INTERRUPTING_KA)
    line_a = next_standard(hv_total / max(1, n_lines - 1), LINE_AMPACITY_A)
    if None in (hv_breaker, lv_main, lv_int, line_a):
        return None
    return {'hv_breaker_A': hv_breaker, 'lv_main_A': lv_main, 'lv_interrupting_kA': lv_int, 'line_A': line_a}


def max_lines(installed_mva: float) -> int:
    for limit, n in MAX_LINES_BY_MVA:
        if installed_mva <= limit:
            return n
    return MAX_LINES_BY_MVA[-1][1]


def derive_reliability(intent: Dict) -> str:
    n_tx, n_lines = int(intent['num_transformers']), int(intent['num_lines'])
    if n_tx == 1 or n_lines == 1:
        return 'N_0'
    if intent['hv_scheme'] in ('BREAKER_AND_HALF', 'DOUBLE_BUS') and n_tx >= 3 and n_lines >= 3:
        return 'N_2'
    return 'N_1'


def feasibility_problem(intent: Dict) -> Optional[str]:
    """Why an intent cannot be built under the rules, or None if it can."""
    hv, lv = intent['kv_in'], intent['kv_out']
    if lv not in VOLTAGE_PAIRS.get(hv, []):
        return 'voltage pair not allowed'
    n_tx, n_lines, n_feed = (int(intent[k]) for k in ('num_transformers', 'num_lines', 'num_feeders'))
    positions, scheme = n_lines + n_tx, intent['hv_scheme']
    limits = {
        'SINGLE_BUS': n_lines <= 2 and n_tx <= 2,
        'SECTIONALIZED_BUS': 2 <= n_lines <= 4 and 2 <= n_tx <= 4,
        'RING_BUS': 2 <= n_lines <= 4 and 3 <= positions <= 6,
        'BREAKER_AND_HALF': kv_of(hv) >= 115 and n_lines >= 2 and n_tx >= 2 and positions in (4, 6, 8),
        'DOUBLE_BUS': kv_of(hv) >= 69 and 2 <= n_lines <= 4 and 2 <= n_tx <= 4,
    }
    if not limits.get(scheme, False):
        return f'{scheme} does not allow {n_lines} lines and {n_tx} transformers at {hv}'
    lv_scheme = intent['lv_scheme']
    if lv_scheme == 'SINGLE_BUS' and n_tx > 2:
        return 'single LV bus allows at most 2 transformers'
    if lv_scheme == 'MAIN_TIE_MAIN' and (kv_of(lv) >= AIS_MIN_KV or n_tx not in (2, 4)):
        return 'main-tie-main is metal-clad switchgear (below 46 kV) with 2 or 4 transformers'
    if lv_scheme == 'SECTIONALIZED_BUS' and (kv_of(lv) < AIS_MIN_KV or n_tx not in (2, 4)):
        return 'a sectionalized LV bus is used at 46 kV and above with 2 or 4 transformers'
    if n_feed < lv_sections(intent):
        return 'each LV bus section needs a feeder'
    if intent['rated_MVA'] not in mva_options(lv) or intent['percentZ'] not in percentz_options(intent['rated_MVA']):
        return 'transformer rating or impedance outside the range for this voltage'
    if intent['feeder_thermal_A'] not in feeder_options(lv):
        return 'feeder rating outside the range for this voltage'
    ratings = derived_ratings(intent)
    if ratings is None:
        return 'fault or load current exceeds the largest standard rating'
    if amps_of(intent['feeder_thermal_A']) > ratings['lv_main_A']:
        return 'feeder breakers would be rated above the LV main breaker'
    installed_mva = n_tx * float(intent['rated_MVA'][:-3])
    if n_lines > max_lines(installed_mva):
        return f'{n_lines} incoming lines is more than a {installed_mva:g} MVA station justifies'
    # feeders must carry the firm capacity (installed minus the largest transformer) but not be wildly oversized
    installed = n_tx * float(intent['rated_MVA'][:-3])
    firm = installed if n_tx == 1 else installed - float(intent['rated_MVA'][:-3])
    feeder_mva = n_feed * math.sqrt(3) * kv_of(lv) * amps_of(intent['feeder_thermal_A']) / 1000
    if feeder_mva < firm or feeder_mva > 3 * installed:
        return 'feeder capacity does not match transformer capacity'
    if intent['reliability_target'] != derive_reliability(intent):
        return 'reliability target inconsistent with the scheme'
    return None


def sample_intent(rng: random.Random, max_tries: int = 1000) -> Dict:
    """Sample a feasible intent, with the HV scheme chosen uniformly."""
    hv_scheme = rng.choice(HV_SCHEMES)
    for _ in range(max_tries):
        hv = rng.choice(list(VOLTAGE_PAIRS))
        lv = rng.choice(VOLTAGE_PAIRS[hv])
        mva = rng.choice(mva_options(lv))
        intent = {
            'kv_in': hv, 'kv_out': lv, 'hv_scheme': hv_scheme,
            'lv_scheme': rng.choice(LV_SCHEMES),
            'num_lines': str(rng.randint(1, 4)),
            'num_transformers': str(rng.randint(1, 4)),
            'num_feeders': str(rng.randint(2, 8) if kv_of(lv) <= 34.5 else rng.randint(1, 4)),
            'rated_MVA': mva,
            'percentZ': rng.choice(percentz_options(mva)),
            'hv_interrupting_kA': ka_token(rng.choice(HV_FAULT_KA[hv])),
            'feeder_thermal_A': rng.choice(feeder_options(lv)),
            'line_length_km': rng.choice(LINE_LENGTHS['high' if kv_of(hv) >= 230 else 'low']),
        }
        intent['reliability_target'] = derive_reliability(intent)
        if feasibility_problem(intent) is None:
            return intent
    raise RuntimeError(f'could not sample a feasible intent for {hv_scheme}')


# ---------------------------------------------------------------- design builder
class _Builder:
    PREFIX = {'bus': 100, 'breaker': 201, 'coupler': 301, 'bay': 401, 'disconnector': 501,
              'transformer': 601, 'line': 701}

    def __init__(self, intent: Dict):
        self.intent = intent
        self.r = derived_ratings(intent)
        self.counters = defaultdict(int)
        self.tokens: List[str] = ['<START>']

    def new_id(self, kind: str) -> str:
        i = self.PREFIX[kind] + self.counters[kind]
        self.counters[kind] += 1
        return f'{kind}{i}'

    def emit(self, *toks: str):
        self.tokens.extend(toks)

    def bus(self, kv: str) -> str:
        b = self.new_id('bus')
        self.emit('ADD_BUS', 'id=', b, 'kv=', kv)
        return b

    def breaker(self, kv: str, interrupting: float, continuous: float) -> str:
        b = self.new_id('breaker')
        kind = 'SF6' if kv_of(kv) >= SF6_MIN_KV else 'VACUUM'
        self.emit('ADD_BREAKER', 'id=', b, 'kv=', kv, 'interrupting_kA=', ka_token(interrupting),
                  'kind=', kind, 'continuous_A=', amp_token(continuous))
        return b

    def disconnector(self, kv: str, continuous: float, earthing: bool = False) -> str:
        d = self.new_id('disconnector')
        kind = ('EARTH_SWITCH_COMBINED' if earthing else
                'CENTER_BREAK' if kv_of(kv) >= CENTER_BREAK_MIN_KV else 'DOUBLE_BREAK')
        self.emit('ADD_DISCONNECTOR', 'id=', d, 'kv=', kv, 'kind=', kind, 'continuous_A=', amp_token(continuous))
        return d

    def connect(self, items: List[str]):
        self.emit('CONNECT', 'series=', '[')
        for i, item in enumerate(items):
            if i:
                self.emit(',')
            self.emit(item)
        self.emit(']')

    def switched(self, kv: str, interrupting: float, continuous: float, line_side_earthing: bool = False) -> List[str]:
        """A breaker, with disconnectors on both sides at AIS voltages. Returns the series segment."""
        if kv_of(kv) >= AIS_MIN_KV:
            d1 = self.disconnector(kv, continuous)
            b = self.breaker(kv, interrupting, continuous)
            d2 = self.disconnector(kv, continuous, earthing=line_side_earthing)
            return [d1, b, d2]
        return [self.breaker(kv, interrupting, continuous)]


def build_design(intent: Dict) -> List[str]:
    """The single correct token sequence for an intent."""
    problem = feasibility_problem(intent)
    if problem:
        raise ValueError(f'infeasible intent: {problem}')
    B = _Builder(intent)
    r, hv, lv = B.r, intent['kv_in'], intent['kv_out']
    hv_int, lv_int = float(intent['hv_interrupting_kA'][:-2]), r['lv_interrupting_kA']
    n_lines, n_tx, n_feed = (int(intent[k]) for k in ('num_lines', 'num_transformers', 'num_feeders'))
    scheme, lv_scheme = intent['hv_scheme'], intent['lv_scheme']

    # positions on the HV side, lines and transformers interleaved
    lines_q, tx_q = [('line', i) for i in range(n_lines)], [('tx', j) for j in range(n_tx)]
    positions = []
    while lines_q or tx_q:
        if lines_q:
            positions.append(lines_q.pop(0))
        if tx_q:
            positions.append(tx_q.pop(0))

    # 1. buses
    if scheme == 'SINGLE_BUS':
        hv_buses = [B.bus(hv)]
    elif scheme in ('SECTIONALIZED_BUS', 'DOUBLE_BUS'):
        hv_buses = [B.bus(hv), B.bus(hv)]
    elif scheme == 'RING_BUS':
        hv_buses = [B.bus(hv) for _ in positions]
    else:  # BREAKER_AND_HALF: two main buses, then two nodes per diameter
        hv_buses = [B.bus(hv), B.bus(hv)] + [B.bus(hv) for _ in positions]
    lv_buses = [B.bus(lv) for _ in range(lv_sections(intent))]

    # 2. lines and transformers
    lines = []
    for _ in range(n_lines):
        line = B.new_id('line')
        B.emit('ADD_LINE', 'id=', line, 'kv=', hv, 'kind=', 'OHL', 'length_km=', intent['line_length_km'],
               'thermal_A=', amp_token(r['line_A']))
        lines.append(line)
    auto = kv_of(hv) / kv_of(lv) <= 3.0 and kv_of(lv) >= 69
    kind = 'AUTO' if auto else 'TWO_WINDING'
    vector = 'YN0' if auto else ('Dyn1' if kv_of(lv) <= 34.5 else 'YNd1')
    transformers = []
    for _ in range(n_tx):
        tx = B.new_id('transformer')
        B.emit('ADD_TRANSFORMER', 'id=', tx, 'kind=', kind, 'kv_in=', hv, 'kv_out=', lv, 'tert_kv=', lv,
               'rated_MVA=', intent['rated_MVA'], 'vector_group=', vector, 'percentZ=', intent['percentZ'])
        transformers.append(tx)

    # 3. HV switching: where each position attaches, and its breaker (None if the scheme provides it)
    hvA = r['hv_breaker_A']
    attach: Dict[Tuple[str, int], Tuple[str, bool]] = {}   # position -> (node, has own breaker)
    if scheme in ('SINGLE_BUS', 'SECTIONALIZED_BUS', 'DOUBLE_BUS'):
        for k, pos in enumerate(positions):
            node = hv_buses[k % 2] if scheme == 'SECTIONALIZED_BUS' else hv_buses[0]
            attach[pos] = (node, True)
        if scheme in ('SECTIONALIZED_BUS', 'DOUBLE_BUS'):
            coupler = B.new_id('coupler')
            B.emit('ADD_COUPLER', 'id=', coupler, 'kv=', hv, 'from_bus=', hv_buses[0], 'to_bus=', hv_buses[1])
            B.connect([hv_buses[0]] + B.switched(hv, hv_int, hvA) + [hv_buses[1]])
    elif scheme == 'RING_BUS':
        k = len(positions)
        for i in range(k):
            B.connect([hv_buses[i]] + B.switched(hv, hv_int, hvA) + [hv_buses[(i + 1) % k]])
        for pos, node in zip(positions, hv_buses):
            attach[pos] = (node, False)
    else:  # BREAKER_AND_HALF
        bus_a, bus_b, nodes = hv_buses[0], hv_buses[1], hv_buses[2:]
        for d in range(len(positions) // 2):
            n1, n2 = nodes[2 * d], nodes[2 * d + 1]
            B.connect([bus_a] + B.switched(hv, hv_int, hvA) + [n1])
            B.connect([n1] + B.switched(hv, hv_int, hvA) + [n2])
            B.connect([n2] + B.switched(hv, hv_int, hvA) + [bus_b])
            attach[positions[2 * d]], attach[positions[2 * d + 1]] = (n1, False), (n2, False)

    def hv_segment(node: str, own_breaker: bool, line: bool) -> List[str]:
        if own_breaker:
            seg = B.switched(hv, hv_int, hvA, line_side_earthing=line)
            if scheme == 'DOUBLE_BUS':  # second bus selector disconnector to the other main bus
                selector = B.disconnector(hv, hvA)
                B.connect([hv_buses[1], selector, seg[1]])
            return [node] + seg
        return [node, B.disconnector(hv, hvA, earthing=line)]

    # 4. line bays
    for pos in positions:
        if pos[0] == 'line':
            node, own = attach[pos]
            B.connect(hv_segment(node, own, line=True) + [lines[pos[1]]])

    # 5. transformer bays: HV connection, transformer, LV main breaker, LV bus
    for pos in positions:
        if pos[0] == 'tx':
            node, own = attach[pos]
            j = pos[1]
            series = hv_segment(node, own, line=False) + [transformers[j]]
            series += B.switched(lv, lv_int, r['lv_main_A']) + [lv_buses[j % len(lv_buses)]]
            B.connect(series)

    # 6. LV bus tie
    if len(lv_buses) == 2:
        coupler = B.new_id('coupler')
        B.emit('ADD_COUPLER', 'id=', coupler, 'kv=', lv, 'from_bus=', lv_buses[0], 'to_bus=', lv_buses[1])
        B.connect([lv_buses[0]] + B.switched(lv, lv_int, r['lv_main_A']) + [lv_buses[1]])

    # 7. feeders, alternating between LV sections
    feeder_A = amps_of(intent['feeder_thermal_A'])
    for f in range(n_feed):
        B.connect([lv_buses[f % len(lv_buses)]] + B.switched(lv, lv_int, feeder_A, line_side_earthing=True))

    B.emit('EMIT_SPEC', '<END>')
    return B.tokens


# ---------------------------------------------------------------- design checker
def parse_tokens(tokens: List[str]) -> Tuple[Dict[str, Dict], List[List[str]]]:
    """Objects {id: {'type', params...}} and CONNECT series from a token sequence (best effort)."""
    objects, series, i = {}, [], 0
    toks = [t for t in tokens if t not in ('<START>', '<END>', '<PAD>')]
    while i < len(toks):
        t = toks[i]
        if t.startswith('ADD_'):
            params, i = {}, i + 1
            while i + 1 < len(toks) and toks[i].endswith('='):
                params[toks[i][:-1]] = toks[i + 1]
                i += 2
            if 'id' in params:
                objects[params['id']] = {'type': t[4:], **params}
        elif t == 'CONNECT':
            items, i = [], i + 1
            while i < len(toks) and toks[i] != ']':
                if toks[i] not in ('series=', '[', ','):
                    items.append(toks[i])
                i += 1
            series.append(items)
            i += 1
        else:
            i += 1
    return objects, series


def check_design(tokens: List[str], intent: Dict) -> List[str]:
    """Engineering rule violations in a design, judged against its intent. Empty list = passes."""
    problems: List[str] = []
    objects, series = parse_tokens(tokens)
    r = derived_ratings(intent)
    if r is None:
        return ['intent is infeasible']
    hv, lv = intent['kv_in'], intent['kv_out']
    by_type = defaultdict(list)
    for oid, o in objects.items():
        by_type[o['type']].append(oid)

    # counts requested by the intent
    feeders = [s for s in series if s and objects.get(s[0], {}).get('type') == 'BUS'
               and objects[s[0]].get('kv') == lv
               and not any(objects.get(x, {}).get('type') in ('BUS', 'TRANSFORMER', 'LINE') for x in s[1:])]
    for label, found, want in (('lines', len(by_type['LINE']), intent['num_lines']),
                               ('transformers', len(by_type['TRANSFORMER']), intent['num_transformers']),
                               ('feeders', len(feeders), intent['num_feeders'])):
        if found != int(want):
            problems.append(f'{found} {label}, intent asks for {want}')

    # transformer data
    for t in by_type['TRANSFORMER']:
        o = objects[t]
        for key in ('kv_in', 'kv_out', 'rated_MVA', 'percentZ'):
            if o.get(key) != intent[key]:
                problems.append(f'{t} {key}={o.get(key)}, intent says {intent[key]}')

    # voltage consistency along each series; a transformer switches from kv_in to kv_out
    for s in series:
        side = None
        for x in s:
            o = objects.get(x)
            if o is None:
                problems.append(f'series references undeclared {x}')
                continue
            if o['type'] == 'TRANSFORMER':
                if side is not None and side != o.get('kv_in'):
                    problems.append(f'{x} HV side connected at {side}')
                side = o.get('kv_out')
            elif side is None:
                side = o.get('kv')
            elif o.get('kv') != side:
                problems.append(f'{x} at {o.get("kv")} connected to {side} equipment')

    # breaker ratings and kinds
    neighbors = defaultdict(set)
    for s in series:
        for a, b in zip(s, s[1:]):
            neighbors[a].add(b); neighbors[b].add(a)
    feeder_breakers = {x for s in feeders for x in s if objects.get(x, {}).get('type') == 'BREAKER'}

    # equipment declared but left out of every CONNECT has no role, so only that is reported for it
    # (buses, bays and couplers attach through their own parameters)
    unconnected = {x for x in objects if x not in neighbors
                   and objects[x]['type'] in ('BREAKER', 'DISCONNECTOR', 'TRANSFORMER', 'LINE')}
    for x in sorted(unconnected):
        problems.append(f'{x} declared but never connected')

    for b in by_type['BREAKER']:
        if b in unconnected:
            continue
        o = objects[b]
        kv = o.get('kv', '0kv')
        need_int = float(intent['hv_interrupting_kA'][:-2]) if kv == hv else r['lv_interrupting_kA']
        if float(o.get('interrupting_kA', '0kA')[:-2]) < need_int:
            problems.append(f'{b} interrupting {o.get("interrupting_kA")} below fault level {need_int:g} kA')
        need_a = (r['hv_breaker_A'] if kv == hv else
                  amps_of(intent['feeder_thermal_A']) if b in feeder_breakers else r['lv_main_A'])
        if amps_of(o.get('continuous_A', '0A')) < need_a:
            problems.append(f'{b} continuous {o.get("continuous_A")} below required {need_a:g} A')
        if b in feeder_breakers and amps_of(o.get('continuous_A', '0A')) > r['lv_main_A']:
            problems.append(f'{b} feeder rated above the LV main breaker ({r["lv_main_A"]:g} A)')
        want_kind = 'SF6' if kv_of(kv) >= SF6_MIN_KV else 'VACUUM'
        if o.get('kind') != want_kind:
            problems.append(f'{b} is {o.get("kind")}, expected {want_kind} at {kv}')
        if kv_of(kv) >= AIS_MIN_KV:
            isolated = any(i > 0 and i < len(s) - 1 and objects.get(s[i - 1], {}).get('type') == 'DISCONNECTOR'
                           and objects.get(s[i + 1], {}).get('type') == 'DISCONNECTOR'
                           for s in series for i, x in enumerate(s) if x == b)
            if not isolated:
                problems.append(f'{b} lacks disconnectors on both sides')
    for d in by_type['DISCONNECTOR']:
        for nb in neighbors[d]:
            if objects.get(nb, {}).get('type') == 'BREAKER' and \
                    amps_of(objects[d].get('continuous_A', '0A')) < amps_of(objects[nb].get('continuous_A', '0A')):
                problems.append(f'{d} rated below adjacent {nb}')

    # line ampacity
    for ln in by_type['LINE']:
        if amps_of(objects[ln].get('thermal_A', '0A')) < r['line_A']:
            problems.append(f'{ln} ampacity below required {r["line_A"]:g} A')

    # every LV bus reachable from an incoming line
    reached, frontier = set(by_type['LINE']), list(by_type['LINE'])
    while frontier:
        x = frontier.pop()
        for nb in neighbors[x]:
            if nb not in reached:
                reached.add(nb); frontier.append(nb)
    for b in by_type['BUS']:
        if b not in reached:
            problems.append(f'{b} not connected to any incoming line')
    return problems
