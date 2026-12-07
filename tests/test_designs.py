import os
import random
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from src.specgen.designs import (HV_SCHEMES, build_design, check_design, derived_ratings, feasibility_problem,
                                 lv_fault_ka, sample_intent)
from src.specgen.grammar_enforcer import GrammarEnforcer
from src.specgen.vocabulary import ActionVocabulary

G = GrammarEnforcer(ActionVocabulary())

INTENT = {
    'kv_in': '138kv', 'kv_out': '13.8kv', 'hv_scheme': 'RING_BUS', 'lv_scheme': 'MAIN_TIE_MAIN',
    'num_lines': '2', 'num_transformers': '2', 'num_feeders': '4', 'rated_MVA': '25mva', 'percentZ': '8percentZ',
    'hv_interrupting_kA': '40kA', 'feeder_thermal_A': '600A', 'line_length_km': '10km', 'reliability_target': 'N_1',
}


@pytest.fixture(scope='module')
def sampled():
    rng = random.Random(123)
    return [sample_intent(rng) for _ in range(150)]


def test_example_intent_is_feasible():
    assert feasibility_problem(INTENT) is None


def test_generated_designs_pass_every_check(sampled):
    for intent in sampled:
        tokens = build_design(intent)
        assert check_design(tokens, intent) == []
        assert G.is_grammatical(tokens)
        assert G.validate_sequence(tokens) == (True, None)


def test_every_hv_scheme_is_sampled(sampled):
    assert {i['hv_scheme'] for i in sampled} == set(HV_SCHEMES)


def test_design_is_deterministic():
    assert build_design(INTENT) == build_design(dict(INTENT))


def test_ratings_follow_load_and_fault_current():
    # 25 MVA at 13.8 kV, 8% impedance: 1.05 kA load, 13.1 kA fault from one transformer (tie normally open)
    assert lv_fault_ka(INTENT) == pytest.approx(13.07, abs=0.01)
    r = derived_ratings(INTENT)
    assert r['lv_interrupting_kA'] == 16
    assert r['lv_main_A'] == 2000          # 1.25 x 1046 A -> next standard rating
    assert r['hv_breaker_A'] == 1200       # HV breakers are at least 1200 A


@pytest.mark.parametrize('change, problem', [
    ({'kv_out': '4.16kv'}, 'voltage pair'),
    ({'lv_scheme': 'SINGLE_BUS', 'num_transformers': '3'}, 'at most 2 transformers'),
    ({'reliability_target': 'N_2'}, 'reliability'),
    ({'num_feeders': '1'}, 'feeder'),
    ({'rated_MVA': '10mva', 'percentZ': '8percentZ', 'feeder_thermal_A': '1200A', 'num_feeders': '2'},
     'above the LV main breaker'),                   # 10 MVA at 13.8 kV has a 600 A main breaker
    ({'num_lines': '3', 'num_transformers': '1', 'lv_scheme': 'SINGLE_BUS', 'reliability_target': 'N_0'},
     'station justifies'),                            # 25 MVA station with 3 lines
])
def test_infeasible_intents_are_rejected(change, problem):
    assert problem in feasibility_problem({**INTENT, **change})


def test_checker_catches_underrated_breaker():
    tokens = build_design(INTENT)
    i = tokens.index('interrupting_kA=')
    bad = tokens[:i + 1] + ['10kA'] + tokens[i + 2:]
    assert any('below fault level' in p for p in check_design(bad, INTENT))


def test_checker_catches_voltage_mismatch():
    tokens = build_design(INTENT)
    i = tokens.index('kv_out=')
    bad = tokens[:i + 1] + ['25kv'] + tokens[i + 2:]          # first transformer now steps down to 25 kV
    assert any('kv_out' in p for p in check_design(bad, INTENT))


def test_checker_catches_feeder_above_main():
    tokens = build_design(INTENT)
    feeder_breaker = tokens.index('continuous_A=', len(tokens) - 15)   # last breaker is a feeder
    bad = tokens[:feeder_breaker + 1] + ['3000A'] + tokens[feeder_breaker + 2:]
    assert any('above the LV main breaker' in p for p in check_design(bad, INTENT))


def test_checker_catches_missing_feeder():
    tokens = build_design(INTENT)
    last_connect = len(tokens) - 1 - tokens[::-1].index('CONNECT')
    bad = tokens[:last_connect] + ['EMIT_SPEC', '<END>']
    assert any('feeders' in p for p in check_design(bad, INTENT))


def test_checker_reports_unconnected_breaker_once():
    tokens = build_design(INTENT)
    last_connect = len(tokens) - 1 - tokens[::-1].index('CONNECT')
    bad = tokens[:last_connect] + ['EMIT_SPEC', '<END>']          # last feeder breaker declared, never connected
    problems = check_design(bad, INTENT)
    assert any('declared but never connected' in p for p in problems)
    assert not any('below required' in p or 'lacks disconnectors' in p for p in problems)
