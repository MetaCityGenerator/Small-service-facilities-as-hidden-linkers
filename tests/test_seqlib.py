"""Unit tests of the shared functions (sites, null models, exact expectations) on synthetic streets."""
from collections import Counter

import numpy as np
import pandas as pd
import pytest

import seqlib as sq
from synthetic import street_sequences, table_of_sites


@pytest.fixture(scope="module")
def city():
    rng = np.random.default_rng(1)
    po = table_of_sites(street_sequences(300, rng, ordered=True))
    _, sites = sq.make_sites(po, 3.0)
    lab, cats = sq.codes(sites.l2.values)
    return po, sites, lab, sites.cid.values.astype(np.int64), len(cats)


def per_street(lab, cid):
    return [Counter(lab[cid == s]) for s in np.unique(cid)]


def test_sites_merge_places_within_radius():
    po = pd.DataFrame({"poi_id": list("abcde"), "street_id": ["s1"] * 5, "l2": ["restaurant", "restaurant", "hotel", "school", "school"],
                       "l1": ["food_and_drink", "food_and_drink", "lodging", "education", "education"],
                       "x": [10.0, 11.5, 20.0, 40.0, 42.9], "cid": [0] * 5})
    site, sites = sq.make_sites(po, 3.0)
    assert site.tolist() == [0, 0, 1, 2, 2]
    assert sites.n_pois.tolist() == [2, 1, 2]
    assert sites.l2.tolist() == ["restaurant", "hotel", "school"]
    assert len(sq.make_sites(po, 0.0)[1]) == 5              # radius 0 keeps every place


def test_one_place_per_site_when_far_apart(city):
    po, sites, *_ = city
    assert len(sites) == len(po)


def test_street_shuffle_keeps_what_each_street_contains(city):
    _, _, lab, cid, _ = city
    s = sq.shuffle_street(lab, cid, np.random.default_rng(2))
    assert per_street(s, cid) == per_street(lab, cid)
    assert (s != lab).any()


def test_city_shuffle_keeps_how_common_each_label_is(city):
    _, _, lab, cid, _ = city
    s = sq.shuffle_city(lab, np.random.default_rng(3))
    assert Counter(s) == Counter(lab)
    assert per_street(s, cid) != per_street(lab, cid)


def test_pair_preserving_shuffle_keeps_pairs_composition_and_ends(city):
    _, _, lab, cid, K = city
    s = sq.shuffle_doublet(lab, cid, np.random.default_rng(4))
    assert per_street(s, cid) == per_street(lab, cid)
    a0, b0 = sq.adjacent(lab, cid)
    a1, b1 = sq.adjacent(s, cid)
    assert Counter(zip(a0, b0)) == Counter(zip(a1, b1))     # the same directed pairs of neighbours
    first = np.r_[True, cid[1:] != cid[:-1]]
    last = np.r_[cid[1:] != cid[:-1], True]
    assert (s[first] == lab[first]).all() and (s[last] == lab[last]).all()
    assert (sq.pair_counts(s, cid, K) == sq.pair_counts(lab, cid, K)).all()


def test_exact_expectation_under_street_shuffle_matches_simulation(city):
    _, _, lab, cid, _ = city
    rng = np.random.default_rng(5)
    sim = np.mean([sq.same_adjacent(sq.shuffle_street(lab, cid, rng), cid)[0] for _ in range(400)])
    assert sq.expected_same_N2(lab, cid) == pytest.approx(sim, rel=0.02)


def test_exact_expectation_under_city_shuffle_matches_simulation(city):
    _, _, lab, cid, _ = city
    rng = np.random.default_rng(6)
    sim = np.mean([sq.same_adjacent(sq.shuffle_city(lab, rng), cid)[0] for _ in range(400)])
    assert sq.expected_same_N1(lab, cid) == pytest.approx(sim, rel=0.03)


def test_pair_expectations_sum_to_the_number_of_neighbouring_pairs(city):
    _, _, lab, cid, K = city
    U, E = sq.pair_counts(lab, cid, K), sq.pair_expect_N2(lab, cid, K)
    n_pairs = len(sq.adjacent(lab, cid)[0])
    upper = np.triu_indices(K)
    assert U[upper].sum() == n_pairs
    assert E[upper].sum() == pytest.approx(n_pairs, rel=1e-4)
    rng = np.random.default_rng(7)
    sim = np.mean([sq.pair_counts(sq.shuffle_street(lab, cid, rng), cid, K) for _ in range(300)], axis=0)
    big = E > 50
    assert np.allclose(sim[big], E[big], rtol=0.06)


def test_like_with_like_splits_into_two_layers(city):
    """ln(O/E1) = ln(E2/E1) + ln(O/E2); runs of like labels put O above E2, and street mixes put E2 above E1."""
    _, _, lab, cid, _ = city
    O, _ = sq.same_adjacent(lab, cid)
    E2, E1 = sq.expected_same_N2(lab, cid), sq.expected_same_N1(lab, cid)
    assert np.log(O / E1) == pytest.approx(np.log(E2 / E1) + np.log(O / E2))
    assert O / E2 > 1.5 and E2 / E1 > 1.5


def test_no_order_effect_on_shuffled_streets():
    rng = np.random.default_rng(8)
    po = table_of_sites(street_sequences(600, rng, ordered=False))
    _, sites = sq.make_sites(po, 3.0)
    lab, _ = sq.codes(sites.l2.values)
    cid = sites.cid.values.astype(np.int64)
    O, _ = sq.same_adjacent(lab, cid)
    assert O / sq.expected_same_N2(lab, cid) == pytest.approx(1.0, abs=0.06)
    assert sq.expected_same_N2(lab, cid) / sq.expected_same_N1(lab, cid) > 1.5
