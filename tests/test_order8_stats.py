"""Statistical regression tests: artificial values only, never benchmark evidence."""
from __future__ import annotations

import itertools
import random

import numpy as np
import pytest
from scipy.stats import wilcoxon
from scripts import analyze_order8_mega as s


def rows():
    # Always pair using case IDs, not input row positions.
    return [dict(case_id=cid, group=g, method=m, lpips=.1+i/50+j/500,
                 ssim=.9-i/100+j/500, mae=10+i+j/5, psnr=20-i+j/10,
                 eval_elapsed_s=.3, eval_peak_vram_mib=399)
            for i,(cid,g) in enumerate(s.GROUP.items()) for j,m in enumerate(s.METHODS)]


def test_exact_wilcoxon_matches_scipy_without_ties():
    a = [1., 4., 9., 2., 5., 7., 3., 6.]
    b = [0., 0., 0., 0., 0., 0., 0., 0.]
    a[2] *= -1; a[3] *= -1
    computed = s.paired(a, b)
    expected = wilcoxon(a,b,method="exact", alternative="two-sided")
    assert computed["p_raw"] == expected.pvalue
    assert computed["statistic"] == expected.statistic
    assert (computed["wins"], computed["ties"], computed["losses"]) == (2,0,6)


def test_midrank_distribution_conditions_on_ties_and_omits_zeros():
    a, b = [0.,1.,1.,-2.,3.], [0.]*5
    ranks = np.array([1.5,1.5,3.,4.])
    positive_sum = 7.
    observed = min(positive_sum,ranks.sum()-positive_sum)
    ts = [min(ranks[mask].sum(),ranks[~mask].sum()) for t in itertools.product((False,True),repeat=4)
          for mask in [np.array(t)]]
    assert s.paired(a,b)["p_raw"] == np.mean(np.array(ts)<=observed)
    assert s.paired(a,b)["n_nonzero"] == 4


def test_n4_floor_and_all_ties():
    assert s.paired([1,2,3,4],[0]*4)["p_raw"] == .125
    tied = s.paired([1,1,1,1],[1,1,1,1])
    assert tied["p_raw"] == 1. and tied["statistic"] == 0. and tied["ties"] == 4


def test_reversing_direction_exchanges_wins_and_losses():
    x = s.paired([1,1,4,5],[2,1,3,6],-1)
    y = s.paired([1,1,4,5],[2,1,3,6],1)
    assert (x["wins"],x["ties"],x["losses"]) == (2,1,1)
    assert (y["wins"],y["ties"],y["losses"]) == (1,1,2)
    assert x["mean_gain"] == -y["mean_gain"] and x["p_raw"] == y["p_raw"]


def test_exact_zero_threshold_and_unmatched_pairs():
    assert s.paired([.3,.1],[.1+.2,.10000000000000001])["ties"] == 2
    for a,b in [([1,2],[0]),([float("nan")],[0]),([],[1]),([2]*13,[1]*13)]:
        with pytest.raises(ValueError):
            s.paired(a,b)


def test_holm_and_bootstrap_endpoint_values():
    assert np.allclose(s.holm([.02,.01,.7,.016]),[.048,.04,.7,.048])
    draws = np.array([[0,0],[0,1],[1,0],[1,1]])
    v = s.bootstrap_summary([0,2],draws)
    assert (v["n"],v["mean"]) == (2,1)
    assert v["sd"] == pytest.approx(2**.5)
    assert (v["ci_low"],v["ci_high"]) == pytest.approx((.075,1.925))
    assert s.bootstrap_summary([1,1],draws)["ci_low"] == 1


@pytest.mark.parametrize("damage", ["missing","duplicate","bad_group","nan","no_gpu_telemetry"])
def test_fail_closed_for_incomplete_or_unusable_matrix(damage):
    data = rows()
    if damage=="missing":
        data.pop()
    elif damage=="duplicate":
        data[-1]=data[0]
    elif damage=="bad_group":
        data[0]["group"]="B"
    elif damage=="nan":
        data[0]["lpips"]="nan"
    else:
        data[0]["eval_peak_vram_mib"]="0"
    with pytest.raises(ValueError):
        s.index_rows(data)


def test_order_and_seed_are_reproducible_and_all_pairs_exported():
    data = rows()
    m1, t1 = s.analyze(data)
    random.Random(1337).shuffle(data)
    m2, t2 = s.analyze(data)
    assert m1 == m2 and t1 == t2
    assert len(t1) == 3*len(s.QUALITY)*15
    assert {r["n_cases"] for r in t1} == {4,8,12}
    assert all(r["wins"]+r["ties"]+r["losses"] == r["n_cases"] and
               r["p_holm"]>=r["p_raw"] for r in t1)
    r = next(t for t in t1 if t["subset"]=="hard_8" and t["metric"]=="lpips" and
             t["method"]=="sdxl25" and t["comparator"]=="poisson")
    assert r["losses"] == 8 and r["p_raw"] == 2/2**8
    assert m1["hard_8"]["feather"]["lpips"]["n"] == 8
