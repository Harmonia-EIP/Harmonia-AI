"""The pure pieces of scripts/v3/learning_curves.py (#49): splits, nested parts, agreement, power."""

import numpy as np
import pytest

from scripts.v3 import learning_curves as L


def test_split_keeps_each_group_on_one_side():
    groups = np.repeat(np.arange(50), 3)
    train, held = L.split_groups(groups, 0.2)
    assert len(set(groups[train]) & set(groups[held])) == 0
    assert len(np.unique(groups[held])) == 10
    assert sorted(np.concatenate([train, held])) == list(range(150))


def test_split_is_fixed_by_its_seed():
    groups = np.arange(100)
    assert np.array_equal(L.split_groups(groups, 0.1)[1], L.split_groups(groups, 0.1)[1])
    assert not np.array_equal(L.split_groups(groups, 0.1, seed=0)[1], L.split_groups(groups, 0.1, seed=1)[1])


def test_nested_parts_grow_inside_each_other():
    items = np.arange(200) * 3
    quarter, half, whole = (set(L.nested_part(items, f)) for f in (0.25, 0.5, 1.0))
    assert len(quarter) == 50 and len(half) == 100 and whole == set(items)
    assert quarter <= half <= whole
    assert len(L.nested_part(items, 0.0)) == 0


def test_audio_groups_join_pairs_of_one_sound():
    a, b = np.ones(4, dtype=np.float32), np.arange(4, dtype=np.float32)
    groups = L.audio_groups(np.stack([a, b, a, b, b]))
    assert list(groups) == [0, 1, 0, 1, 1]


def test_one_per_group_has_a_single_right_answer():
    groups = np.array([0, 0, 1, 1, 2, 3, 3])
    rows = L.one_per_group(np.arange(7), groups, count=10)
    assert len(rows) == 4 and len(set(groups[rows])) == 4
    assert len(L.one_per_group(np.arange(7), groups, count=2)) == 2


def test_setup_refuses_unknown_settings():
    assert L.setup_of({"a": 1, "b": 2}, {"b": 3}) == {"a": 1, "b": 3}
    with pytest.raises(ValueError):
        L.setup_of({"a": 1}, {"c": 3})


def test_spearman_ranks_and_ties():
    assert L.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert L.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert np.isnan(L.spearman([1, 1, 1], [1, 2, 3]))
    assert L.spearman([1, 1, 2, 3], [1, 2, 3, 4]) > 0.9


def test_pairwise_agreement_counts_only_pairs_the_ear_tells_apart():
    items = [("p", 5, 0.3), ("p", 2, 0.1), ("p", 2, 0.4),  # 5>2 judge agrees once, disagrees once; 2=2 skipped
             ("q", 1, 0.2), ("q", 4, 0.5)]  # agrees
    share, pairs = L.pairwise_agreement(items)
    assert pairs == 3
    assert share == pytest.approx(2 / 3)


def test_power_of_a_listening_round():
    assert L.detectable(1.5, 36) == pytest.approx(2.8 * 1.5 / 6)
    assert L.prompts_needed(1.5, 0.5) == int(np.ceil((2.8 * 1.5 / 0.5) ** 2))
    assert L.detectable(1.5, L.prompts_needed(1.5, 0.3)) <= 0.3


def test_verdict_against_the_seeds_spread():
    assert L.verdict(0.05, 0.01) == "helps"
    assert L.verdict(-0.05, 0.01) == "hurts"
    assert L.verdict(0.015, 0.01) == "no effect"
    assert L.verdict(float("nan"), 0.01) == "n/a"


def test_training_set_follows_s2s_composition():
    rng = np.random.default_rng(0)
    data = {"x_bank": rng.normal(size=(5, 4)), "cond_bank": rng.normal(size=(5, 2, 3)),
            "x_rec": rng.normal(size=(4, 4)), "own": rng.normal(size=(4, 2, 3)), "heard": rng.normal(size=(4, 3)),
            "owners": np.array([0, 0, 1, 3]), "aims": rng.normal(size=(4, 3))}
    x, cond = L.generator_training_set(data, np.array([0, 3]), np.array([1, 2]))
    # 2 bank presets, 2 imitations heard as themselves, 2 as their recording, 3 texts of recordings 0 and 3
    assert x.shape == (9, 4) and cond.shape == (9, 2, 3)
    assert np.allclose(x[6:], data["x_rec"][[0, 0, 3]])
    assert np.allclose(cond[4:6, 1], data["heard"][[0, 3]])
    assert np.allclose(cond[6:, 0], data["aims"][[0, 1, 3]])
