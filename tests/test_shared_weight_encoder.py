import numpy as np
import pytest

from sts2_env.gym_env.run_env import (
    ITEM_CANDIDATE_COUNT,
    ITEM_CANDIDATE_FEATURES,
    ITEM_CANDIDATE_START,
    ITEM_KIND_FEATURES,
    RUN_OBS_SIZE,
    STS2RunEnv,
)


def test_run_item_encoder_is_permutation_equivariant_for_candidates():
    torch = pytest.importorskip("torch")
    pytest.importorskip("stable_baselines3")

    from scripts.shared_weight_encoder import STS2RunItemExtractor

    env = STS2RunEnv(start_with_neow=False)
    extractor = STS2RunItemExtractor(env.observation_space)
    first = np.zeros(RUN_OBS_SIZE, dtype=np.float32)
    second = np.zeros(RUN_OBS_SIZE, dtype=np.float32)
    candidate_rows = first[ITEM_CANDIDATE_START:].reshape(
        ITEM_CANDIDATE_COUNT,
        ITEM_CANDIDATE_FEATURES,
    )
    candidate_rows[0, 0] = 1.0
    candidate_rows[0, ITEM_KIND_FEATURES] = 1.0
    candidate_rows[1, 0] = 1.0
    candidate_rows[1, ITEM_KIND_FEATURES + 1] = 1.0
    second_rows = second[ITEM_CANDIDATE_START:].reshape(
        ITEM_CANDIDATE_COUNT,
        ITEM_CANDIDATE_FEATURES,
    )
    second_rows[0] = candidate_rows[1]
    second_rows[1] = candidate_rows[0]

    with torch.no_grad():
        first_features = extractor(torch.from_numpy(first).unsqueeze(0))
        second_features = extractor(torch.from_numpy(second).unsqueeze(0))

    assert first_features.shape == (1, extractor.features_dim)
    assert torch.isfinite(first_features).all()
    item_start = extractor.global_embed_dim
    item_end = item_start + ITEM_CANDIDATE_COUNT * extractor.item_embed_dim
    first_items = first_features[:, item_start:item_end].reshape(
        1,
        ITEM_CANDIDATE_COUNT,
        extractor.item_embed_dim,
    )
    second_items = second_features[:, item_start:item_end].reshape(
        1,
        ITEM_CANDIDATE_COUNT,
        extractor.item_embed_dim,
    )
    first_pool = first_features[:, item_end:item_end + extractor.item_embed_dim]
    second_pool = second_features[:, item_end:item_end + extractor.item_embed_dim]

    assert torch.allclose(first_items[:, 0], second_items[:, 1])
    assert torch.allclose(first_items[:, 1], second_items[:, 0])
    assert torch.allclose(first_pool, second_pool)
    env.close()
