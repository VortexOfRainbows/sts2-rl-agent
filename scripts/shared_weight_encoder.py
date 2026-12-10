import gymnasium as gym
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from sts2_env.gym_env.observation import OBS_SIZE as COMBAT_OBS_SIZE
from sts2_env.gym_env.run_env import (
    ITEM_CANDIDATE_COUNT,
    ITEM_CANDIDATE_FEATURES,
    ITEM_CANDIDATE_START,
    ITEM_ID_BITS,
    ITEM_ID_COUNT,
    ITEM_KIND_FEATURES,
    _ITEM_METADATA_FEATURES,
    _RUN_STATE_SIZE,
)


class STS2EntityExtractor(BaseFeaturesExtractor):
    def __init__(
        self,
        observation_space: gym.spaces.Box,
        # encode_observation() layout
        player_slice: slice = slice(0, 11),
        hand_slice: slice = slice(11, 61),      # 10 hand slots * 5 features
        num_hand_slots: int = 10,
        pile_slice: slice = slice(61, 67),      # 6 pile slots
        enemy_slice: slice = slice(67, 217),    # 150 enemies
        num_enemy_slots: int = 6,
        run_slice: slice = slice(217, 237),      # 20 run-level features
        card_embed_dim: int = 32,
        enemy_embed_dim: int = 32,
        global_embed_dim: int = 64,
    ):
        # Compute total output dim before calling super().__init__
        total_features_dim = (
            global_embed_dim
            + (num_hand_slots * card_embed_dim)
            + card_embed_dim
            + (num_enemy_slots * enemy_embed_dim)
            + enemy_embed_dim
        )
        super().__init__(observation_space, features_dim=total_features_dim)

        self.player_slice = player_slice
        self.hand_slice = hand_slice
        self.num_hand_slots = num_hand_slots
        self.pile_slice = pile_slice
        self.enemy_slice = enemy_slice
        self.num_enemy_slots = num_enemy_slots
        self.run_slice = run_slice

        player_dim = player_slice.stop - player_slice.start
        pile_dim = pile_slice.stop - pile_slice.start
        run_dim = run_slice.stop - run_slice.start
        card_feat_dim = (hand_slice.stop - hand_slice.start) // num_hand_slots
        enemy_feat_dim = (enemy_slice.stop - enemy_slice.start) // num_enemy_slots

        # Shared encoder applied identically to every hand slot
        self.card_encoder = nn.Sequential(
            nn.Linear(card_feat_dim, 64),
            nn.ReLU(),
            nn.Linear(64, card_embed_dim),
            nn.ReLU(),
        )

        # Shared encoder applied identically to every enemy slot
        self.enemy_encoder = nn.Sequential(
            nn.Linear(enemy_feat_dim, 64),
            nn.ReLU(),
            nn.Linear(64, enemy_embed_dim),
            nn.ReLU(),
        )

        # Encoder for global combat + run-level features
        self.global_encoder = nn.Sequential(
            nn.Linear(player_dim + pile_dim + run_dim, 64),
            nn.ReLU(),
            nn.Linear(64, global_embed_dim),
            nn.ReLU(),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        batch_size = obs.shape[0]

        # 1. Global state (player + pile + run-level)
        global_in = torch.cat([obs[:, self.player_slice], obs[:, self.pile_slice], obs[:, self.run_slice]], dim=-1)
        global_emb = self.global_encoder(global_in)  # (B, global_embed_dim)

        # 2. Hand cards: reshape to (B, num_hand_slots, card_feat_dim)
        hand_raw = obs[:, self.hand_slice].reshape(batch_size, self.num_hand_slots, -1)
        hand_emb = self.card_encoder(hand_raw)       # (B, num_hand_slots, card_embed_dim)
        hand_pool = hand_emb.max(dim=1).values       # (B, card_embed_dim)
        hand_flat = hand_emb.reshape(batch_size, -1) # keeps slot identity for action heads

        # 3. Enemies: reshape to (B, num_enemy_slots, enemy_feat_dim)
        enemy_raw = obs[:, self.enemy_slice].reshape(batch_size, self.num_enemy_slots, -1)
        enemy_emb = self.enemy_encoder(enemy_raw)    # (B, num_enemy_slots, enemy_embed_dim)
        enemy_pool = enemy_emb.max(dim=1).values     # (B, enemy_embed_dim)
        enemy_flat = enemy_emb.reshape(batch_size, -1)

        return torch.cat(
            [global_emb, hand_flat, hand_pool, enemy_flat, enemy_pool], dim=-1
        )


class STS2RunItemExtractor(BaseFeaturesExtractor):
    """Encode run state and offered cards/relics with shared candidate weights."""

    def __init__(
        self,
        observation_space: gym.spaces.Box,
        global_embed_dim: int = 128,
        item_embed_dim: int = 32,
    ):
        memory_start = COMBAT_OBS_SIZE + _RUN_STATE_SIZE
        memory_dim = ITEM_CANDIDATE_START - memory_start
        if memory_dim <= 0:
            raise ValueError("Run observation is missing its memory features.")
        expected_size = ITEM_CANDIDATE_START + (
            ITEM_CANDIDATE_COUNT * ITEM_CANDIDATE_FEATURES
        )
        if observation_space.shape != (expected_size,):
            raise ValueError(
                f"Expected run observation shape {(expected_size,)}, "
                f"got {observation_space.shape}."
            )

        self.item_candidate_start = ITEM_CANDIDATE_START
        self.item_candidate_count = ITEM_CANDIDATE_COUNT
        self.item_candidate_features = ITEM_CANDIDATE_FEATURES
        self.item_kind_features = ITEM_KIND_FEATURES
        self.item_id_bits = ITEM_ID_BITS
        self.metadata_features = _ITEM_METADATA_FEATURES
        self.memory_start = memory_start
        self.global_embed_dim = global_embed_dim
        self.item_embed_dim = item_embed_dim
        features_dim = (
            global_embed_dim
            + (ITEM_CANDIDATE_COUNT * item_embed_dim)
            + item_embed_dim
        )
        super().__init__(observation_space, features_dim=features_dim)

        self.combat_extractor = STS2EntityExtractor(
            observation_space,
            card_embed_dim=16,
            enemy_embed_dim=16,
            global_embed_dim=64,
        )
        self.memory_encoder = nn.Sequential(
            nn.Linear(memory_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
        )
        self.global_encoder = nn.Sequential(
            nn.Linear(self.combat_extractor.features_dim + 64, 192),
            nn.ReLU(),
            nn.Linear(192, global_embed_dim),
            nn.ReLU(),
        )
        self.item_id_embedding = nn.Embedding(
            ITEM_ID_COUNT + 1,
            32,
            padding_idx=0,
        )
        self.item_kind_embedding = nn.Embedding(3, 8, padding_idx=0)
        self.metadata_encoder = nn.Sequential(
            nn.Linear(_ITEM_METADATA_FEATURES, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
        )
        self.item_encoder = nn.Sequential(
            nn.Linear(32 + 8 + 32, 64),
            nn.ReLU(),
            nn.Linear(64, item_embed_dim),
            nn.ReLU(),
        )
        self.state_conditioner = nn.Sequential(
            nn.Linear(global_embed_dim + item_embed_dim, 64),
            nn.ReLU(),
            nn.Linear(64, item_embed_dim),
            nn.ReLU(),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        batch_size = obs.shape[0]
        base_state = obs[:, :self.item_candidate_start]
        combat_features = self.combat_extractor(base_state)
        memory_features = obs[:, self.memory_start:self.item_candidate_start]
        global_features = self.global_encoder(
            torch.cat(
                [combat_features, self.memory_encoder(memory_features)],
                dim=-1,
            )
        )

        candidates = obs[:, self.item_candidate_start:].reshape(
            batch_size,
            self.item_candidate_count,
            self.item_candidate_features,
        )
        kind_features = candidates[:, :, :self.item_kind_features]
        id_start = self.item_kind_features
        id_bits = candidates[:, :, id_start:id_start + self.item_id_bits]
        bit_weights = torch.pow(
            2.0,
            torch.arange(
                self.item_id_bits,
                dtype=obs.dtype,
                device=obs.device,
            ),
        )
        item_ids = torch.round(
            torch.sum(id_bits * bit_weights, dim=-1)
        ).long()
        has_kind = kind_features.sum(dim=-1) > 0.5
        item_kinds = torch.where(
            has_kind,
            torch.argmax(kind_features, dim=-1) + 1,
            torch.zeros_like(item_ids),
        )

        metadata_start = id_start + self.item_id_bits
        metadata = candidates[:, :, metadata_start:]
        item_features = torch.cat(
            [
                self.item_id_embedding(item_ids),
                self.item_kind_embedding(item_kinds),
                self.metadata_encoder(metadata),
            ],
            dim=-1,
        )
        item_embeddings = self.item_encoder(item_features)
        conditioned = self.state_conditioner(
            torch.cat(
                [
                    global_features.unsqueeze(1).expand(
                        -1,
                        self.item_candidate_count,
                        -1,
                    ),
                    item_embeddings,
                ],
                dim=-1,
            )
        )
        conditioned = conditioned * (item_ids > 0).unsqueeze(-1)
        item_flat = conditioned.reshape(batch_size, -1)
        item_pool = conditioned.max(dim=1).values
        return torch.cat([global_features, item_flat, item_pool], dim=-1)