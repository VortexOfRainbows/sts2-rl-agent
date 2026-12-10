import gymnasium as gym
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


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