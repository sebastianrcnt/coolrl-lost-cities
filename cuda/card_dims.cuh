#pragma once
#ifndef PPO_CARD_HEAD
#define PPO_CARD_HEAD 0
#endif

// Raw head uses four 12-card masks plus the deck fraction.
constexpr int card_dim = PPO_CARD_HEAD == 4 ? 49 : 16;
constexpr int hand_dim = 8 * card_dim;
constexpr int suit_heads = PPO_CARD_HEAD >= 6 ? PPO_CARD_HEAD - 5 : 0;
// Five shared color vectors, then eight sorted hand color IDs.
constexpr int color_offset = hand_dim + 5 * card_dim;
constexpr int context_dim = suit_heads ? color_offset + 8 : hand_dim;
