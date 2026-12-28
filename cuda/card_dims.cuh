#pragma once
#ifndef PPO_CARD_HEAD
#define PPO_CARD_HEAD 0
#endif

// Raw head uses four 12-card masks plus the deck fraction.
constexpr int card_dim = PPO_CARD_HEAD == 4 ? 49 : 16;
constexpr int hand_dim = 8 * card_dim;
