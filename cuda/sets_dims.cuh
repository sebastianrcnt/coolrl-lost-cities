#pragma once
#include <type_traits>
// 1=A (original), 2=B (wide/deep), 3=C (interaction), 4=D (both).
// 5=E and 6=F concatenate the five color vectors in A and C respectively.
// 7=G pools the remaining colors with mean and max.
static_assert(PPO_SETS >= 1 && PPO_SETS <= 9);
namespace sets {
constexpr bool large = PPO_SETS == 2 || PPO_SETS == 4;
constexpr bool others = PPO_SETS == 7;
constexpr bool pairs = PPO_SETS == 3 || PPO_SETS == 4 || PPO_SETS >= 6;
constexpr bool auxiliary = PPO_SETS == 8;
constexpr bool length_input = PPO_SETS == 9;
constexpr int length_slots = length_input ? 16 : 0;
constexpr bool concat = length_input || auxiliary || PPO_SETS == 5 || PPO_SETS == 6;
constexpr int colors = 5, tokens = 14, width = large ? 256 : 64, local = 88;
constexpr int context = (concat ? colors : others ? 2 : 1) * width;
constexpr int features = width + context + 32 + length_slots, hidden = large ? 512 : 64;
constexpr int layer = width * width, suit2 = local * width;
constexpr int global1 = suit2 + layer, global2 = global1 + layer;
constexpr int decoder = large ? global2 + layer : suit2;
constexpr int decoder2 = decoder + features * hidden;
constexpr int readout = decoder2 + (large ? hidden * hidden : 0);
constexpr int factors = 8, channels = 2 * factors, outputs = pairs ? 3 + 3 * channels : 3;
} // namespace sets
constexpr int policy_weights = sets::readout + sets::hidden * sets::outputs;
constexpr int sets_weights = policy_weights + (sets::auxiliary ? sets::width * 18 : 0);

#ifndef SETS_KERNEL
#define SETS_KERNEL 0
#endif
namespace sets {
constexpr bool split = SETS_KERNEL & 1, mixed = SETS_KERNEL & 2;
static_assert(SETS_KERNEL >= 0 && SETS_KERNEL <= 3 && (large || !SETS_KERNEL || SETS_KERNEL == 2));
constexpr int pitch = mixed ? (outputs + 7) / 8 * 8 : outputs;
using Act = std::conditional_t<mixed, BF, float>;
} // namespace sets
