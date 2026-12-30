#pragma once
#include "ppo.cuh"
#include <cstdint>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <type_traits>

namespace checkpoint {
constexpr int epochs = 4;
constexpr int steps_per_update = epochs * (N / M);
static_assert(N % M == 0);
static_assert(std::is_trivially_copyable_v<Game> && sizeof(Game) == 1168);
static_assert(sizeof(int) == 4 && sizeof(float) == 4);

// v2: fixed header, original v1 payload, all games including their RNGs,
// then the portable stream representation of the host shuffle generator.
struct Header {
#ifdef PPO_BIDI
#ifdef BIDI_VARIABLE
  char magic[8] = {'L',
                   'C',
                   'P',
                   'V',
#else
  char magic[8] = {'L',
                   'C',
                   'P',
#ifdef BIDI_VALUE
                   'K',
#elif defined(BIDI_SPLIT_CLIP)
                   'J',
#else
                   bidi::kind,
#endif
#endif
#ifdef BIDI_VALUE
                   char(value_depth), 1, char(value_width / 16), char(bidi::ff / 16)};
#else
                   bidi::standard ? 'O' : char(bidi::depth),
                   bidi::standard ? '0' : char(bidi::repeats),
                   bidi::standard ? '0' : char(bidi::width / 16),
                   bidi::standard ? 'D' : char(bidi::ff / 16)};
#endif
#elif defined(PPO_SETS)
  char magic[8] = {'L', 'C', 'P', 'P', 'O', '0', '0', 'E'};
#elif defined(PPO_PURE)
  char magic[8] = {'L', 'C', 'P', 'P', 'O', '0', '0', 'P'};
#elif PPO_CARD_HEAD == 5
  char magic[8] = {'L', 'C', 'P', 'P', 'O', '0', '0', 'S'};
#elif defined(PPO_CARD_ID)
  char magic[8] = {'L', 'C', 'P', 'P', 'O', '0', '0', 'I'};
#elif defined(PPO_CARD_INPUT)
  char magic[8] = {'L', 'C', 'P', 'P', 'O', '0', '0', 'X'};
#else
  char magic[8] = {'L', 'C', 'P', 'P', 'O', '0', '0', '2'};
#endif
  uint32_t count, games = B, turns = T, minibatch = M, passes = epochs,
                  game_size = sizeof(Game);
  uint32_t seed, rng_size;
};
static_assert(sizeof(Header) == 40);

inline void check(bool ok, const char *why) {
  if (!ok)
    throw std::runtime_error(why);
}

inline bool valid(const Game &g) {
  if (!g.rng.state || g.round < 0 || g.round > 2 || g.turn < 0 || g.turn > 1 ||
      g.ptr < 16 || g.ptr >= 60 || g.steps < 0 || g.steps >= 400)
    return false;
  bool seen[60] = {};
  int hands[2] = {};
  for (int i = 0; i < 60; i++) {
    int card = g.deck[i];
    if (card < 0 || card >= 60 || seen[card] || g.loc[i] < 0 || g.loc[i] > 5)
      return false;
    seen[card] = true;
    if ((i >= g.ptr) != (g.loc[card] == 0))
      return false;
    if (g.loc[i] == 1 || g.loc[i] == 2)
      hands[g.loc[i] - 1]++;
  }
  bool discarded[60] = {};
  for (int c = 0; c < 5; c++) {
    if (g.size[c] < 0 || g.size[c] > 12)
      return false;
    for (int j = 0; j < g.size[c]; j++) {
      int card = g.pile[c][j];
      if (card < 0 || card / 12 != c || g.loc[card] != 5 || discarded[card])
        return false;
      discarded[card] = true;
    }
  }
  for (int i = 0; i < 60; i++)
    if (discarded[i] != (g.loc[i] == 5))
      return false;
  return hands[0] == 8 && hands[1] == 8;
}

inline void save(const std::string &path, const Optimizer &opt, Game *games,
                 const std::mt19937 &rng, unsigned seed) {
  std::ostringstream stream;
  stream << rng;
  auto text = stream.str();
  Header h{};
  h.count = opt.count;
  h.seed = seed;
  h.rng_size = text.size();
  auto tmp = path + ".tmp";
  std::ofstream out(tmp, std::ios::binary);
  out.exceptions(std::ios::failbit | std::ios::badbit);
  out.write(reinterpret_cast<const char *>(&h), sizeof(h));
  out.write(reinterpret_cast<const char *>(&opt.step), sizeof(opt.step));
  std::vector<float> host(opt.count);
  for (auto a : {opt.w, opt.m, opt.v}) {
    CHECK(cudaMemcpy(host.data(), a, opt.count * sizeof(float),
                     cudaMemcpyDeviceToHost));
    for (float x : host)
      check(std::isfinite(x), "non-finite optimizer state");
    out.write(reinterpret_cast<const char *>(host.data()),
              opt.count * sizeof(float));
  }
  std::vector<Game> batch(B);
  CHECK(cudaMemcpy(batch.data(), games, B * sizeof(Game),
                   cudaMemcpyDeviceToHost));
  for (const auto &g : batch)
    check(valid(g), "invalid game at save");
  out.write(reinterpret_cast<const char *>(batch.data()), B * sizeof(Game));
  out.write(text.data(), text.size());
  out.close();
  check(std::rename(tmp.c_str(), path.c_str()) == 0,
        "cannot publish checkpoint");
}

inline void restore(const char *path, Optimizer &opt, Game *games,
                    std::mt19937 &rng, unsigned &seed, bool legacy) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  check(bool(in), "cannot open input checkpoint");
  auto size = in.tellg();
  in.seekg(0);
  in.exceptions(std::ios::failbit | std::ios::badbit);
  const size_t payload = sizeof(int) + 3 * opt.count * sizeof(float);
  Header h{}, expected{};
  if (legacy) {
    check(size == payload, "--warm-start requires a legacy state.bin");
  } else {
    check(size != payload,
          "legacy checkpoint lacks games and RNGs; use --warm-start");
    in.read(reinterpret_cast<char *>(&h), sizeof(h));
    check(std::memcmp(h.magic, expected.magic, 8) == 0 &&
              h.count == unsigned(opt.count) && h.games == B && h.turns == T &&
              h.minibatch == M && h.passes == epochs &&
              h.game_size == sizeof(Game) && h.rng_size > 0 &&
              h.rng_size < 16384 &&
              size == sizeof(h) + payload + B * sizeof(Game) + h.rng_size,
          "incompatible checkpoint");
  }
  in.read(reinterpret_cast<char *>(&opt.step), sizeof(opt.step));
  check(opt.step >= 0 && opt.step % steps_per_update == 0, "invalid Adam step");
  std::vector<float> host(opt.count);
  for (auto a : {opt.w, opt.m, opt.v}) {
    in.read(reinterpret_cast<char *>(host.data()), opt.count * sizeof(float));
    for (float x : host)
      check(std::isfinite(x) && (a != opt.v || x >= 0),
            "invalid optimizer state");
    CHECK(cudaMemcpy(a, host.data(), opt.count * sizeof(float),
                     cudaMemcpyHostToDevice));
  }
  if (legacy) {
    rng.discard(opt.step / (N / M));
    init_games<<<blocks(B), 256>>>(games, seed);
    fprintf(stderr, "Legacy warm start: fresh games, no exact continuation.\n");
    return;
  }
  seed = h.seed;
  std::vector<Game> batch(B);
  in.read(reinterpret_cast<char *>(batch.data()), B * sizeof(Game));
  for (const auto &g : batch)
    check(valid(g), "invalid game in checkpoint");
  std::string text(h.rng_size, ' ');
  in.read(text.data(), text.size());
  std::istringstream stream(text);
  check(bool(stream >> rng) && stream.peek() == std::char_traits<char>::eof(),
        "invalid shuffle RNG");
  CHECK(cudaMemcpy(games, batch.data(), B * sizeof(Game),
                   cudaMemcpyHostToDevice));
}
} // namespace checkpoint
