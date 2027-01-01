"""Replay sampled self-play and report repeated card exchanges at the round limit."""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from lost_cities_jax.engine import current_hand_sorted
from lost_cities_jax.match import match_legal_action_mask, match_reset_from, match_step_with_round
from lost_cities_jax.match_eval import MATCH_SCAN_STEPS, match_bank
from lost_cities_jax.match_obs import match_critic_observation, match_observation
from lost_cities_jax.match_ppo import create_match_train_state
from lost_cities_jax.opponents import BOTS, opponent_actions
from lost_cities_jax.ppo import load_config, mask_logits, restore_checkpoint
from lost_cities_jax.types import (
    CARDS_PER_COLOR,
    DISCARD,
    DRAW_DECK,
    LOC_P0_HAND,
    MAX_STEPS,
    N_CARDS,
    N_DRAW_SOURCES,
    N_PLACE_TYPES,
)


def card_name(card):
    color, slot = divmod(int(card), CARDS_PER_COLOR)
    return (
        ("빨강", "파랑", "초록", "노랑", "보라")[color]
        + " "
        + ("투자 카드" if slot < 3 else str(slot - 1))
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--sample-seed", type=int, default=20261220)
    parser.add_argument("--matches", type=int, default=512)
    parser.add_argument("--bot", choices=BOTS)
    parser.add_argument("--seat", type=int, choices=(0, 1), default=0)
    parser.add_argument("--examples", type=int, default=5)
    args = parser.parse_args()
    if args.matches < 1:
        parser.error("--matches must be positive")
    run = args.checkpoint.parent
    state = restore_checkpoint(
        args.checkpoint,
        create_match_train_state(load_config(run / "config.json"), jax.random.PRNGKey(0)),
    )
    initial = jax.vmap(match_reset_from)(*match_bank(args.seed, args.matches))

    key = jax.random.PRNGKey(args.sample_seed)

    def step(env, t):
        who = env.round.to_move.astype(jnp.int32)
        obs = jax.vmap(match_observation)(env, who)
        critic = jax.vmap(match_critic_observation)(env, who)
        logits, _ = state.apply_fn(state.params, obs, critic)
        mask = jax.vmap(match_legal_action_mask)(env)
        a = jax.random.categorical(jax.random.fold_in(key, t), mask_logits(logits, mask))
        if args.bot:
            other = opponent_actions(env.round, mask, BOTS.index(args.bot))
            a = jnp.where(who == args.seat, a, other)
        new, _, _, board = jax.vmap(match_step_with_round)(env, a)
        card = jax.vmap(current_hand_sorted)(env.round)[
            jnp.arange(len(a)), a // (N_DRAW_SOURCES * N_PLACE_TYPES)
        ]
        drawn = jnp.argmax(
            (board.card_loc != env.round.card_loc) & (board.card_loc == LOC_P0_HAND + who[:, None]),
            -1,
        )
        return new, jnp.stack(
            [
                env.round_idx,
                ~env.done,
                board.step_count,
                N_CARDS - board.draw_ptr,
                who,
                card,
                a // N_DRAW_SOURCES % N_PLACE_TYPES,
                drawn,
                a % N_DRAW_SOURCES,
            ],
            axis=-1,
        )

    _, rows = jax.lax.scan(step, initial, jnp.arange(MATCH_SCAN_STEPS))
    x = np.asarray(rows)
    limited = np.argwhere((x[:, :, 1] == 1) & (x[:, :, 2] == MAX_STEPS) & (x[:, :, 3] > 0))
    print(f"{args.matches}경기 중 {len(limited)}개 라운드가 {MAX_STEPS}턴 제한에 걸렸습니다.")
    for t, i in limited[: args.examples]:
        moves = x[t + 1 - MAX_STEPS : t + 1, i]
        last = moves[moves[:, -1] == DRAW_DECK, 2].max(initial=0)
        print(f"\n{i + 1}번째 경기 {moves[0, 0] + 1}라운드 · 덱에 {moves[-1, 3]}장 남음")
        print(f"마지막으로 덱에서 가져온 턴은 {last}턴" if last else "덱에서 가져온 카드 없음")
        # Compare exact card IDs, placement, source and player for at least three cycles.
        for k in range(2, MAX_STEPS // 3 + 1, 2):
            if np.array_equal(moves[-2 * k :, 4:], moves[-3 * k : -k, 4:]):
                start = (
                    np.where(np.any(moves[k:, 4:] != moves[:-k, 4:], axis=1))[0].max(initial=-1) + 1
                )
                print(f"{start + 1}번째 턴부터 {k}턴 주기로 반복")
                for _, _, turn, _, player, card, action, drawn, source in moves[-k:]:
                    verb = "버리기" if action == DISCARD else "원정에 놓기"
                    pile = "덱" if source == DRAW_DECK else "버린 카드 더미"
                    print(
                        f"{turn}턴 · {'AB'[player]} · {card_name(card)} {verb} → {pile}에서 {card_name(drawn)} 가져오기"
                    )
                break
        else:
            print("마지막에 세 번 이상 반복된 행동을 찾지 못했습니다.")


if __name__ == "__main__":
    main()
