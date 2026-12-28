"""Replay the entire branch ending at a saved LAN move, writing one CSV row per ply."""

import argparse
import csv
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp

from lost_cities_jax.engine import board_score, current_hand_sorted, decode_action
from lost_cities_jax.match import (
    match_legal_action_mask,
    match_reset_from,
    match_step_with_round,
)


@jax.jit
def play(state, action):
    slot, place, source = decode_action(action)
    board = state.round
    card = current_hand_sorted(board)[slot]
    after, _, _, played = match_step_with_round(state, action)
    drawn = jnp.where(
        source == 0,
        board.deck_order[board.draw_ptr],
        board.pile[source - 1, board.pile_len[source - 1] - 1],
    )
    total = state.carry + board_score(played)
    return (
        after,
        match_legal_action_mask(state)[action],
        jnp.array(
            [
                state.round_idx + 1,
                board.step_count + 1,
                board.to_move,
                action,
                card,
                place,
                source,
                drawn,
                total[0],
                total[1],
                played.done,
            ],
            dtype=jnp.int32,
        ),
    )


def replay(record):
    before = record["before"]
    state = match_reset_from(before["deckOrders"], before["coinFlips"])
    rows = []
    ended = False
    for i, action in enumerate(record["actions"], 1):
        if ended or type(action) is not int or not 0 <= action < 96:
            raise ValueError(f"Invalid action at ply {i}")
        state, legal, result = play(state, jnp.int32(action))
        if not legal:
            raise ValueError(f"Illegal action at ply {i}")
        row = result.tolist()
        rows.append(row)
        ended = bool(row[-1]) and row[0] == record["mode"]
    keys = ("round", "turn", "player", "action", "card", "placeType", "drawSource", "drawn")
    if not rows or rows[-1][:-3] != [record[k] for k in keys]:
        raise ValueError("Last action disagrees with the record")
    if rows[-1][-3:-1] != record["score"] or ended != record["done"]:
        raise ValueError("Score or finish flag disagrees with the record")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("move", type=Path)
    args = parser.parse_args()
    rows = replay(json.loads(args.move.read_text()))
    writer = csv.writer(sys.stdout)
    writer.writerow("round turn player action card place source drawn human bot round_end".split())
    writer.writerows(rows)


if __name__ == "__main__":
    main()
