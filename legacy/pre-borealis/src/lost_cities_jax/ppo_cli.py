"""Console entrypoint for JAX PPO training."""

from __future__ import annotations

from lost_cities_jax.ppo import cli_main


def main() -> None:
    cli_main()


if __name__ == "__main__":
    main()
