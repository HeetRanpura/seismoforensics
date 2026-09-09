"""seismoforensics CLI entry point."""

import click


@click.group()
@click.version_option()
def main() -> None:
    """seismoforensics: seismic event classification and magnitude estimation pipeline."""


@main.command()
def info() -> None:
    """Print project information."""
    click.echo("seismoforensics v0.1.0")
    click.echo("Repository: https://github.com/HeetRanpura/seismoforensics")


if __name__ == "__main__":
    main()
