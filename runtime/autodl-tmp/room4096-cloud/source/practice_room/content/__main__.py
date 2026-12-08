"""Validate a practice content directory without starting a game or server."""
import argparse
import sys

from . import ContentValidationError, load_content


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', nargs='?', help='directory containing manifest.json')
    args = parser.parse_args(argv)
    try:
        bundle = load_content(args.directory)
    except ContentValidationError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(f'{bundle.content_version}: {len(bundle.presets)} preset(s), '
          f'{len(bundle.characters)} character variant(s), {len(bundle.cards)} card(s); '
          f'default={bundle.default_preset_id}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
