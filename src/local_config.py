import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def parse_configured_args(parser, argv=None):

    path = ROOT / "config.local.json"

    settings = {}

    if path.is_file():

        settings = json.loads(path.read_text())

    def resolve(value):

        p = Path(
            os.path.expandvars(str(value))
        ).expanduser()

        if not p.is_absolute():

            p = ROOT / p

        return p.resolve()

    defaults = {}

    for key, environment in (
        ("data_root", "AI_BASIN_DATA_ROOT"),
        ("output_root", "AI_BASIN_OUTPUT_ROOT"),
    ):

        value = (
            os.environ.get(environment)
            or settings.get(key)
        )

        if value:

            defaults[key] = str(resolve(value))

    parser.set_defaults(**defaults)

    args = parser.parse_args(argv)

    for key, environment in (
        ("cache_root", "AI_BASIN_CACHE_ROOT"),
        ("supply_file", "AI_BASIN_SUPPLY_FILE"),
    ):

        if settings.get(key):

            os.environ.setdefault(
                environment,
                str(resolve(settings[key]))
            )

    if (
        args.hydrographic_input_dir is None
        and args.hydrographic_anthropogenic_file is None
        and settings.get("hydrographic_anthropogenic_file")
    ):

        args.hydrographic_anthropogenic_file = resolve(
            settings["hydrographic_anthropogenic_file"]
        )

    return args
