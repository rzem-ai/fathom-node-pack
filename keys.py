"""Provider keys, read from the ComfyUI host and never from a Graph.

A source that is switched off in the Fathom whose Pack config is held (`pack_config`) gives no key at all, wherever this
ComfyUI has one, so its node calls nothing (FTH-358). Otherwise a key comes first from that config, which the last Fathom to
run held with `POST /fathom/v2/config/hold`, where it holds one (`CONFIG_NAMES`), else from its environment variable, else
from the key file: `FATHOM_KEYS_FILE` when set, else `~/.config/fathom/comfyui-keys.env`, holding `NAME=value` lines. A key
is never written, printed or logged; a missing key's error names the variable only.
"""

import os

from . import pack_config

DEFAULT_KEYS_FILE = os.path.join("~", ".config", "fathom", "comfyui-keys.env")
# Each variable's name in the config's `keys`.
CONFIG_NAMES = {"FAL_KEY": "fal", "REPLICATE_API_TOKEN": "replicate"}
# Each source as a person is told of it.
SOURCE_NAMES = {"fal": "fal", "replicate": "Replicate"}


class MissingKey(RuntimeError):
    pass


class SourceOff(RuntimeError):
    pass


def keys_file():
    return os.path.expanduser(os.environ.get("FATHOM_KEYS_FILE") or DEFAULT_KEYS_FILE)


def _from_file(name):
    path = keys_file()
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            if key.strip().removeprefix("export ").strip() == name:
                return value.strip().strip("'\"") or None
    return None


def provider_key(name):
    # Read once: another can take its place at any moment.
    held = pack_config.held()
    source = CONFIG_NAMES.get(name)
    if held is not None and source in held["off"]:
        raise SourceOff(f"{SOURCE_NAMES[source]} is turned off in Fathom's Settings > Connections, so this node did not call it.")
    value = (None if held is None else held["keys"].get(source)) or os.environ.get(name) or _from_file(name)
    if not value:
        said = " No Fathom has held a Pack config holding it." if held is None else " The Pack config Fathom held gives none."
        raise MissingKey(f"{name} is not set on this ComfyUI host. Set it in ComfyUI's environment or in {keys_file()}.{said}")
    return value
