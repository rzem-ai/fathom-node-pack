"""Provider keys, read from the ComfyUI host and never from a Graph.

A key comes first from the Pack config the last Fathom to run held with `POST /fathom/v2/config/hold` (`pack_config`),
where that config holds one (`CONFIG_NAMES`). Otherwise it comes from its environment variable, else from the key file:
`FATHOM_KEYS_FILE` when set, else `~/.config/fathom/comfyui-keys.env`, holding `NAME=value` lines. A key is never
written, printed or logged; a missing key's error names the variable only.
"""

import os

from . import pack_config

DEFAULT_KEYS_FILE = os.path.join("~", ".config", "fathom", "comfyui-keys.env")
# Each variable's name in the config's `keys`.
CONFIG_NAMES = {"FAL_KEY": "fal", "REPLICATE_API_TOKEN": "replicate"}


class MissingKey(RuntimeError):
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


def _from_config(name):
    """The key from the held Pack config, or None with none held or none in it."""
    held = pack_config.held()
    if name not in CONFIG_NAMES or held is None:
        return None
    return held["keys"].get(CONFIG_NAMES[name])


def provider_key(name):
    value = _from_config(name) or os.environ.get(name) or _from_file(name)
    if not value:
        said = " No Fathom has held a Pack config holding it." if pack_config.held() is None else " The Pack config Fathom held gives none."
        raise MissingKey(f"{name} is not set on this ComfyUI host. Set it in ComfyUI's environment or in {keys_file()}.{said}")
    return value
