"""Fathom's ComfyUI node pack: the Fathom fal and Fathom Replicate nodes, the CLIP image and text embed nodes smart search runs,
Fathom Load Image, Fathom Load Album and Fathom Save, which load a person's Fathom images into a graph and send its results back (FTH-217),
and Fathom Krea 2 Fill and Fathom Fill Join, which paint what is under a mask with Krea 2 (FTH-457)."""

import os

from . import disk_routes, fathom_access, pack_config, pack_fetch, pack_trust, pack_writes
from .clip_embed import FathomClipImageEmbed, FathomClipTextEmbed
from .fal import FathomFal
from .fathom_images import FathomLoadAlbum, FathomLoadImage, FathomSave
from .krea2_fill import FathomFillJoin, FathomKrea2Fill
from .replicate import FathomReplicate


# The version in the marker the publish script writes beside the pack, or blank for a copy made another way.
PACK_VERSION = disk_routes.pack_version(os.path.dirname(os.path.abspath(__file__)))

# ComfyUI answers DESCRIPTION as `description` in /object_info, so Fathom can tell which pack is loaded.
FathomFal.DESCRIPTION = f"Runs a fal endpoint. (pack {PACK_VERSION})"
FathomReplicate.DESCRIPTION = f"Runs a Replicate model. (pack {PACK_VERSION})"
FathomClipImageEmbed.DESCRIPTION = f"Saves a CLIP image embedding for smart search. (pack {PACK_VERSION})"
FathomClipTextEmbed.DESCRIPTION = f"Saves a CLIP text embedding for smart search. (pack {PACK_VERSION})"
FathomLoadImage.DESCRIPTION = f"Loads one of your Fathom images by its id or link. (pack {PACK_VERSION})"
FathomLoadAlbum.DESCRIPTION = f"Loads the images of one of your Fathom albums. (pack {PACK_VERSION})"
FathomSave.DESCRIPTION = f"Saves each result back to its source image's stack in Fathom. (pack {PACK_VERSION})"
FathomKrea2Fill.DESCRIPTION = f"Prepares Krea 2 to paint what is under a mask, with the AnyPaint LoRA. (pack {PACK_VERSION})"
FathomFillJoin.DESCRIPTION = f"Lays what Krea 2 painted over the picture, with a soft edge. (pack {PACK_VERSION})"

NODE_CLASS_MAPPINGS = {
    "FathomFal": FathomFal,
    "FathomReplicate": FathomReplicate,
    "FathomClipImageEmbed": FathomClipImageEmbed,
    "FathomClipTextEmbed": FathomClipTextEmbed,
    "FathomLoadImage": FathomLoadImage,
    "FathomLoadAlbum": FathomLoadAlbum,
    "FathomSave": FathomSave,
    "FathomKrea2Fill": FathomKrea2Fill,
    "FathomFillJoin": FathomFillJoin,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "FathomFal": "Fathom fal",
    "FathomReplicate": "Fathom Replicate",
    "FathomClipImageEmbed": "Fathom CLIP image embed",
    "FathomClipTextEmbed": "Fathom CLIP text embed",
    "FathomLoadImage": "Fathom Load Image",
    "FathomLoadAlbum": "Fathom Load Album",
    "FathomSave": "Fathom Save",
    "FathomKrea2Fill": "Fathom Krea 2 Fill",
    "FathomFillJoin": "Fathom Fill Join",
}

# The frontend extension shows, read-only, Settings > Fathom and how many results Fathom Save sent (FTH-217). Nothing is pasted
# into ComfyUI's settings: Fathom sends its Pack config itself (FTH-218).
WEB_DIRECTORY = "./web"
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]

try:
    from server import PromptServer
except ImportError:  # Outside ComfyUI, as in the tests, there is no server to add routes to.
    PromptServer = None

# The read routes Fathom scans through (FTH-65.1), the write and fetch routes it changes model files through (FTH-65.3), and Pair, the trust routes and the
# Pack config routes (FTH-218), each behind a signature by a Fathom the pack trusts, and the unsigned Settings > Fathom readout (FTH-217).
# Loading removes what the token scheme left and opens the pairing window.
if PromptServer is not None and getattr(PromptServer, "instance", None) is not None:
    _PACK_DIR = os.path.dirname(os.path.abspath(__file__))
    pack_trust.start(_PACK_DIR)
    for _module in (disk_routes, pack_writes, pack_fetch, pack_trust, pack_config, fathom_access):
        _module.register(PromptServer.instance.routes, _PACK_DIR)
