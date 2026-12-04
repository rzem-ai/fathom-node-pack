"""The Fathom Load Image, Fathom Load Album and Fathom Save nodes (FTH-217): a graph loads a person's Fathom images or an
album, processes them in ComfyUI, and sends the results back to Fathom, which keeps each as an Image in its source's stack
(or a new stack made with its source), with a Run started in ComfyUI, an edit LineageEdge to its source, and beside it in
its albums.

FATHOM_REF carries, beside the IMAGE batch, which Fathom the images came from and each source image's id and name, in
the batch's order: `{"fathom": <base64 key>, "label": <the widget's name for it>, "sources": [{"id", "name"}]}`.
Fathom Load Image outputs one batch and one FATHOM_REF. Fathom Load Album outputs lists (`OUTPUT_IS_LIST`), one IMAGE at
its own size and one FATHOM_REF of its one source for each album image, so ComfyUI runs what follows once per image.
Fathom Save takes only `images` and `source`, as lists (`INPUT_IS_LIST`), and pairs them item by item: within a pair,
results and sources of equal count go together in order, and one source takes every result. It sends the API prompt ComfyUI
queued and its prompt id once, before the first result, then each result as a PNG to the Fathom `source` came from.
"""

import math

from PIL import UnidentifiedImageError

from . import fathom_access, images, progress
from .fathom_access import FathomError, PromptUnknown

REF = "FATHOM_REF"
LIMIT_MAX = 10000


def _ref(fathom, records):
    return {"fathom": fathom.key, "label": fathom.name, "sources": [{"id": record["id"], "name": record.get("name") or ""} for record in records]}


def _batch(fathom, originals):
    """The originals as one IMAGE batch, each resized to the first one's size, as `images.to_batch` makes one."""
    try:
        return images.to_batch(originals)
    except (UnidentifiedImageError, OSError, ValueError):
        raise FathomError(f"An image {fathom.name} sent is not one ComfyUI can open as a picture.") from None


def _record(fathom, answer):
    if not isinstance(answer, dict) or not isinstance(answer.get("id"), str):
        raise FathomError(f"{fathom.name} answered something other than an image's record.")
    return answer


def _album_widget():
    options = fathom_access.album_options()
    if options:
        return (options, {"tooltip": "One of your albums in the default Fathom."})
    return ("STRING", {"default": "", "tooltip": "An album's id: Fathom could not be asked for your albums when ComfyUI loaded this node."})


def paired(count, sources):
    """Each result's source: one each in order where the counts agree, else every result to the one source."""
    if count == len(sources):
        return list(sources)
    if len(sources) == 1:
        return [sources[0]] * count
    raise FathomError(f"Fathom Save has {count} images for {len(sources)} source images: it sends one result for each source in order, or every result to a single source.")


def items(batches, refs):
    """`(batch, sources)` for each item of Fathom Save's lists: the IMAGE batches and FATHOM_REFs pair by their place where
    they number the same, one FATHOM_REF goes with every batch, and one batch made of many items takes all their sources.
    Raises FathomError for a FATHOM_REF that is not one, and for lists that pair neither way."""
    for ref in refs:
        if not isinstance(ref, dict) or not isinstance(ref.get("sources"), list):
            raise FathomError("Fathom Save's source is not a FATHOM_REF from Fathom Load Image or Fathom Load Album.")
    if len(batches) == len(refs):
        return [(batch, ref["sources"]) for batch, ref in zip(batches, refs)]
    if len(refs) == 1:
        return [(batch, refs[0]["sources"]) for batch in batches]
    if len(batches) == 1:
        return [(batches[0], [source for ref in refs for source in ref["sources"]])]
    raise FathomError(f"Fathom Save has {len(batches)} lists of images for {len(refs)} sources: it pairs them one with one in order, or every list with a single source.")


def current_prompt_id():
    """The id of the prompt ComfyUI is running now: from its executing context, else its server's last prompt id."""
    try:
        from comfy_execution.utils import get_executing_context

        context = get_executing_context()
        if context is not None and context.prompt_id:
            return context.prompt_id
    except Exception:  # noqa: BLE001
        pass
    try:
        from server import PromptServer

        return getattr(PromptServer.instance, "last_prompt_id", None)
    except Exception:  # noqa: BLE001
        return None


class FathomLoadImage:
    CATEGORY = "Fathom"
    RETURN_TYPES = ("IMAGE", REF)
    RETURN_NAMES = ("image", "source")
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "fathom": fathom_access.widget(),
                "image": ("STRING", {"default": "", "tooltip": "The image's id, or the link Copy link address gives in Fathom (/images/assets/<id>)."}),
            },
        }

    def load(self, fathom, image):
        target = fathom_access.chosen(fathom)
        image_id = fathom_access.image_id_of(image)
        client = fathom_access.Client(target)
        record = _record(target, client.image(image_id))
        return (_batch(target, [client.original(record["id"])]), _ref(target, [record]))


class FathomLoadAlbum:
    """Each album image is its own item at its own size, so an album of portraits and landscapes is not squeezed into one."""

    CATEGORY = "Fathom"
    RETURN_TYPES = ("IMAGE", REF)
    RETURN_NAMES = ("images", "source")
    OUTPUT_IS_LIST = (True, True)
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "fathom": fathom_access.widget(),
                "album": _album_widget(),
                "favourites_only": ("BOOLEAN", {"default": False}),
                "limit": ("INT", {"default": 0, "min": 0, "max": LIMIT_MAX, "tooltip": "How many images to load, 0 for all."}),
            },
        }

    @classmethod
    def VALIDATE_INPUTS(cls, album):
        """ComfyUI checks a choice against the list INPUT_TYPES gives at each queue, and that list follows Fathom: this takes
        in its place every album the node takes, a typed id, or a choice since renamed, and says what is wrong with any other."""
        return _valid(fathom_access.album_id_of, album)

    @classmethod
    def IS_CHANGED(cls, **_):
        # An album changes in Fathom without the graph changing, so each run loads it afresh.
        return math.nan

    def load(self, fathom, album, favourites_only=False, limit=0):
        target = fathom_access.chosen(fathom)
        album_id = fathom_access.album_id_of(album)
        client = fathom_access.Client(target)
        listed = client.album_images(album_id, bool(favourites_only), max(0, int(limit or 0)))
        if not isinstance(listed, list):
            raise FathomError(f"{target.name} answered something other than the album's images.")
        records = [_record(target, entry) for entry in listed]
        if not records:
            raise FathomError(f"The album holds no {'favourite ' if favourites_only else ''}images in {target.name}, so there is nothing to load.")
        return ([_batch(target, [client.original(record["id"])]) for record in records], [_ref(target, [record]) for record in records])


class FathomSave:
    """Takes `images` and `source` alone, as lists, so the items Fathom Load Album makes reach one run of the node, which
    sends the prompt once and saves every result to its source's stack (or a new stack made with its source) in Fathom."""

    CATEGORY = "Fathom"
    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    INPUT_IS_LIST = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "source": (REF,),
            },
            "hidden": {"prompt": "PROMPT"},
        }

    def save(self, images, source, prompt=(None,), **_):
        prompt = _first(prompt)
        refs = list(source)
        pairs = items(list(images), refs)
        keys = {ref.get("fathom") for ref in refs}
        if len(keys) != 1:
            labels = sorted({ref.get("label") or "another Fathom" for ref in refs})
            raise FathomError(f"Fathom Save's sources came from more than one Fathom ({', '.join(labels)}): load them from one Fathom.")
        target = fathom_access.chosen_by_key(refs[0].get("fathom"), refs[0].get("label"))
        prompt_id = current_prompt_id()
        if not prompt_id or not isinstance(prompt, dict):
            raise FathomError("Fathom Save could not read the prompt ComfyUI queued, so it sent nothing.")
        # Every item is paired before anything is sent, so a mismatch sends nothing at all.
        results = [(batch[at], origin) for batch, sources in pairs for at, origin in enumerate(paired(len(batch), sources))]
        count = len(results)
        client = fathom_access.Client(target)
        client.send_prompt(prompt_id, prompt)
        bar = _Bar(count)
        sent = 0
        for image, origin in results:
            png = _png(image)
            try:
                client.send_result(prompt_id, origin["id"], png)
            except PromptUnknown:
                # Fathom lost the prompt, or never kept it: send it again and try once more.
                client.send_prompt(prompt_id, prompt)
                client.send_result(prompt_id, origin["id"], png)
            sent += 1
            bar.at(sent)
        said = f"Sent {sent} result{'' if sent == 1 else 's'} to {target.name}."
        return {"ui": {"text": [said], "fathom_sent": [{"sent": sent, "fathom": target.name}]}, "result": ()}


def _valid(read, value):
    """True where `read` takes the widget's value, else its sentence, which ComfyUI shows as the input's failure."""
    try:
        read(_first(value))
    except FathomError as refused:
        return str(refused)
    return True


def _first(value):
    """A widget's value as `INPUT_IS_LIST` hands it over, a list of one, or as given."""
    return value[0] if isinstance(value, (list, tuple)) and value else value


def _png(image):
    # A function of the module's own, since Fathom Save's `images` input hides the `images` module inside `save`.
    return images.to_png(image)


class _Bar:
    """ComfyUI's progress bar on the node, one step a result; never worth failing the node for."""

    def __init__(self, total):
        self.total = max(1, total)
        self.bar = None
        if progress.ProgressBar is not None:
            try:
                self.bar = progress.ProgressBar(self.total)
            except Exception:  # noqa: BLE001
                self.bar = None

    def at(self, done):
        if self.bar is not None:
            try:
                self.bar.update_absolute(done, self.total)
            except Exception:  # noqa: BLE001
                pass
