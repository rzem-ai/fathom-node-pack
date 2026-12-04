"""How the Fathom Load Image, Fathom Load Album and Fathom Save nodes reach a Fathom (FTH-217).

Each node has a `fathom` widget naming one of the Fathoms whose sealed Pack config the pack holds, by its label: the
Fathoms the authorised keys file trusts that have a config in `configs/`, in the file's order. It defaults to the one
that last held its config (`pack_config.held`), else the first, of those whose config gives an address, or of them all
where none does (FTH-239). At run the node opens that Fathom's config and calls the `/pack/v1/` routes at its
`fathom.url` with `Authorization: Bearer <fathom.credential>`, as `app/server/API.md` "The node pack's routes (FTH-217)"
documents them: over https, or plain http to a tailnet host alone, following no redirect to another host
(`transport.fathom_request`).

Every failure is a `FathomError` holding one plain sentence for the person, naming the Fathom by its label. No sentence,
log line or answer holds the credential, and none is built from the config's address. `GET /fathom/nodes/access` answers
ComfyUI's Settings > Fathom readout: each held Fathom's label, whether an authenticated `GET /pack/v1/albums` answered
200, and the sentence saying why not.
"""

import json
import re
import socket
import ssl
import threading
import time
import urllib.parse

from aiohttp import web

from . import pack_config, pack_trust, transport
from .disk_routes import _off_loop

ROUTES = "/pack/v1"
# What the `fathom` widget offers where the pack holds no Fathom's Pack config.
NO_FATHOM = "no Fathom paired"
UNNAMED = "unnamed Fathom"
# How long the readout and the album lists wait, since ComfyUI asks for them while it draws its screens.
QUICK_SECONDS = 3
# How long an album list or a readout is kept before Fathom is asked again.
KEPT_SECONDS = 30
READOUT_PATH = "/fathom/nodes/access"
ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
LINK = re.compile(r"/images/assets/([^/?#\s]+)")
MESSAGE_MAX = 300


class FathomError(RuntimeError):
    """A Fathom node's failure: one plain sentence, holding no credential."""


class PromptUnknown(FathomError):
    """Fathom has no prompt of that id from this ComfyUI: 409 PROMPT_UNKNOWN."""


class Fathom:
    """A Fathom the pack holds a Pack config from: `name` as the widget shows it, `key` its base64 public key."""

    def __init__(self, name, key, raw):
        self.name = name
        self.key = key
        self.raw = raw

    def __repr__(self):  # Never the config: only what the widget shows.
        return f"Fathom({self.name!r})"


# ---------- choosing ----------


def held_fathoms():
    """Every Fathom the pack trusts and holds a Pack config from, in the keys file's order, each named by its label; an
    empty or repeated label is told apart. None where the keys file is unsafe."""
    try:
        trusted = pack_trust.trusted_keys()
    except pack_trust.TrustRefused:
        return []
    found = []
    for key, label in trusted.items():
        raw = pack_trust.parse_key(key)
        if raw is not None and pack_config.stored(raw) is not None:
            found.append((key, raw, label.strip() or UNNAMED))
    counts = {}
    for _, _, label in found:
        counts[label] = counts.get(label, 0) + 1
    return [Fathom(label if counts[label] == 1 else f"{label} ({key[:8]})", key, raw) for key, raw, label in found]


def names():
    """The `fathom` widget's choices."""
    return [fathom.name for fathom in held_fathoms()] or [NO_FATHOM]


def default_fathom(fathoms=None):
    """Chosen among the held Fathoms whose Pack config carries an address, or among them all where none does (FTH-239):
    the one that last held its config, else the first; None with none."""
    fathoms = held_fathoms() if fathoms is None else fathoms
    if not fathoms:
        return None
    pool = [fathom for fathom in fathoms if reachable(fathom)] or fathoms
    last = pack_config._HELD["fathom"]
    for fathom in pool:
        if fathom.raw == last:
            return fathom
    return pool[0]


def widget():
    """The `fathom` widget: a choice of the held Fathoms by label, defaulting as `default_fathom` says."""
    fathoms = held_fathoms()
    chosen = default_fathom(fathoms)
    choices = [fathom.name for fathom in fathoms] or [NO_FATHOM]
    return (choices, {"default": chosen.name if chosen is not None else NO_FATHOM, "tooltip": "The Fathom this node reaches, by its label."})


def chosen(name):
    """The held Fathom the widget names. Raises FathomError."""
    fathoms = held_fathoms()
    if not fathoms:
        raise FathomError("This ComfyUI holds no Fathom's Pack config, so the Fathom nodes have no Fathom to reach: pair it with Fathom in Fathom's Settings > Connections.")
    for fathom in fathoms:
        if fathom.name == name:
            return fathom
    raise FathomError(f"This ComfyUI holds no Pack config from a Fathom named {name}: choose one of {', '.join(f.name for f in fathoms)}.")


def chosen_by_key(key, label=None):
    """The held Fathom a FATHOM_REF's key names. Raises FathomError."""
    fathoms = held_fathoms()
    if not fathoms:
        raise FathomError("This ComfyUI holds no Fathom's Pack config, so the Fathom nodes have no Fathom to reach: pair it with Fathom in Fathom's Settings > Connections.")
    for fathom in fathoms:
        if fathom.key == key:
            return fathom
    said = label or "that Fathom"
    raise FathomError(f"This ComfyUI holds no Pack config from {said}: choose one of {', '.join(f.name for f in fathoms)} on the Load node.")


# ---------- calling ----------


def _opened(fathom):
    """The Fathom's opened Pack config. Raises FathomError."""
    body = pack_config.stored(fathom.raw)
    if body is None:
        raise FathomError(f"This ComfyUI no longer holds {fathom.name}'s Pack config: run Test connection on it in Fathom to send it again.")
    try:
        config = pack_config.opened(body, fathom.raw)
    except pack_config.Invalid:
        raise FathomError(f"{fathom.name}'s Pack config does not open with this pack's key: run Test connection on this ComfyUI in Fathom to send it again.") from None
    except pack_trust.TrustRefused as refused:
        raise FathomError(f"The pack cannot open {fathom.name}'s Pack config: {refused.sentence}.") from None
    return config


def reachable(fathom):
    """Whether the Fathom's Pack config opens with this pack's key and gives an address to call it at."""
    try:
        return _opened(fathom).get("fathom") is not None
    except FathomError:
        return False


def _address(fathom):
    """`(url, credential)` from the Fathom's opened Pack config. Raises FathomError, naming by label alone the other held
    Fathoms that can be reached where this one gives no address."""
    reach = _opened(fathom).get("fathom")
    if reach is None:
        others = [held.name for held in held_fathoms() if held.raw != fathom.raw and reachable(held)]
        instead = f" Choose {', '.join(others)} instead." if others else ""
        raise FathomError(f"{fathom.name} cannot be reached from this ComfyUI: its Pack config gives no address, as Fathom has no tailnet listener for the pack to call.{instead}")
    return reach["url"].rstrip("/"), reach["credential"]


def _refusal(body):
    """`(code, message)` from a `{code, message}` refusal, else `(None, None)`."""
    try:
        answer = json.loads(body)
    except (TypeError, ValueError):
        return None, None
    if not isinstance(answer, dict):
        return None, None
    code = answer.get("code") if isinstance(answer.get("code"), str) else None
    message = answer.get("message") if isinstance(answer.get("message"), str) else None
    return code, message[:MESSAGE_MAX].rstrip(". ") if message else None


def why_unreachable(reason):
    """Why nothing answered, as a fixed phrase: never urllib's own words, which can name the Fathom's host, as a TLS
    error's "certificate is not valid for '<host>'" does."""
    text = str(reason).lower()
    if isinstance(reason, ssl.SSLError) or "certificate" in text or "ssl" in text:
        return "its TLS certificate could not be checked"
    if isinstance(reason, (socket.timeout, TimeoutError)) or "timed out" in text:
        return "it did not answer in time"
    if isinstance(reason, ConnectionRefusedError) or "refused" in text:
        return "it refused the connection"
    if isinstance(reason, socket.gaierror) or "name or service" in text or "nodename" in text:
        return "its name could not be looked up"
    return "the connection failed"


def as_queued(prompt):
    """The API prompt as it was queued: ComfyUI writes each node's IS_CHANGED answer into the prompt it hands a node, as
    `is_changed`, and that is its cache's bookkeeping, not the graph. Fathom Load Album's answer is NaN, which is not JSON,
    and a hash there would make one graph's bytes differ from run to run. ComfyUI's own dict is left as it is."""
    return {key: {k: v for k, v in node.items() if k != "is_changed"} if isinstance(node, dict) else node for key, node in prompt.items()}


class Client:
    """Calls one Fathom's `/pack/v1/` routes. Each call raises FathomError with one sentence; the credential is sent as a
    header alone and is never in a sentence."""

    def __init__(self, fathom, timeout=transport.TIMEOUT):
        self.fathom = fathom
        self.timeout = timeout
        self._url, self._credential = _address(fathom)

    def call(self, method, path, step, query=None, body=None, content_type=None):
        url = f"{self._url}{ROUTES}{path}"
        if query:
            url = f"{url}?{urllib.parse.urlencode(query)}"
        headers = {"Authorization": f"Bearer {self._credential}", "Accept": "application/json"}
        if content_type is not None:
            headers["Content-Type"] = content_type
        name = self.fathom.name
        try:
            return transport.fathom_request(method, url, headers, body, self.timeout)
        except transport.Answered as answered:
            code, message = _refusal(answered.body)
            if answered.status == 401:
                raise FathomError(f"{name} refused this pack's access, so pair this ComfyUI with it again, or take its new key in Fathom's Settings > Connections.") from None
            if answered.status == 409 and code == "PROMPT_CONFLICT":
                raise FathomError(f"{name} already holds another prompt under this prompt's id, so it took none of this prompt's results.") from None
            if answered.status == 409 and code == "PROMPT_UNKNOWN":
                raise PromptUnknown(f"{name} did not take the prompt this ComfyUI queued, so it took none of its results.") from None
            said = f": {message} ({answered.status} {code})" if message and code else f" ({answered.status})"
            raise FathomError(f"{name} refused to {step}{said}.") from None
        except transport.Unreachable as unreachable:
            raise FathomError(f"{name} could not be reached from this ComfyUI to {step}: {why_unreachable(unreachable.reason)}.") from None
        except transport.ProviderError as refused:
            raise FathomError(f"{name} was not asked to {step}: {refused}.") from None

    def json(self, path, step, query=None):
        data = self.call("GET", path, step, query)
        try:
            return json.loads(data)
        except ValueError:
            raise FathomError(f"{self.fathom.name} answered something other than JSON when asked to {step}.") from None

    def albums(self):
        return self.json("/albums", "list your albums")

    def album_images(self, album_id, favourites_only, limit):
        query = {"favourites_only": "1" if favourites_only else "0", "limit": str(limit)}
        return self.json(f"/albums/{urllib.parse.quote(album_id, safe='')}/images", "list the album's images", query)

    def image(self, image_id):
        return self.json(f"/images/{urllib.parse.quote(image_id, safe='')}", f"read the image {image_id}")

    def original(self, image_id):
        return self.call("GET", f"/images/{urllib.parse.quote(image_id, safe='')}/original", f"send the image {image_id}")

    def send_prompt(self, prompt_id, prompt):
        try:
            body = json.dumps({"prompt": as_queued(prompt)}, allow_nan=False).encode("utf-8")
        except ValueError:
            raise FathomError(f"Fathom Save could not send the prompt ComfyUI queued to {self.fathom.name}: it holds a number JSON cannot carry (NaN or infinity).") from None
        return self.call("PUT", f"/prompts/{urllib.parse.quote(prompt_id, safe='')}", "take the prompt this ComfyUI queued", body=body, content_type="application/json")

    def send_result(self, prompt_id, source_id, png):
        query = {"prompt_id": prompt_id, "source": source_id}
        data = self.call("POST", "/results", "take a result", query=query, body=png, content_type="image/png")
        try:
            return json.loads(data)
        except ValueError:
            return {}


# ---------- what the widgets read ----------


def image_id_of(text):
    """An image's id from the id itself or a link holding `/images/assets/<id>`. Raises FathomError."""
    value = (text or "").strip()
    found = LINK.search(value)
    if found:
        value = urllib.parse.unquote(found.group(1))
    if not ID.fullmatch(value):
        raise FathomError("Give Fathom Load Image an image's id, or the link Copy link address gives, holding /images/assets/<id>.")
    return value


ALBUM_OPTION = re.compile(r"\(([A-Za-z0-9_-]{1,64})\)\s*$")


def album_option(album):
    return f"{album.get('name') or 'Untitled'} ({album['id']})"


def album_id_of(text):
    """An album's id from a choice the album widget offers, `<name> (<id>)`, or an id typed in. Raises FathomError."""
    value = (text or "").strip()
    found = ALBUM_OPTION.search(value)
    if found:
        return found.group(1)
    if ID.fullmatch(value):
        return value
    raise FathomError("Choose an album, or type an album's id.")


_KEPT = {}
_KEPT_LOCK = threading.Lock()


def _kept(name, work):
    """`work()`'s answer, asked again only after KEPT_SECONDS, so ComfyUI's screens never wait on Fathom twice in a row."""
    now = time.monotonic()
    with _KEPT_LOCK:
        held = _KEPT.get(name)
        if held is not None and now - held[0] < KEPT_SECONDS:
            return held[1]
    answer = work()
    with _KEPT_LOCK:
        _KEPT[name] = (time.monotonic(), answer)
    return answer


def _ask_albums(fathom):
    try:
        albums = Client(fathom, QUICK_SECONDS).albums()
    except Exception:  # noqa: BLE001 - ComfyUI loses the node's definition if this raises, so any failure is a typed-in id.
        return None
    if not isinstance(albums, list):
        return None
    return [album_option(album) for album in albums if isinstance(album, dict) and isinstance(album.get("id"), str)]


def album_options():
    """The default Fathom's albums as the album widgets offer them, or None where it cannot be asked now, when the widget
    takes an id typed in instead. ComfyUI asks for them while it builds its node definitions and at every queued prompt,
    so the whole lookup, a slow name lookup included, gets QUICK_SECONDS on a thread of its own; past that the widget takes
    an id now, and the answer, when it comes, is kept for the next ask. Every answer is kept KEPT_SECONDS."""
    fathom = default_fathom()
    if fathom is None:
        return None
    name = ("albums", fathom.key)
    started = time.monotonic()
    with _KEPT_LOCK:
        held = _KEPT.get(name)
        if held is not None and started - held[0] < KEPT_SECONDS:
            return held[1]

    def ask():
        answer = _ask_albums(fathom)
        with _KEPT_LOCK:
            _KEPT[name] = (time.monotonic(), answer)

    worker = threading.Thread(target=ask, name="fathom-albums", daemon=True)
    worker.start()
    worker.join(QUICK_SECONDS)
    with _KEPT_LOCK:
        held = _KEPT.get(name)
        if held is not None and held[0] >= started:
            return held[1]
        # Still asking: a miss is kept, so later asks do not each start a thread, until the answer replaces it.
        _KEPT[name] = (time.monotonic(), None)
    return None


# ---------- the Settings > Fathom readout ----------


def readout():
    """Each held Fathom's label and whether its credential works now: `works` is whether `GET /pack/v1/albums` answered
    200, and `sentence` says why not. No address and no credential."""
    rows = []
    for fathom in held_fathoms():
        try:
            Client(fathom, QUICK_SECONDS).call("GET", "/albums", "list your albums")
            rows.append({"label": fathom.name, "works": True, "sentence": None})
        except FathomError as failed:
            rows.append({"label": fathom.name, "works": False, "sentence": str(failed)})
    return {"fathoms": rows}


async def _readout(request):
    return web.json_response(await _off_loop(_kept, "readout", readout))


def register(routes, pack_dir):
    """Adds `GET /fathom/nodes/access`, unsigned, for ComfyUI's own Settings > Fathom: it answers labels and yes or no alone."""
    routes.get(READOUT_PATH)(_readout)
