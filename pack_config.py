"""The Pack configs this pack holds, one for each Fathom it trusts, each sealed by that Fathom to the pack's key (FTH-218).

A Pack config names the proxies a fetch may go through (`proxies`, each `type` http, https or socks5 with `host`, `port`
and optional `username` and `password`), NordVPN's service credentials (`nordvpn`) and the source keys (`keys`:
`civitai`, `huggingface`, `fal`, `replicate`) with, where any source is switched off in that Fathom, `off`, the names of
those, whose nodes are then refused (FTH-358; `keys.py`), and, from a Fathom with a tailnet listener, where the Fathom nodes
reach it (`fathom`: `url` and the pack `credential` they send, FTH-217; `fathom_access`). Fathom sends it in a signed
`PUT /fathom/v2/config` whose body is `{"v": 1, "epk", "nonce", "ct", "fingerprint"}`: `epk` an ephemeral X25519 public
key, `nonce` 12 bytes and `ct` the AES-256-GCM ciphertext with its 16-byte tag, each base64, under the key HKDF-SHA256
derives from the X25519 shared secret of the ephemeral key and the pack's key (salt the ephemeral key then the pack's
public key, raw; info `fathom-pack-config-v1`; 32 bytes), with AAD `fathom-pack-config-v1:<base64 Fathom key>`; and `fingerprint` the hex
HMAC-SHA256 of the plaintext under a key Fathom derives from its own private key, which the pack cannot check and only
reports back. The pack keeps a body only if it opens under its key, and stores it as sent, sealed, owner-only, at
`configs/<hex SHA-256 of the Fathom's raw key>.json` beside the authorised keys file.

A fetch opens, for that fetch alone, the Pack config of the Fathom that signed it; `POST /fathom/v2/config/hold` opens
it and holds it in memory for the fal and Replicate nodes (`keys.py`) until another Fathom holds its own or ComfyUI
restarts, and a config that the same Fathom sends meanwhile takes its place at once. Either answers 409 CONFIG_OUT_OF_DATE
when the pack holds none for that Fathom or the request's `X-Fathom-Config-Fingerprint` is not the one it holds, a hold
also where the config was replaced while it was being opened, so that an older one is never put back. One that cannot be
stored, as on a full disk, still takes the place of the one held, and an older one that is stored goes. Opened values are
returned to the one caller and never logged or answered.
"""

import base64
import binascii
import contextlib
import hashlib
import hmac
import ipaddress
import json
import os
import re

from aiohttp import web

from . import pack_trust
from .disk_routes import PREFIX, Refused, _off_loop

try:
    from cryptography.exceptions import InvalidTag
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
except ImportError:  # A ComfyUI without the pack's requirements: no config can be opened, and every signed route says so.
    AESGCM = None

FORMAT = 1
INFO = b"fathom-pack-config-v1"
AAD_PREFIX = "fathom-pack-config-v1:"
FINGERPRINT_INFO = b"fathom-pack-config-fingerprint-v1"
FINGERPRINT_HEADER = "X-Fathom-Config-Fingerprint"
NONCE_BYTES = 12
TAG_BYTES = 16
FINGERPRINT = re.compile(r"^[0-9a-f]{64}$")
BASE64 = re.compile(r"^[A-Za-z0-9+/]+={0,2}$")
# A key or a credential is visible ASCII with no spaces, as Fathom's own fetch holds a key to.
TOKEN = re.compile(r"^[\x21-\x7e]+$")
HOSTNAME = re.compile(r"^(?=.{1,253}$)(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)*[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?$")
PROXY_TYPES = ("http", "https", "socks5")
# The longest address of a Fathom a config may carry (FTH-217).
URL_MAX = 2048
KEY_NAMES = ("civitai", "huggingface", "fal", "replicate")

OUT_OF_DATE = "the pack holds no Pack config from this Fathom that matches the one it sent the fingerprint of, so it needs sending again"
INVALID = "the Pack config is not one Fathom sealed to this pack's key"


class Invalid(Refused):
    """A sealed body that is not of the form, or does not open. Names nothing it holds."""

    def __init__(self, sentence=INVALID):
        super().__init__(422, sentence, "CONFIG_INVALID")


class OutOfDate(pack_trust.TrustRefused):
    def __init__(self):
        super().__init__(409, OUT_OF_DATE, "CONFIG_OUT_OF_DATE")


# ---------- sealing, as Fathom seals ----------


def _raw_public(private):
    return private.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)


def _aes_key(shared, epk, pack_key):
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=epk + pack_key, info=INFO).derive(shared)


def aad(fathom_key):
    return (AAD_PREFIX + pack_trust.key_text(fathom_key)).encode("utf-8")


def fingerprint(fathom_seed, plaintext):
    """The fingerprint Fathom computes for a plaintext: hex HMAC-SHA256 under HKDF-SHA256 of its Ed25519 seed."""
    key = HKDF(algorithm=hashes.SHA256(), length=32, salt=b"", info=FINGERPRINT_INFO).derive(fathom_seed)
    return hmac.new(key, plaintext, hashlib.sha256).hexdigest()


def seal(plaintext, pack_key, fathom_key, fingerprint_hex, _ephemeral=None, _nonce=None):
    """A Pack config body sealed to the pack's raw public key for the Fathom whose raw public key is `fathom_key`, as
    Fathom seals one. `_ephemeral` (a raw X25519 private key) and `_nonce` are fixed only by the tests and the vectors."""
    ephemeral = X25519PrivateKey.from_private_bytes(_ephemeral) if _ephemeral is not None else X25519PrivateKey.generate()
    nonce = _nonce if _nonce is not None else os.urandom(NONCE_BYTES)
    epk = _raw_public(ephemeral)
    key = _aes_key(ephemeral.exchange(X25519PublicKey.from_public_bytes(pack_key)), epk, pack_key)
    ct = AESGCM(key).encrypt(nonce, plaintext, aad(fathom_key))
    encode = lambda raw: base64.b64encode(raw).decode("ascii")  # noqa: E731
    return {"v": FORMAT, "epk": encode(epk), "nonce": encode(nonce), "ct": encode(ct), "fingerprint": fingerprint_hex}


# ---------- opening ----------


def _decoded(text, length=None):
    if not isinstance(text, str) or not BASE64.fullmatch(text):
        raise Invalid()
    try:
        raw = base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError):
        raise Invalid() from None
    if length is not None and len(raw) != length:
        raise Invalid()
    return raw


def _form(body):
    """The sealed body's parts, checked for their form: `(epk, nonce, ct, fingerprint)`. Raises `Invalid`."""
    if not isinstance(body, dict) or type(body.get("v")) is not int or body["v"] != FORMAT:
        raise Invalid()
    fingerprint_hex = body.get("fingerprint")
    if not isinstance(fingerprint_hex, str) or not FINGERPRINT.fullmatch(fingerprint_hex):
        raise Invalid()
    ct = _decoded(body.get("ct"))
    if len(ct) <= TAG_BYTES:
        raise Invalid()
    return _decoded(body.get("epk"), 32), _decoded(body.get("nonce"), NONCE_BYTES), ct, fingerprint_hex


def _credential(value):
    return value is None or (isinstance(value, str) and TOKEN.fullmatch(value) is not None)


def _host(value):
    if not isinstance(value, str):
        return False
    try:
        ipaddress.ip_address(value)
        return True
    except ValueError:
        return HOSTNAME.fullmatch(value) is not None


def _checked(plain):
    """The plaintext as the config's form holds it. Raises `Invalid`."""
    if not isinstance(plain, dict):
        raise Invalid()
    proxies = plain.get("proxies", {})
    if not isinstance(proxies, dict):
        raise Invalid()
    for name, proxy in proxies.items():
        if not isinstance(name, str) or not name or not isinstance(proxy, dict) or proxy.get("type") not in PROXY_TYPES or not _host(proxy.get("host")):
            raise Invalid()
        port = proxy.get("port")
        if type(port) is not int or not 0 < port < 65536 or not _credential(proxy.get("username")) or not _credential(proxy.get("password")):
            raise Invalid()
    nordvpn = plain.get("nordvpn")
    if nordvpn is not None and (not isinstance(nordvpn, dict) or not all(isinstance(nordvpn.get(field), str) and TOKEN.fullmatch(nordvpn[field]) for field in ("username", "password"))):
        raise Invalid()
    keys = plain.get("keys", {})
    if not isinstance(keys, dict) or not all(_credential(keys.get(name)) for name in KEY_NAMES):
        raise Invalid()
    off = plain.get("off", [])
    if not isinstance(off, list) or not all(isinstance(name, str) for name in off):
        raise Invalid()
    # A name this pack does not know is a later Fathom's, and says nothing of the sources it does.
    checked = {"proxies": proxies, "nordvpn": nordvpn, "keys": {name: keys[name] for name in KEY_NAMES if keys.get(name)}, "off": [name for name in KEY_NAMES if name in off]}
    fathom = plain.get("fathom")
    if fathom is not None:
        url, credential = (fathom.get("url"), fathom.get("credential")) if isinstance(fathom, dict) else (None, None)
        if not isinstance(url, str) or not 0 < len(url) <= URL_MAX or not TOKEN.fullmatch(url) or not isinstance(credential, str) or not TOKEN.fullmatch(credential):
            raise Invalid()
        checked["fathom"] = {"url": url, "credential": credential}
    return checked


def open_plaintext(body, fathom_key, private=None):
    """The plaintext of a sealed body for the Fathom `fathom_key`, opened with the pack's key. Raises `Invalid`."""
    private = private if private is not None else pack_trust.pack_private_key()
    if AESGCM is None or private is None:
        raise pack_trust.TrustRefused(503, pack_trust.NO_CRYPTOGRAPHY, "NO_CRYPTOGRAPHY")
    epk, nonce, ct, _ = _form(body)
    try:
        shared = private.exchange(X25519PublicKey.from_public_bytes(epk))
        return AESGCM(_aes_key(shared, epk, _raw_public(private))).decrypt(nonce, ct, aad(fathom_key))
    except (InvalidTag, ValueError):
        raise Invalid() from None


def opened(body, fathom_key):
    """A sealed body opened for its one caller: `{"proxies", "nordvpn", "keys", "off"}`, and `fathom` where it carries one. Raises `Invalid`."""
    try:
        plain = json.loads(open_plaintext(body, fathom_key).decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise Invalid() from None
    return _checked(plain)


# ---------- the stored configs ----------


def _path_for(fathom_key):
    folder = pack_trust.configs_folder()
    return None if folder is None else os.path.join(folder, f"{hashlib.sha256(fathom_key).hexdigest()}.json")


def stored(fathom_key):
    """The sealed body held for the Fathom, or None."""
    path = _path_for(fathom_key)
    if path is None:
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            body = json.load(handle)
        _form(body)
    except (OSError, ValueError, Invalid):
        return None
    return body


def held_fingerprint(fathom_key):
    body = stored(fathom_key)
    return None if body is None else body["fingerprint"]


def _unstore(fathom_key):
    path = _path_for(fathom_key)
    if path is not None:
        with contextlib.suppress(FileNotFoundError):
            os.remove(path)


def drop(fathom_key):
    """Forgets the Fathom's Pack config, on disk and held."""
    _unstore(fathom_key)
    if _HELD["fathom"] == fathom_key:
        _HELD.update(fathom=None, config=None)


def _store(fathom_key, body):
    """Stores the sealed body in place of the one before it. Where it cannot be stored, one that says something else goes all
    the same: the Fathom has replaced it, so no hold or fetch may go by it."""
    try:
        pack_trust.write_atomically(_path_for(fathom_key), json.dumps(body, separators=(",", ":")).encode("utf-8"))
    except OSError:
        if held_fingerprint(fathom_key) != body["fingerprint"]:
            with contextlib.suppress(OSError):
                _unstore(fathom_key)
        raise


def _asked_for(request):
    """The sealed body stored for the Fathom that signed `request`. Raises `OutOfDate` where there is none, or the request's
    fingerprint is missing or not that body's."""
    body = stored(pack_trust.signed_of(request).raw_key)
    sent = request.headers.get(FINGERPRINT_HEADER)
    if body is None or sent is None or not hmac.compare_digest(sent.encode("utf-8", "replace"), body["fingerprint"].encode("ascii")):
        raise OutOfDate()
    return body


def for_request(request):
    """The Pack config of the Fathom that signed `request`, opened for this request alone. Raises `OutOfDate` where the
    pack holds none for it, or the request's fingerprint is missing or not the one held."""
    try:
        return opened(_asked_for(request), pack_trust.signed_of(request).raw_key)
    except Invalid:
        # Held but no longer opening, as after the pack's key was made again: Fathom sends it again.
        raise OutOfDate() from None


# The Pack config `config/hold` last opened, or the one the same Fathom has sent since, and whose it is, held in memory
# alone until ComfyUI restarts.
_HELD = {"fathom": None, "config": None}


def held():
    """The Pack config the fal and Replicate nodes use, or None."""
    return _HELD["config"]


# ---------- routes ----------


async def _put_config(request, pack_dir):
    """Keeps the sealed Pack config the request carries for the Fathom that signed it, once it opens under the pack's key, and
    holds it in place of the one held for that same Fathom."""
    fathom_key = pack_trust.signed_of(request).raw_key
    try:
        body = json.loads(await request.read())
    except ValueError:
        raise Invalid() from None
    config = await _off_loop(opened, body, fathom_key)
    epk, nonce, ct, fingerprint_hex = _form(body)
    kept = {"v": FORMAT, "epk": body["epk"], "nonce": body["nonce"], "ct": body["ct"], "fingerprint": fingerprint_hex}
    # Under the lock trust/remove takes, and only while the Fathom is still trusted, so a removal never leaves its config behind.
    async with pack_trust._keys_lock():
        keys = pack_trust.trusted_keys()
        if pack_trust.signed_of(request).key not in keys:
            raise pack_trust.TrustRefused(403, "this pack no longer trusts the key the request was signed with", "NOT_TRUSTED", window_open=pack_trust.window_open(keys), trusts_any=bool(keys))
        # Held before it is stored, so that one that cannot be, as with a full disk, leaves no older key in use.
        if _HELD["fathom"] == fathom_key:
            _HELD["config"] = config
        await _off_loop(_store, fathom_key, kept)
    return web.json_response({"fingerprint": fingerprint_hex})


async def _hold(request, pack_dir):
    """Opens the requesting Fathom's Pack config and holds it for the fal and Replicate nodes; the last to hold wins."""
    config = await _off_loop(for_request, request)
    # Under the lock trust/remove takes, and only while the Fathom is still trusted, so a removal never leaves its config held.
    async with pack_trust._keys_lock():
        keys = pack_trust.trusted_keys()
        if pack_trust.signed_of(request).key not in keys:
            raise pack_trust.TrustRefused(403, "this pack no longer trusts the key the request was signed with", "NOT_TRUSTED", window_open=pack_trust.window_open(keys), trusts_any=bool(keys))
        # Another may have been stored since that one was opened, and an older one is never held over it.
        await _off_loop(_asked_for, request)
        _HELD.update(fathom=pack_trust.signed_of(request).raw_key, config=config)
    return web.json_response({"held": True})


ROUTES = {("PUT", "config"): _put_config, ("POST", "config/hold"): _hold}


def register(routes, pack_dir):
    """Adds `PUT /fathom/v2/config` and `POST /fathom/v2/config/hold`, each behind the signature."""
    for (method, name), handler in ROUTES.items():
        routes.route(method, f"{PREFIX}/{name}")(pack_trust.guard(pack_dir, handler))
