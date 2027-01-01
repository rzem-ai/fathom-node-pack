"""Trust between Fathom and this pack, by key, in place of a shared token (FTH-218).

Each Fathom holds an Ed25519 key pair and signs every request to the pack. The pack serves a route under `/fathom/v2/`
only when the request carries `X-Fathom-Key` (base64 of the raw 32-byte public key), `X-Fathom-Timestamp` (Unix
seconds), `X-Fathom-Nonce` (16 random bytes, base64url, no padding) and `X-Fathom-Signature` (base64 of the 64-byte
signature) over the UTF-8 bytes of

    fathom-pack-request-v1\\n<METHOD>\\n<raw path with query>\\n<timestamp>\\n<nonce>\\n<hex SHA-256 of the body>

where the key is on a line of the authorised keys file, the timestamp is within `SKEW_SECONDS` of the pack's clock and the
nonce is one that key has not sent in the last `NONCE_SECONDS`. Every check goes through `guard`, the one place a route
is let through; the path and body signed are the ones aiohttp received, `request.raw_path` and the raw body bytes.

The authorised keys file is `$XDG_CONFIG_HOME/fathom-node-pack/authorized_keys` (`XDG_CONFIG_HOME` counting only when
absolute), else `~/.config/fathom-node-pack/authorized_keys`, or the path in `FATHOM_PACK_KEYS_FILE`. Its lines are
`fathom-ed25519 <base64 key> <label>`; `#` lines and blank ones are ignored. Every signed route and Pair are refused
while it, its folder or the pack's key lies in a folder ComfyUI can write, is writable by its group or others, or is not
owned by the user ComfyUI runs as, and the log and the refusal say so. The pack's own X25519 key pair, `pack_key`, and
the Pack configs it holds, `configs/`, sit in the same folder, made owner-only. The pack seals nothing and signs
nothing with its key: Fathom seals each Pack config to it (`pack_config`). Every answer under `/fathom/v2/` carries the
public half in `X-Fathom-Pack-Key`.

A pack whose file holds no key opens a pairing window for `WINDOW_SECONDS` from loading (`start`). While it is open, a
Pair signed by the requesting key itself is taken and closes it; a removed last key never reopens it before a restart.

Refusals are JSON `{code, message}`: 401 UNSIGNED, BAD_SIGNATURE, STALE, REPLAYED; 403 NOT_TRUSTED (with `window_open`
and `trusts_any`), WINDOW_CLOSED; 503 KEYS_FILE_UNSAFE (naming the path and the fix), NO_CRYPTOGRAPHY; 400 BAD_LINE and
BAD_KEY for a line or key a trusted Fathom sent that is not one. No answer and no log line holds the keys file's lines
beyond what `GET trust` gives a trusted Fathom, the pack's private key or a Pack config.

On start the pack removes the old token file and a `.fathom-token` an earlier pack kept in its own folder, and no longer
reads `FATHOM_PACK_TOKEN_FILE`.
"""

import asyncio
import base64
import binascii
import collections
import contextlib
import hashlib
import json
import os
import re
import stat
import tempfile
import time

from aiohttp import web

from .disk_routes import PREFIX, Refused, _off_loop, in_comfyui_folders, log

try:
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
    from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat, PublicFormat
except ImportError:  # ComfyUI still loads the pack; every signed route answers NO_CRYPTOGRAPHY.
    Ed25519PublicKey = None

KEY_HEADER = "X-Fathom-Key"
TIMESTAMP_HEADER = "X-Fathom-Timestamp"
NONCE_HEADER = "X-Fathom-Nonce"
SIGNATURE_HEADER = "X-Fathom-Signature"
SIGNING_HEADERS = (KEY_HEADER, TIMESTAMP_HEADER, NONCE_HEADER, SIGNATURE_HEADER)
PACK_KEY_HEADER = "X-Fathom-Pack-Key"
SIGNED_PREFIX = "fathom-pack-request-v1"

# The version of the routes under PREFIX, which the unsigned version route answers.
PROTOCOL_VERSION = 2
SKEW_SECONDS = 300
NONCE_SECONDS = 600
# The most nonces remembered at once across every key. Past it the oldest is let go and every request no newer than it is
# refused as replayed, so memory stays bounded and no nonce let go can be sent again.
NONCES_MAX = 50_000
WINDOW_SECONDS = 600
# The most of the keys file read, and of a signed request's body taken whole; the write route streams its body.
KEYS_FILE_MAX = 1024 * 1024
BODY_MAX = 1024 * 1024
DRAIN_CHUNK = 1024 * 1024

FOLDER = "fathom-node-pack"
KEYS_NAME = "authorized_keys"
PACK_KEY_NAME = "pack_key"
CONFIGS_NAME = "configs"
KEYS_FILE_ENV = "FATHOM_PACK_KEYS_FILE"
# What the token scheme left behind, removed on start: the token file beside the keys file's default place, and the
# `.fathom-token` a pack before FTH-155 read from its own folder.
OLD_TOKEN_NAME = "token"
LEGACY_TOKEN_FILE = ".fathom-token"

LINE_TYPE = "fathom-ed25519"
LABEL_MAX = 64
KEY_TEXT = re.compile(r"^[A-Za-z0-9+/]{43}=$")
SIGNATURE_TEXT = re.compile(r"^[A-Za-z0-9+/]{86}==$")
NONCE_TEXT = re.compile(r"^[A-Za-z0-9_-]{22}$")
TIMESTAMP_TEXT = re.compile(r"^[0-9]{1,12}$")

# Where the guard leaves the checked signature for the route.
SIGNED = "fathom_signed"

NO_CRYPTOGRAPHY = "this ComfyUI has no cryptography package, so the pack can check no signature and serves nothing signed: install the pack's requirements and restart ComfyUI"
DEFAULT_KEYS_FILE = "~/.config/fathom-node-pack/authorized_keys"


class TrustRefused(Refused):
    """A request refused for who sent it, answered as `{code, message}` and anything `extra` adds."""

    def __init__(self, status, sentence, code, **extra):
        super().__init__(status, sentence, code)
        self.extra = extra

    def answer(self):
        return web.json_response({"code": self.code, "message": self.sentence, **self.extra}, status=self.status)


def available():
    """Whether this ComfyUI has the cryptography package the pack signs and seals with."""
    return Ed25519PublicKey is not None


# ---------- where things are ----------


def keys_path():
    """The authorised keys file: `FATHOM_PACK_KEYS_FILE` where set, else under `$XDG_CONFIG_HOME` when absolute, else
    under `~/.config`. None where no absolute path comes of it, as with no home folder."""
    named = os.environ.get(KEYS_FILE_ENV)
    if named:
        path = os.path.expanduser(named)
    else:
        path = os.path.join(_config_home(), FOLDER, KEYS_NAME)
    return os.path.normpath(path) if os.path.isabs(path) else None


def _config_home():
    config = os.environ.get("XDG_CONFIG_HOME")
    if not config or not os.path.isabs(config):
        config = os.path.join(os.path.expanduser("~"), ".config")
    return config


def keys_folder():
    path = keys_path()
    return None if path is None else os.path.dirname(path)


def pack_key_path():
    folder = keys_folder()
    return None if folder is None else os.path.join(folder, PACK_KEY_NAME)


def configs_folder():
    folder = keys_folder()
    return None if folder is None else os.path.join(folder, CONFIGS_NAME)


# ---------- the keys file's safety ----------


_said = set()


def _say(path, problem):
    """Logs why the pack serves nothing, once for each path and problem rather than on every request."""
    if (path, problem) not in _said:
        _said.add((path, problem))
        log.warning("Fathom node pack: %s", problem)


def _unsafe(path, fault, sentence):
    _say(path, sentence)
    return TrustRefused(503, sentence, "KEYS_FILE_UNSAFE", path=path, fault=fault)


def _owned_and_closed(found, path, kind):
    """None, or the refusal for a file or folder not owned by ComfyUI's user or writable by its group or others."""
    if found.st_uid != os.geteuid():
        return _unsafe(path, "owner", f"the pack's {kind} {path} is not owned by the user ComfyUI runs as, so the pack serves nothing signed: give it to that user (chown) or move it")
    if found.st_mode & 0o022:
        return _unsafe(path, "writable", f"the pack's {kind} {path} can be changed by users other than its owner, so the pack serves nothing signed: run chmod go-w {path}")
    return None


def _check_safe():
    """Raises KEYS_FILE_UNSAFE where the keys file, its folder or the pack's key is not one the pack may trust. A missing
    file or folder is safe: it holds no key."""
    path = keys_path()
    if path is None:
        raise _unsafe("", "no_home", f"no home folder gives the pack a place for its authorised keys file, so it serves nothing signed: start ComfyUI with {KEYS_FILE_ENV} naming one")
    folder = os.path.dirname(path)
    for each, is_inside in zip((path, folder), in_comfyui_folders(path, folder)):
        if is_inside:
            raise _unsafe(each, "in_comfyui", f"the pack's authorised keys file {path} lies in a folder ComfyUI can write, so the pack serves nothing signed: move it to {DEFAULT_KEYS_FILE}, outside ComfyUI's folders")
    try:
        found = os.stat(folder)
    except FileNotFoundError:
        return
    if not stat.S_ISDIR(found.st_mode):
        raise _unsafe(folder, "not_folder", f"the pack's authorised keys file's folder {folder} is not a folder, so the pack serves nothing signed: remove it and restart ComfyUI")
    refused = _owned_and_closed(found, folder, "keys folder")
    if refused is not None:
        raise refused
    for each, kind in ((path, "authorised keys file"), (os.path.join(folder, PACK_KEY_NAME), "key file")):
        try:
            found = os.stat(each)
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(found.st_mode):
            raise _unsafe(each, "not_file", f"the pack's {kind} {each} is not a file, so the pack serves nothing signed: remove it and restart ComfyUI")
        refused = _owned_and_closed(found, each, kind)
        if refused is not None:
            raise refused
    # The Pack configs' folder is held to the keys folder's rule, through a link too.
    configs = os.path.join(folder, CONFIGS_NAME)
    try:
        found = os.stat(configs)
    except FileNotFoundError:
        return
    if in_comfyui_folders(configs)[0]:
        raise _unsafe(configs, "in_comfyui", f"the pack's Pack configs folder {configs} lies in a folder ComfyUI can write, so the pack serves nothing signed: remove it and restart ComfyUI")
    if not stat.S_ISDIR(found.st_mode):
        raise _unsafe(configs, "not_folder", f"the pack's Pack configs folder {configs} is not a folder, so the pack serves nothing signed: remove it and restart ComfyUI")
    refused = _owned_and_closed(found, configs, "Pack configs folder")
    if refused is not None:
        raise refused


# ---------- lines ----------


def key_text(raw):
    return base64.b64encode(raw).decode("ascii")


def parse_key(text):
    """The raw 32-byte key from its base64, or None where it is not one."""
    if not isinstance(text, str) or not KEY_TEXT.fullmatch(text):
        return None
    try:
        raw = base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError):
        return None
    return raw if len(raw) == 32 and key_text(raw) == text else None


def label_problem(label):
    """Why a label is not one, or None: printable, no control characters, at most `LABEL_MAX` characters."""
    if not isinstance(label, str):
        return "a label is text"
    if len(label) > LABEL_MAX:
        return f"a label is at most {LABEL_MAX} characters"
    if not label.isprintable():
        return "a label holds only printable characters"
    return None


def parse_line(line):
    """`(key text, label)` from a `fathom-ed25519 <key> <label>` line. Raises ValueError saying what is wrong, never repeating it."""
    if not isinstance(line, str):
        raise ValueError("a key line is text")
    kind, _, rest = line.partition(" ")
    if kind != LINE_TYPE:
        raise ValueError(f"a key line starts with {LINE_TYPE}")
    text, _, label = rest.partition(" ")
    if parse_key(text) is None:
        raise ValueError("a key line's key is a 32-byte Ed25519 key in base64")
    problem = label_problem(label)
    if problem is not None:
        raise ValueError(problem)
    return text, label


def make_line(text, label):
    return f"{LINE_TYPE} {text} {label}" if label else f"{LINE_TYPE} {text}"


def _read_lines():
    """The keys file's text, one string per line, or [] with no file. Read only once `_check_safe` has passed."""
    path = keys_path()
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_CLOEXEC", 0))
    except FileNotFoundError:
        return []
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return []
        data = os.read(fd, KEYS_FILE_MAX + 1)
    finally:
        os.close(fd)
    if len(data) > KEYS_FILE_MAX:
        _say(path, f"the pack's authorised keys file {path} is longer than {KEYS_FILE_MAX} bytes; only what fits is read")
        data = data[:KEYS_FILE_MAX]
    return data.decode("utf-8", "replace").splitlines()


def _keys_in(lines):
    """The keys the lines trust, by their base64, each with its label, in file order. A line that is not one is skipped,
    and the log says which line, never what it holds."""
    trusted = {}
    for number, line in enumerate(lines, 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        try:
            text, label = parse_line(stripped)
        except ValueError:
            _say(keys_path(), f"line {number} of the pack's authorised keys file {keys_path()} is not a Fathom key line, so it trusts nothing")
            continue
        trusted.setdefault(text, label)
    return trusted


def trusted_keys():
    """The keys the authorised keys file trusts, `{base64 key: label}`. Raises KEYS_FILE_UNSAFE."""
    _check_safe()
    return _keys_in(_read_lines())


# ---------- writing ----------


def _make_folder(folder):
    """Makes the folder owner-only where it is not there; one already there is left as it is."""
    try:
        os.makedirs(folder, mode=0o700)
        os.chmod(folder, 0o700)
    except FileExistsError:
        pass


def write_atomically(path, data):
    """Writes `data` to `path` owner-only through a temporary file in the same folder, renamed into place."""
    folder = os.path.dirname(path)
    _make_folder(folder)
    fd, temp = tempfile.mkstemp(dir=folder, prefix=f".{os.path.basename(path)}-")
    try:
        with os.fdopen(fd, "wb") as handle:
            os.fchmod(handle.fileno(), 0o600)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(temp)
        raise


def _write_lines(lines):
    write_atomically(keys_path(), "".join(f"{line}\n" for line in lines).encode("utf-8"))


_LOCK = {"loop": None, "lock": None}


def _keys_lock():
    """The one lock every change to the keys file takes, made for the running loop."""
    loop = asyncio.get_running_loop()
    if _LOCK["loop"] is not loop:
        _LOCK.update(loop=loop, lock=asyncio.Lock())
    return _LOCK["lock"]


# ---------- the pack's key ----------


_PACK_KEYS = {}


def _load_pack_key(path):
    """The pack's X25519 private key at `path`, made owner-only where there is none. None where it cannot be had."""
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    except FileExistsError:
        pass
    else:
        made = X25519PrivateKey.generate()
        try:
            with os.fdopen(fd, "wb") as handle:
                os.fchmod(handle.fileno(), 0o600)
                handle.write(made.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption()))
                handle.flush()
                os.fsync(handle.fileno())
        except BaseException:
            with contextlib.suppress(OSError):
                os.remove(path)
            raise
        log.info("Fathom node pack: made its key at %s", path)
        return made
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | getattr(os, "O_NONBLOCK", 0))
    try:
        found = os.fstat(fd)
        if not stat.S_ISREG(found.st_mode) or found.st_uid != os.geteuid() or found.st_mode & 0o077:
            _say(path, f"the pack's key {path} can be read or changed by users other than its owner, so the pack opens no Pack config: run chmod 600 {path}")
            return None
        raw = os.read(fd, 33)
    finally:
        os.close(fd)
    if len(raw) != 32:
        _say(path, f"the pack's key {path} is not a key; remove it and restart ComfyUI to make another")
        return None
    return X25519PrivateKey.from_private_bytes(raw)


def pack_private_key(checked=False):
    """The pack's X25519 private key, made on first need, or None without cryptography or a safe place for it. `checked`
    where `_check_safe` has just passed for the request, so its place is not looked at again (FTH-346)."""
    if not available():
        return None
    if not checked:
        try:
            _check_safe()
        except TrustRefused:
            return None
    path = pack_key_path()
    held = _PACK_KEYS.get(path)
    if held is None:
        _make_folder(os.path.dirname(path))
        try:
            held = _load_pack_key(path)
        except OSError as error:
            _say(path, f"the pack could not read or make its key {path} ({error.strerror})")
            return None
        if held is not None:
            _PACK_KEYS[path] = held
    return held


def pack_key_raw(checked=False):
    private = pack_private_key(checked)
    return None if private is None else private.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)


def pack_key_text(checked=False):
    raw = pack_key_raw(checked)
    return None if raw is None else key_text(raw)


# ---------- the pairing window ----------


_WINDOW = {"opened": None, "closed": True}
_clock = time.monotonic
_now = time.time


def window_open(keys=None):
    """Whether a Pair would be taken now: cryptography there, within `WINDOW_SECONDS` of loading, never closed since, and
    the keys file safe and holding no key."""
    if not available() or _WINDOW["closed"] or _WINDOW["opened"] is None:
        return False
    if _clock() - _WINDOW["opened"] >= WINDOW_SECONDS:
        return False
    if keys is None:
        try:
            keys = trusted_keys()
        except TrustRefused:
            # Pair answers KEYS_FILE_UNSAFE while the file is unsafe, so no Pair would be taken.
            return False
    if keys:
        # Once the file holds a key the window is shut for good, even should that key go.
        _WINDOW["closed"] = True
        return False
    return True


def _close_window():
    _WINDOW["closed"] = True


# ---------- nonces ----------


class _Nonces:
    """The nonces each key sent in the last `NONCE_SECONDS`, bounded at `NONCES_MAX`."""

    def __init__(self):
        self.seen = collections.OrderedDict()
        self.floor = -1

    def _prune(self, now):
        while self.seen:
            _, (until, _) = next(iter(self.seen.items()))
            if until > now:
                break
            self.seen.popitem(last=False)

    def was_sent(self, key, nonce, timestamp):
        self._prune(_clock())
        return timestamp <= self.floor or (key, nonce) in self.seen

    def remember(self, key, nonce, timestamp):
        now = _clock()
        self._prune(now)
        self.seen[(key, nonce)] = (now + NONCE_SECONDS, timestamp)
        while len(self.seen) > NONCES_MAX:
            _, (_, dropped) = self.seen.popitem(last=False)
            self.floor = max(self.floor, dropped)


_NONCES = _Nonces()


# ---------- signing ----------


def body_digest(body):
    return hashlib.sha256(body).hexdigest()


def signed_string(method, raw_path, timestamp, nonce, digest):
    """The bytes a request's signature covers."""
    return "\n".join((SIGNED_PREFIX, method, raw_path, timestamp, nonce, digest)).encode("utf-8")


def sign(seed, method, raw_path, body, timestamp, nonce):
    """The four headers a Fathom holding the Ed25519 `seed` sends, as Fathom signs (for the tests and the vectors)."""
    private = Ed25519PrivateKey.from_private_bytes(seed)
    raw = private.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    signature = private.sign(signed_string(method, raw_path, timestamp, nonce, body_digest(body)))
    return {KEY_HEADER: key_text(raw), TIMESTAMP_HEADER: timestamp, NONCE_HEADER: nonce, SIGNATURE_HEADER: base64.b64encode(signature).decode("ascii")}


def verify(raw_key, signature, data):
    """Whether `signature` is `raw_key`'s over `data`."""
    try:
        Ed25519PublicKey.from_public_bytes(raw_key).verify(signature, data)
    except (InvalidSignature, ValueError):
        return False
    return True


class Signed:
    """A request whose headers passed: its key, and its signature, checked once the body it covers has been read."""

    def __init__(self, request, raw_key, text, timestamp, nonce, signature):
        self.request = request
        self.raw_key = raw_key
        self.key = text
        self.timestamp = timestamp
        self.nonce = nonce
        self.signature = signature
        self.hasher = hashlib.sha256()
        self.verified = False

    async def chunks(self, size):
        """The body a chunk at a time, each counted into what the signature must cover."""
        async for chunk in self.request.content.iter_chunked(size):
            self.hasher.update(chunk)
            yield chunk

    async def drain(self):
        async for _ in self.chunks(DRAIN_CHUNK):
            pass

    def verify(self):
        """Raises unless the signature covers the method, the raw path, the timestamp, the nonce and the body read, and
        the nonce is still unseen; then remembers the nonce."""
        if self.verified:
            return
        # The timestamp as the header carried it, so a signature over those bytes verifies; its value is checked for skew in `check`.
        data = signed_string(self.request.method, self.request.raw_path, self.request.headers[TIMESTAMP_HEADER], self.nonce, self.hasher.hexdigest())
        if not verify(self.raw_key, self.signature, data):
            raise TrustRefused(401, "the request's signature does not verify against its key", "BAD_SIGNATURE")
        if _NONCES.was_sent(self.key, self.nonce, self.timestamp):
            raise TrustRefused(401, "the request's nonce was sent before, so it is refused as a replay", "REPLAYED")
        _NONCES.remember(self.key, self.nonce, self.timestamp)
        self.verified = True


def _headers(request):
    sent = [request.headers.get(name) for name in SIGNING_HEADERS]
    if any(value is None for value in sent):
        raise TrustRefused(401, f"the request is not signed: it needs {', '.join(SIGNING_HEADERS)}", "UNSIGNED")
    text, timestamp, nonce, signature = sent
    raw = parse_key(text)
    if raw is None or not TIMESTAMP_TEXT.fullmatch(timestamp) or not NONCE_TEXT.fullmatch(nonce):
        raise TrustRefused(401, "the request's signing headers are not of the form Fathom sends", "BAD_SIGNATURE")
    try:
        decoded_nonce = base64.urlsafe_b64decode(nonce + "==")
        decoded_signature = base64.b64decode(signature, validate=True) if SIGNATURE_TEXT.fullmatch(signature) else b""
    except (binascii.Error, ValueError):
        decoded_nonce, decoded_signature = b"", b""
    if len(decoded_nonce) != 16 or len(decoded_signature) != 64:
        raise TrustRefused(401, "the request's signing headers are not of the form Fathom sends", "BAD_SIGNATURE")
    return raw, text, int(timestamp), nonce, decoded_signature


async def _whole_body(request):
    if request.content_length is not None and request.content_length > BODY_MAX:
        raise TrustRefused(413, f"a signed request's body is at most {BODY_MAX} bytes", "TOO_LARGE")
    body = await request.read()
    if len(body) > BODY_MAX:
        raise TrustRefused(413, f"a signed request's body is at most {BODY_MAX} bytes", "TOO_LARGE")
    return body


async def check(request, streamed=False, pair=False):
    """The request's signature, checked before anything the route does: by a trusted key, or for Pair by the key it
    carries. With `streamed` the body is left for the route to read through `Signed.chunks`, which must call
    `Signed.verify` before it changes anything. Raises `TrustRefused`."""
    if not available():
        raise TrustRefused(503, NO_CRYPTOGRAPHY, "NO_CRYPTOGRAPHY")
    keys = trusted_keys()
    raw, text, timestamp, nonce, signature = _headers(request)
    if not pair and text not in keys:
        opened = window_open(keys)
        raise TrustRefused(403, "this pack does not trust the key the request was signed with", "NOT_TRUSTED", window_open=opened, trusts_any=bool(keys))
    if abs(_now() - timestamp) > SKEW_SECONDS:
        raise TrustRefused(401, f"the request's timestamp is more than {SKEW_SECONDS} seconds from this ComfyUI's clock", "STALE")
    if _NONCES.was_sent(text, nonce, timestamp):
        raise TrustRefused(401, "the request's nonce was sent before, so it is refused as a replay", "REPLAYED")
    signed = Signed(request, raw, text, timestamp, nonce, signature)
    if not streamed:
        signed.hasher.update(await _whole_body(request))
        signed.verify()
    return signed


def signed_of(request):
    return request[SIGNED]


# ---------- the guard ----------


def with_pack_key(response, checked=False):
    """`response` carrying the pack's public key, where the pack has one and the answer has not gone yet. `checked` is as `pack_private_key` takes it."""
    text = None if response.prepared else pack_key_text(checked)
    if text is not None:
        response.headers[PACK_KEY_HEADER] = text
    return response


def stream_response(**kwargs):
    """A streamed answer, carrying the pack's public key as every answer does. Made only by a route behind `guard`, whose check has passed."""
    return with_pack_key(web.StreamResponse(**kwargs), checked=True)


def _unexpected(error):
    return web.json_response({"error": "the pack could not answer", "code": "EIO"}, status=500)


async def _settled(signed, answer, *args):
    """The answer to a request the route gave up on, unless its body, read to the end, does not carry its signature,
    so a request not signed by a trusted Fathom learns nothing of what the route found."""
    if signed is not None and not signed.verified:
        try:
            await signed.drain()
            signed.verify()
        except TrustRefused as refused:
            return refused.answer()
        except Exception:  # noqa: BLE001  The caller went or the body broke: nothing of the route's answer is given.
            return TrustRefused(401, "the request's body could not be read to check its signature", "BAD_SIGNATURE").answer()
    return answer(*args)


def guard(pack_dir, handler, failed=_unexpected, streamed=False, unsigned=None, pair=False):
    """A route behind the signature: checked first, before the route reads anything; then the route; every answer, a
    refusal or a failure included, carrying the pack's key. `unsigned`, where given, answers a request carrying no
    signing header at all. `failed` answers an error the route raised that is not a refusal."""

    async def route(request):
        signed = None
        try:
            if unsigned is not None and not any(name in request.headers for name in SIGNING_HEADERS):
                response = await unsigned(request, pack_dir)
            else:
                signed = await check(request, streamed=streamed, pair=pair)
                request[SIGNED] = signed
                response = await handler(request, pack_dir)
        except Refused as refused:
            response = await _settled(signed, refused.answer)
        except Exception as error:  # noqa: BLE001  Answered by `failed`, so no traceback goes back to the caller.
            response = await _settled(signed, _failed_answer, failed, error)
        # `check` answered only once `_check_safe` had passed for this request.
        return with_pack_key(response, checked=signed is not None)

    return route


def _failed_answer(failed, error):
    try:
        return failed(error)
    except Exception:  # noqa: BLE001
        return _unexpected(error)


# ---------- start ----------


def start(pack_dir):
    """As ComfyUI loads the pack: removes what the token scheme left, makes the pack's key where it may, and opens the
    pairing window where the keys file holds no key."""
    for old in (os.path.join(_config_home(), FOLDER, OLD_TOKEN_NAME), os.path.join(pack_dir, LEGACY_TOKEN_FILE)):
        try:
            if os.path.isdir(old) and not os.path.islink(old):
                continue
            os.remove(old)
            log.info("Fathom node pack: removed %s, which the token scheme left; the pack now trusts Fathoms by key", old)
        except FileNotFoundError:
            pass
        except OSError as error:
            log.warning("Fathom node pack: could not remove %s (%s), which it no longer reads", old, error.strerror)
    _WINDOW.update(opened=_clock(), closed=False)
    if not available():
        log.warning("Fathom node pack: %s", NO_CRYPTOGRAPHY)
        return
    pack_private_key()
    try:
        if trusted_keys():
            _close_window()
    except TrustRefused:
        pass


# ---------- routes ----------


async def _object(request):
    try:
        body = json.loads(await request.read() or b"null")
    except ValueError:
        raise Refused(422, "the request is a JSON object") from None
    if not isinstance(body, dict):
        raise Refused(422, "the request is a JSON object")
    return body


def _bad_line(sentence):
    return TrustRefused(400, sentence, "BAD_LINE")


async def _pair(request, pack_dir):
    """Trusts the key the request was signed with, while the window is open and the file holds no key."""
    signed = signed_of(request)
    body = await _object(request)
    async with _keys_lock():
        keys = trusted_keys()
        if signed.key not in keys:
            if not window_open(keys):
                raise TrustRefused(403, "the pack's pairing window is closed: restart ComfyUI and choose Pair within 10 minutes, or add this Fathom from one the pack trusts", "WINDOW_CLOSED")
            label = body.get("label", "")
            problem = label_problem(label)
            if problem is not None:
                raise _bad_line(problem)
            lines = await _off_loop(_read_lines)
            await _off_loop(_write_lines, [*lines, make_line(signed.key, label)])
            _close_window()
            log.info("Fathom node pack: paired with a Fathom and closed its pairing window")
    return web.json_response({"pack_key": pack_key_text()})


def _trust_answer(request, keys):
    from . import pack_config

    return web.json_response({
        "trusted": [{"key": text, "label": label} for text, label in keys.items()],
        "fingerprint": pack_config.held_fingerprint(signed_of(request).raw_key),
    })


async def _trust(request, pack_dir):
    """The Fathoms the pack trusts, and the fingerprint of the Pack config it holds for the one asking."""
    return _trust_answer(request, await _off_loop(trusted_keys))


async def _trust_add(request, pack_dir):
    """Trusts another Fathom by its public line, `{line}`; one already trusted is left as it is."""
    line = (await _object(request)).get("line")
    try:
        text, label = parse_line(line.strip() if isinstance(line, str) else line)
    except ValueError as bad:
        raise _bad_line(str(bad)) from None
    async with _keys_lock():
        keys = trusted_keys()
        if text not in keys:
            lines = await _off_loop(_read_lines)
            await _off_loop(_write_lines, [*lines, make_line(text, label)])
            _close_window()
            log.info("Fathom node pack: a trusted Fathom added another")
        keys = trusted_keys()
    return _trust_answer(request, keys)


async def _trust_remove(request, pack_dir):
    """Stops trusting the Fathom `{key}` names and drops the Pack config held for it; the window stays closed."""
    from . import pack_config

    text = (await _object(request)).get("key")
    raw = parse_key(text)
    if raw is None:
        raise TrustRefused(400, "key is a 32-byte Ed25519 key in base64", "BAD_KEY")
    async with _keys_lock():
        trusted_keys()
        lines = await _off_loop(_read_lines)
        kept = [line for line in lines if _key_of(line) != text]
        if len(kept) != len(lines):
            await _off_loop(_write_lines, kept)
            log.info("Fathom node pack: a trusted Fathom removed one")
        await _off_loop(pack_config.drop, raw)
        keys = trusted_keys()
    return _trust_answer(request, keys)


def _key_of(line):
    try:
        return parse_line(line.strip())[0]
    except ValueError:
        return None


ROUTES = {
    ("POST", "pair"): (_pair, True),
    ("GET", "trust"): (_trust, False),
    ("POST", "trust/add"): (_trust_add, False),
    ("POST", "trust/remove"): (_trust_remove, False),
}


def register(routes, pack_dir):
    """Adds Pair and the trust routes, each behind the signature; Pair's by the key it carries."""
    for (method, name), (handler, pair) in ROUTES.items():
        routes.route(method, f"{PREFIX}/{name}")(guard(pack_dir, handler, pair=pair))
