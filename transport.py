"""Plain urllib requests, so the pack adds no dependency to ComfyUI: to a provider over https only, and to a Fathom's own
routes (`fathom_request`) over https, or plain http to a tailnet host alone."""

import ipaddress
import json
import urllib.error
import urllib.parse
import urllib.request

TIMEOUT = 120


class ProviderError(RuntimeError):
    pass


def https_only(url, provider="the provider"):
    """A URL taken from a provider's reply is fetched only over https; the error names the scheme, never the reply."""
    scheme = urllib.parse.urlsplit(url).scheme
    if scheme.lower() != "https":
        raise ProviderError(f"{provider} gave a {scheme or 'schemeless'} URL; only https is fetched.")
    return url


class _HttpsRedirects(urllib.request.HTTPRedirectHandler):
    """Follows a redirect only to https, so a downgrade never carries a key over plain http."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        https_only(newurl, "a redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _build_opener():
    # Built by hand rather than with build_opener, so it has no file, ftp, data or plain http handler.
    opener = urllib.request.OpenerDirector()
    for handler in (urllib.request.HTTPSHandler(), urllib.request.HTTPDefaultErrorHandler(), urllib.request.HTTPErrorProcessor(), _HttpsRedirects()):
        opener.add_handler(handler)
    return opener


_opener = _build_opener()


def request(method, url, headers=None, body=None, provider="the provider", body_in_error=False):
    """Send a request and return the response bytes. A failure raises ProviderError naming the provider, its step and the
    status; only a submit, whose reply is the provider's own validation of the inputs, adds a short excerpt of its body."""
    https_only(url, provider)
    req = urllib.request.Request(url, data=body, method=method, headers=headers or {})
    try:
        with _opener.open(req, timeout=TIMEOUT) as response:
            return response.read()
    except ProviderError:
        raise
    except urllib.error.HTTPError as error:
        detail = f": {error.read().decode('utf-8', 'replace')[:500]}" if body_in_error else "."
        raise ProviderError(f"{provider} answered {error.code}{detail}") from None
    except urllib.error.URLError as error:
        raise ProviderError(f"{provider} could not be reached: {error.reason}") from None


# ---------- Fathom's own routes (FTH-217) ----------

# Tailscale's addresses, 100.64.0.0/10, and the names its MagicDNS gives under ts.net.
TAILNET = ipaddress.ip_network("100.64.0.0/10")
TAILNET_SUFFIX = ".ts.net"


class Answered(ProviderError):
    """Fathom answered with an error status. `body` is what it sent, to read its `{code, message}` from; never a header."""

    def __init__(self, status, body):
        super().__init__(f"answered {status}")
        self.status = status
        self.body = body


class Unreachable(ProviderError):
    """Nothing answered: `reason` says why, as urllib gives it, holding no header or body."""

    def __init__(self, reason):
        super().__init__(f"could not be reached: {reason}")
        self.reason = reason


def tailnet_host(host):
    """Whether a host is on the tailnet: an address in 100.64.0.0/10, or a name ending `.ts.net`."""
    if not isinstance(host, str) or not host:
        return False
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return host.lower().rstrip(".").endswith(TAILNET_SUFFIX)
    return address.version == 4 and address in TAILNET


def fathom_url(url):
    """A URL a Fathom node may call: https anywhere, plain http only to a tailnet host, never with a user or password in it."""
    parts = urllib.parse.urlsplit(url)
    scheme = parts.scheme.lower()
    if parts.username is not None or parts.password is not None or not parts.hostname:
        raise ProviderError("the address is not one the pack calls")
    if scheme == "https" or (scheme == "http" and tailnet_host(parts.hostname)):
        return url
    if scheme == "http":
        raise ProviderError("its address is plain http to a host off the tailnet, and the pack sends its credential over plain http only on the tailnet")
    raise ProviderError(f"its address is a {scheme or 'schemeless'} URL, and the pack calls only http on the tailnet or https")


def _origin(url):
    """A URL's scheme, host and port, the port its scheme's own where it names none."""
    parts = urllib.parse.urlsplit(url)
    scheme = parts.scheme.lower()
    try:
        port = parts.port
    except ValueError:
        return None
    return scheme, (parts.hostname or "").lower(), port if port is not None else {"http": 80, "https": 443}.get(scheme)


class _SameHostRedirects(urllib.request.HTTPRedirectHandler):
    """Follows a redirect only to the same scheme, host and port, and only by a URL `fathom_url` allows, so the credential
    stays with that Fathom and never moves to plain http."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        before = _origin(req.full_url)
        if before is None or not before[1] or _origin(newurl) != before:
            raise ProviderError("it answered with a redirect to another address, which the pack does not follow")
        fathom_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _build_fathom_opener():
    # By hand, as `_build_opener`: no file, ftp or data handler, and no proxy handler, so nothing goes but straight to the Fathom.
    opener = urllib.request.OpenerDirector()
    for handler in (urllib.request.HTTPHandler(), urllib.request.HTTPSHandler(), urllib.request.HTTPDefaultErrorHandler(), urllib.request.HTTPErrorProcessor(), _SameHostRedirects()):
        opener.add_handler(handler)
    return opener


_fathom_opener = _build_fathom_opener()


def fathom_request(method, url, headers=None, body=None, timeout=TIMEOUT):
    """Calls a Fathom's route and returns the answer's bytes. Raises `Answered` for an error status, `Unreachable` where
    nothing answered, and ProviderError for an address or redirect the pack does not call. No error holds a header."""
    fathom_url(url)
    req = urllib.request.Request(url, data=body, method=method, headers=headers or {})
    try:
        with _fathom_opener.open(req, timeout=timeout) as response:
            return response.read()
    except ProviderError:
        raise
    except urllib.error.HTTPError as error:
        try:
            answer = error.read()
        except Exception:  # noqa: BLE001
            answer = b""
        raise Answered(error.code, answer) from None
    except urllib.error.URLError as error:
        raise Unreachable(error.reason) from None
    except (OSError, ValueError) as error:
        raise Unreachable(error) from None


def request_json(method, url, headers=None, payload=None, provider="the provider", body_in_error=False):
    headers = dict(headers or {})
    body = None
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    data = request(method, url, headers, body, provider, body_in_error)
    return json.loads(data) if data else {}
