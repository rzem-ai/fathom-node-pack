"""Write routes on ComfyUI's server, through which Fathom changes this ComfyUI's model files and saved workflows (FTH-65.3).

Every route is a POST behind the same signature as the read routes in `disk_routes`, checked first by `pack_trust.guard`,
so a request not signed by a Fathom the pack trusts touches nothing (FTH-218). `write` streams its body: its signing
headers, key, timestamp and nonce are checked before a byte is read, and the signature over the body once the last byte
is on disk and before the file is given its name; a refusal before then is answered only once the body, read to the end,
is shown to carry the signature, so a request no trusted Fathom signed learns nothing of the path. Every path a route takes is held to the read routes' rules: absolute and plain, inside one of the
ComfyUI's directories (its model directories and ComfyUI's workflows folder, FTH-65.4.2), no segment below the
directory starting with a dot, and never through a symlinked folder; for a folder reached through a link Fathom sends its
real path, which must lie inside them. No path may lie in the folder holding the pack (`custom_nodes`), whatever
directory holds it. The entry a route changes is never the directory itself, and a name already taken is refused with
`EXISTS`, as Fathom's SFTP writer refuses it, by every route but `replace`. A file or folder to delete in a folder that has gone is already gone, as
over SFTP.

Each change is made through a handle on the folder holding the entry, opened with `O_NOFOLLOW`, so that folder swapped
for a link after the path was checked is refused rather than written through. A folder above it is not covered, and a
folder's move, and a file's on a filesystem with no hard links, look and then rename, so a name taken between the two is
replaced: the same windows the SFTP writer has.

A file is written under a hidden temporary name beside its target and linked to its name only once every byte is on
disk and only while Fathom is still connected, so a write that fails, is cut short, is refused or that Fathom gave up
on leaves nothing under the target's name; the temporary file is removed, and a ComfyUI that dies mid-write leaves only
it, which no scan catalogues.

`replace` alone puts bytes in place of a file, and only of a workflow saved in ComfyUI: a name ending in `.json`, in any case, in the workflows folder or a folder below it, so never a model file (FTH-332). It takes the workflow's path, the SHA-256 of the bytes Fathom read, and the new bytes as its body, held to `pack_trust.BODY_MAX` as every signed body but `write`'s is. The new bytes are written under a hidden name beside the workflow first. Then, on ComfyUI's event loop and with nothing awaited in between, the workflow is read again, the new file takes its owner and group, its mode and its modification time, to the nanosecond, and is renamed over it. ComfyUI saves, moves and deletes a workflow on that loop with nothing awaited either (`app/user_manager.py`), so nothing it does to one can fall between the look and the rename. This pack's own moves and deletes work on threads, so each of them that is in the workflows folder, or moves a folder holding it, and the look with the rename, holds one lock, `_CHANGING`, which is never waited for on the loop. A move or a delete of anything else, which may be a large model on a slow disk, holds nothing up. The owner and group are kept, both, else the group alone, else neither, as far as the system lets ComfyUI's user give them, so a workflow a person could open stays one they can. The time is kept because ComfyUI's frontend drops an unsaved edit older than the file. Where the new bytes are as many as the old, it is set a nanosecond apart, within the same millisecond, which is all the frontend compares: ComfyUI serves a workflow with an ETag made of its time and its size, by which a browser would else go on with the old bytes from its cache (FTH-344). A workflow that no longer holds the bytes Fathom read, or is no longer there, is refused with `CHANGED` and left as it is. The folder holding it is opened from the workflows folder down, never through a link, and again on the loop, where it must still be the same folder.

A ComfyUI that dies in a write leaves its hidden file. Those in the workflows folder are removed as the pack is loaded again, the pack's own alone and never through a link.

Nothing a route is sent is logged.
"""

import asyncio
import contextlib
import errno
import functools
import hashlib
import os
import re
import secrets
import stat
import threading

from aiohttp import web

from . import pack_trust
from .disk_routes import PREFIX, Refused, _dotted, _feed, _off_loop, _open_file, _under, directories, log, resolve, served_workflows

# Bytes taken from the request at a time while a file is written.
WRITE_CHUNK = 1024 * 1024
# The hidden name a file is written under until it is whole: a dot name, so no scan catalogues it.
TEMP_PREFIX = ".fathom-write-"
TEMP_NAME = re.compile(re.escape(TEMP_PREFIX) + "[0-9a-f]{16}")
NEW_FILE_MODE = 0o644
# A replacement's until it takes the workflow's own, so nobody reads there what the workflow keeps from them.
REPLACEMENT_MODE = 0o600
NEW_FOLDER_MODE = 0o755

SYMLINKED = "it is reached through a symlinked folder, which is never followed"
TAKEN = "something is already at the path, and this route never replaces a name"
CHANGED = "the workflow changed since Fathom read it, so it was left as it is"
DOTTED = 'it has a segment starting with ".", which is never written'
SHA256 = re.compile("[0-9a-f]{64}")
# What a link that cannot be made answers when the filesystem has no hard links, so the move falls back to a rename.
NO_LINKS = {errno.EPERM, errno.EXDEV, errno.EMLINK, errno.ENOSYS, getattr(errno, "ENOTSUP", errno.EPERM), getattr(errno, "EOPNOTSUPP", errno.EPERM)}

# Held by a move or a delete that `_meets_workflows`, which works on a thread, and by `replace` from its look at the workflow to its rename, so that neither comes in the middle of the other.
_CHANGING = threading.Lock()
# How long `replace` leaves ComfyUI's event loop to its other work before it tries for the lock again.
CHANGING_WAIT_SECONDS = 0.01
NANOSECONDS_IN_A_MILLISECOND = 1_000_000


class Partly(Exception):
    """A folder walk that failed after it had made the folder `first`."""

    def __init__(self, error, first):
        super().__init__(str(error))
        self.error = error
        self.first = first


def _plain(path):
    """Refuses a path that is not absolute and plain, as `resolve` does, before anything is looked at."""
    if not isinstance(path, str) or not path.startswith("/") or "\0" in path:
        raise Refused(422, "a path must be absolute")
    if path == "/" or any(part in ("", ".", "..") for part in path[1:].split("/")):
        raise Refused(422, 'a path may not have an empty, "." or ".." segment')


def _folder(pack_dir, folder):
    """A folder inside the ComfyUI's directories, reached through no link at all, the folder itself included."""
    try:
        here, _ = resolve(pack_dir, folder, follow_last=True)
    except Refused as refused:
        # Below the directory's real path only a link can lead out of it.
        if refused.code == "OUTSIDE":
            raise Refused(403, SYMLINKED) from None
        raise
    if os.path.islink(here):
        raise Refused(403, SYMLINKED)
    # Never the pack's own code, nor anything beside it, even under a directory that holds custom_nodes.
    if _under(os.path.realpath(here), os.path.realpath(os.path.dirname(pack_dir))) is not None:
        raise Refused(403, "it is inside the folder holding the node pack, which no route writes", "PACK")
    return here


def _entry(pack_dir, path):
    """The folder holding the entry at `path`, and the entry's name. The entry itself is never followed."""
    _plain(path)
    folder, name = path.rsplit("/", 1)
    here = _folder(pack_dir, folder or "/")
    if name.startswith("."):
        raise Refused(403, DOTTED)
    return here, name


def _open_folder(folder, parent_fd=None):
    """A handle on the folder, by its path or by its name in the folder `parent_fd` is a handle on, refused if it has become a link since it was checked."""
    try:
        return os.open(folder, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | os.O_NOFOLLOW, dir_fd=parent_fd)
    except OSError as error:
        if error.errno in (errno.ELOOP, errno.ENOTDIR):
            found = _lstat(parent_fd, folder)
            if found is not None and stat.S_ISLNK(found.st_mode):
                raise Refused(403, SYMLINKED) from None
        raise


def _lstat(folder_fd, name):
    try:
        return os.stat(name, dir_fd=folder_fd, follow_symlinks=False)
    except (FileNotFoundError, NotADirectoryError):
        return None


def _refuse_taken(folder_fd, name):
    if _lstat(folder_fd, name) is not None:
        raise Refused(409, TAKEN, "EXISTS")


def _mode(raw):
    if raw is None:
        return NEW_FILE_MODE
    try:
        mode = int(raw)
    except ValueError:
        raise Refused(422, "mode is a number of permission bits") from None
    if not 0 <= mode <= 0o777:
        raise Refused(422, "mode is a number of permission bits")
    return mode


def _meets_workflows(pack_dir, entries):
    """Whether an entry, by its folder's real path, is the workflows folder, lies below it, or holds it, as a folder that is moved may. Nothing else is ever a workflow `replace` puts bytes in place of."""
    workflows = served_workflows(pack_dir)
    if workflows is None:
        return False
    top = os.path.realpath(workflows)
    paths = [os.path.join(os.path.realpath(folder), name) for folder, name in entries]
    return any(_under(path, top) is not None or _under(top, path) is not None for path in paths)


def _changing(pack_dir, work, *entries):
    """Moves or deletes the entries, with the lock held where one of them meets the workflows folder. Run on a thread, never on ComfyUI's event loop."""
    with _CHANGING if _meets_workflows(pack_dir, entries) else contextlib.nullcontext():
        return work(*entries)


async def _body(request):
    try:
        body = await request.json()
    except ValueError:
        raise Refused(422, "the request is a JSON object") from None
    if not isinstance(body, dict):
        raise Refused(422, "the request is a JSON object")
    return body


def _count(body, key):
    value = body.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise Refused(422, f"{key} is a whole number")
    return value


class _Folders:
    """The folders holding a route's entries, each opened once, all closed after."""

    def __init__(self):
        self.fds = []

    def open(self, folder, parent_fd=None):
        fd = _open_folder(folder, parent_fd)
        self.fds.append(fd)
        return fd

    def open_if_there(self, folder):
        """The folder's handle, or None when it is not there, so what was in it is gone, as SFTP answers no such file."""
        try:
            return self.open(folder)
        except (FileNotFoundError, NotADirectoryError):
            return None

    def close(self):
        for fd in self.fds:
            os.close(fd)


# ---------- write ----------


def _make_temp(fd, mode):
    """A new file under a hidden name of its own in the folder: the name, and a handle to write it through."""
    temp = TEMP_PREFIX + secrets.token_hex(8)
    return temp, os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode, dir_fd=fd)


def _begin_write(folder, name, mode):
    folders = _Folders()
    try:
        fd = folders.open(folder)
        _refuse_taken(fd, name)
        temp, file_fd = _make_temp(fd, mode)
    except BaseException:
        folders.close()
        raise
    return folders, fd, temp, file_fd


def _write_all(file_fd, chunk):
    view = memoryview(chunk)
    while view:
        view = view[os.write(file_fd, view):]


def _finish_write(file_fd):
    try:
        os.fsync(file_fd)
    finally:
        os.close(file_fd)


def _give_name(fd, temp, name):
    """Links the whole file to its name, never over anything there, then drops the temporary name."""
    try:
        os.link(temp, name, src_dir_fd=fd, dst_dir_fd=fd, follow_symlinks=False)
    except FileExistsError:
        raise Refused(409, TAKEN, "EXISTS") from None
    except OSError as error:
        if error.errno not in NO_LINKS:
            raise
        # No hard links here: look, then rename, as Fathom's SFTP writer falls back.
        _refuse_taken(fd, name)
        os.rename(temp, name, src_dir_fd=fd, dst_dir_fd=fd)
        return
    try:
        os.unlink(temp, dir_fd=fd)
    except OSError:
        pass  # Placed: the temporary name is only untidy now.


def connected(request):
    """Whether the caller is still there to be answered, checked just before a file is given its name."""
    transport = request.transport
    return transport is not None and not transport.is_closing()


def _drop_temp(fd, temp):
    try:
        os.unlink(temp, dir_fd=fd)
    except OSError:
        pass


async def _write(request, pack_dir):
    """The request's body as a new file at `?path=`, streamed to disk a chunk at a time: `{"bytes": n}` once it has its name."""
    signed = pack_trust.signed_of(request)
    path = request.query.get("path")
    if path is None:
        raise Refused(422, "the path is asked for as ?path=")
    folder, name = _entry(pack_dir, path)
    mode = _mode(request.query.get("mode"))
    # Checked before a byte is written; a refusal is answered once the body shows it carries its signature (`pack_trust.guard`).
    folders, fd, temp, file_fd = await _off_loop(_begin_write, folder, name, mode)
    named = False
    try:
        total = 0
        try:
            async for chunk in signed.chunks(WRITE_CHUNK):
                await _off_loop(_write_all, file_fd, chunk)
                total += len(chunk)
        finally:
            await _off_loop(_finish_write, file_fd)
        # Every byte is on disk, under its hidden name: the signature must cover them before the file has a name.
        signed.verify()
        # The fsync of a large file on a slow disk may outlast Fathom's wait: a Fathom that gave up gets no file named.
        if not connected(request):
            raise Refused(499, "Fathom went before the file was whole on disk, so it was not given its name", "GONE")
        await _off_loop(_give_name, fd, temp, name)
        named = True
        return web.json_response({"bytes": total})
    finally:
        if not named:
            _drop_temp(fd, temp)
        folders.close()


# ---------- replace ----------


def _open_workflow(folders, pack_dir, path):
    """A handle on the folder holding the workflow at `path`, and the workflow's name. Opened from the workflows folder down, a folder at a time, so one that becomes a link at any moment is refused rather than followed."""
    folder, name = _entry(pack_dir, path)
    workflows = served_workflows(pack_dir)
    top = None if workflows is None else os.path.realpath(workflows)
    below = None if top is None else _under(folder, top)
    if below is None:
        raise Refused(403, "it is outside ComfyUI's workflows folder, and nothing else is ever replaced")
    # `resolve` looks for a dot name only below the first of its directories that holds the path, and that may be a model folder inside a dot folder of this one.
    if _dotted(below):
        raise Refused(403, DOTTED)
    if not name.lower().endswith(".json"):
        raise Refused(403, "it is not a workflow, whose name ends in .json, and nothing else is ever replaced")
    try:
        fd = folders.open(top)
        for part in below.split("/") if below else []:
            fd = folders.open(part, fd)
    except (FileNotFoundError, NotADirectoryError):
        raise Refused(409, CHANGED, "CHANGED") from None
    return fd, name


def _as_read(fd, name, sha256):
    """The stat of the workflow `name` in the folder, refused with `CHANGED` unless the bytes it holds now are the ones with this SHA-256."""
    try:
        file_fd = _open_file(name, fd)
    except FileNotFoundError:
        raise Refused(409, CHANGED, "CHANGED") from None
    except OSError as error:
        if error.errno == errno.ELOOP:
            raise Refused(403, "it is a symlink, which this route never follows") from None
        raise
    try:
        hasher = hashlib.sha256()
        while _feed(file_fd, (hasher,)):
            pass
        if hasher.hexdigest() != sha256:
            raise Refused(409, CHANGED, "CHANGED")
        return os.fstat(file_fd)
    finally:
        os.close(file_fd)


def _write_beside(pack_dir, path, sha256, data):
    """Writes the new bytes, whole and on disk, under a hidden name beside the workflow, and nothing where it is not as it was read."""
    folders = _Folders()
    try:
        fd, name = _open_workflow(folders, pack_dir, path)
        _as_read(fd, name, sha256)
        temp, file_fd = _make_temp(fd, REPLACEMENT_MODE)
        folders.fds.append(file_fd)
        try:
            _write_all(file_fd, data)
            os.fsync(file_fd)
        except BaseException:
            _drop_temp(fd, temp)
            raise
    except BaseException:
        folders.close()
        raise
    return folders, fd, temp, file_fd


def _keep_owner(file_fd, old):
    """Gives the new file the workflow's owner and group, else its group alone, else leaves it as it came, as far as the system allows it."""
    for owner in (old.st_uid, -1):
        try:
            return os.fchown(file_fd, owner, old.st_gid)
        except OSError:
            pass  # Only root may give a file to another user, or to a group ComfyUI's user is not in.


def _time_after(old, size):
    """The modification time, in nanoseconds, of `size` bytes put in place of a workflow whose stat was `old`: the same, or for as many bytes the next nanosecond of the same millisecond, its first after its last, so that ComfyUI serves them with another ETag (FTH-344)."""
    if size != old.st_size:
        return old.st_mtime_ns
    start = old.st_mtime_ns - old.st_mtime_ns % NANOSECONDS_IN_A_MILLISECOND
    return start + (old.st_mtime_ns - start + 1) % NANOSECONDS_IN_A_MILLISECOND


def _put_in_place(folders, pack_dir, path, sha256, fd, temp, file_fd):
    """Renames the new file over the workflow, with the workflow's owner, group, mode and time, only while the path still leads to that folder and the workflow there is as it was read. Run on ComfyUI's event loop with the lock held, so nothing of ComfyUI's or the pack's comes between."""
    now_fd, name = _open_workflow(folders, pack_dir, path)
    if not os.path.samestat(os.fstat(now_fd), os.fstat(fd)):
        raise Refused(409, CHANGED, "CHANGED")
    old = _as_read(fd, name, sha256)
    _keep_owner(file_fd, old)
    # After the owner, since a change of owner can clear bits of the mode.
    os.fchmod(file_fd, stat.S_IMODE(old.st_mode))
    os.utime(file_fd, ns=(old.st_atime_ns, _time_after(old, os.fstat(file_fd).st_size)))
    os.replace(temp, name, src_dir_fd=fd, dst_dir_fd=fd)


async def _replace(request, pack_dir):
    """Puts the request's body in place of the workflow at `?path=`, only while its bytes are the ones whose hex SHA-256 is `?sha256=`: `{"bytes": n}` once it is done, or `CHANGED`."""
    path, sha256 = request.query.get("path"), request.query.get("sha256")
    if path is None:
        raise Refused(422, "the path is asked for as ?path=")
    if sha256 is None or not SHA256.fullmatch(sha256):
        raise Refused(422, "the hex SHA-256 of the bytes that were read is asked for as ?sha256=")
    data = await request.read()
    folders, fd, temp, file_fd = await _off_loop(_write_beside, pack_dir, path, sha256, data)
    try:
        # Tried for again and again rather than waited for: a delete in the workflows folder may hold it for seconds on a slow disk, and ComfyUI's event loop must go on.
        while not _CHANGING.acquire(blocking=False):
            await asyncio.sleep(CHANGING_WAIT_SECONDS)
        # Nothing is awaited from here on: ComfyUI's own save of the workflow comes before all of it or after.
        try:
            if not connected(request):
                raise Refused(499, "Fathom went before the new file was whole on disk, so the workflow was left as it is", "GONE")
            _put_in_place(folders, pack_dir, path, sha256, fd, temp, file_fd)
        finally:
            _CHANGING.release()
    except BaseException:
        _drop_temp(fd, temp)
        raise
    finally:
        folders.close()
    return web.json_response({"bytes": len(data)})


def _clear_leftovers(pack_dir):
    """Removes each hidden file a ComfyUI that died in a write left in the workflows folder. Done as the pack is loaded, when no request can be writing one."""
    workflows = served_workflows(pack_dir)
    if workflows is None:
        return
    try:
        # `fwalk` goes through no link, and each folder is a handle, so none that becomes one is gone through either.
        for _, below, files, fd in os.fwalk(os.path.realpath(workflows)):
            below[:] = [name for name in below if not name.startswith(".")]
            for name in files:
                found = _lstat(fd, name) if TEMP_NAME.fullmatch(name) else None
                if found is not None and stat.S_ISREG(found.st_mode):
                    _drop_temp(fd, name)
    except FileNotFoundError:
        pass  # Nobody has saved a workflow yet.
    except OSError as error:
        log.warning("Fathom node pack: could not look for what an unfinished write left in %s (%s)", workflows, error.strerror)


# ---------- rename ----------


def _rename_file(source, target):
    (from_folder, from_name), (to_folder, to_name) = source, target
    folders = _Folders()
    try:
        from_fd = folders.open(from_folder)
        to_fd = folders.open(to_folder)
        _refuse_taken(to_fd, to_name)
        moving = os.stat(from_name, dir_fd=from_fd, follow_symlinks=False)
        if stat.S_ISDIR(moving.st_mode):
            raise Refused(422, "it is a folder, which moves as a folder")
        if not stat.S_ISLNK(moving.st_mode):
            try:
                os.link(from_name, to_name, src_dir_fd=from_fd, dst_dir_fd=to_fd, follow_symlinks=False)
            except FileExistsError:
                raise Refused(409, TAKEN, "EXISTS") from None
            except OSError as error:
                if error.errno not in NO_LINKS:
                    raise
            else:
                try:
                    os.unlink(from_name, dir_fd=from_fd)
                except OSError:
                    pass  # Moved: the old name is only untidy now, as over SFTP.
                return
        # A link moves as the link, and a filesystem with no hard links by rename, after a last look.
        _refuse_taken(to_fd, to_name)
        os.rename(from_name, to_name, src_dir_fd=from_fd, dst_dir_fd=to_fd)
    finally:
        folders.close()


def _rename_folder(source, target):
    (from_folder, from_name), (to_folder, to_name) = source, target
    folders = _Folders()
    try:
        from_fd = folders.open(from_folder)
        to_fd = folders.open(to_folder)
        _refuse_taken(to_fd, to_name)
        moving = os.stat(from_name, dir_fd=from_fd, follow_symlinks=False)
        if not stat.S_ISDIR(moving.st_mode):
            raise Refused(422, "it is not a folder")
        os.rename(from_name, to_name, src_dir_fd=from_fd, dst_dir_fd=to_fd)
    finally:
        folders.close()


async def _moved(request, pack_dir, move):
    body = await _body(request)
    source = _entry(pack_dir, body.get("from"))
    target = _entry(pack_dir, body.get("to"))
    await _off_loop(_changing, pack_dir, move, source, target)
    return web.json_response({})


async def _rename(request, pack_dir):
    """Moves the file or link `from` to `to`, a link as the link, refusing `EXISTS` when anything is at `to`."""
    return await _moved(request, pack_dir, _rename_file)


async def _rename_folder_route(request, pack_dir):
    """Moves the folder `from`, with everything in it, to `to`, refusing `EXISTS` when anything is at `to`."""
    return await _moved(request, pack_dir, _rename_folder)


# ---------- unlink, rmdir, unlink-placed ----------


def _unlink_entry(entry):
    folder, name = entry
    folders = _Folders()
    try:
        fd = folders.open_if_there(folder)
        if fd is None:
            return
        try:
            os.unlink(name, dir_fd=fd)
        except FileNotFoundError:
            pass  # Already gone, which is not a failure.
    finally:
        folders.close()


def _rmdir_entry(entry):
    folder, name = entry
    folders = _Folders()
    try:
        fd = folders.open_if_there(folder)
        if fd is None:
            return
        try:
            os.rmdir(name, dir_fd=fd)
        except OSError as error:
            # Missing or not empty is left, and is not a failure.
            if error.errno not in (errno.ENOENT, errno.ENOTEMPTY, errno.EEXIST):
                raise
    finally:
        folders.close()


def _found(info):
    kind = "file" if stat.S_ISREG(info.st_mode) else "other"
    return {"kind": kind, "size": info.st_size, "mtime": info.st_mtime_ns // 1_000_000_000}


def _unlink_placed(entry, size, mtime):
    folder, name = entry
    folders = _Folders()
    try:
        fd = folders.open_if_there(folder)
        info = None if fd is None else _lstat(fd, name)
        if info is None:
            return "gone"
        link = stat.S_ISLNK(info.st_mode)
        if link:
            try:
                info = os.stat(name, dir_fd=fd)
            except OSError:
                raise _NotPlaced({"link": True, "unreadable": True}) from None
        found = _found(info)
        if found["kind"] != "file" or found["size"] != size or found["mtime"] != mtime:
            raise _NotPlaced({**found, "link": link})
        try:
            os.unlink(name, dir_fd=fd)
        except FileNotFoundError:
            return "gone"
        return "link-deleted" if link else "deleted"
    finally:
        folders.close()


class _NotPlaced(Exception):
    def __init__(self, found):
        super().__init__("it is not the file catalogued there")
        self.found = found


async def _unlink(request, pack_dir):
    """Removes a file or link; one already gone, or in a folder that has gone, is not a failure."""
    body = await _body(request)
    await _off_loop(_changing, pack_dir, _unlink_entry, _entry(pack_dir, body.get("path")))
    return web.json_response({})


async def _rmdir(request, pack_dir):
    """Removes a folder only if it is empty; a missing or non-empty one, or one in a folder that has gone, is left, and is not a failure."""
    body = await _body(request)
    await _off_loop(_rmdir_entry, _entry(pack_dir, body.get("path")))
    return web.json_response({})


async def _unlink_placed_route(request, pack_dir):
    """Deletes the file at `path` only if it is still a regular file of `size` bytes and whole-second `mtime`, or a link to one, when only the link goes.

    Answers `{"done": "deleted" | "link-deleted" | "gone"}`, or `NOT_PLACED` with what was found, so Fathom can say how it differs.
    """
    body = await _body(request)
    entry = _entry(pack_dir, body.get("path"))
    size, mtime = _count(body, "size"), _count(body, "mtime")
    try:
        done = await _off_loop(_changing, pack_dir, functools.partial(_unlink_placed, size=size, mtime=mtime), entry)
    except _NotPlaced as not_placed:
        return web.json_response({"error": str(not_placed), "code": "NOT_PLACED", "found": not_placed.found}, status=409)
    return web.json_response({"done": done})


# ---------- mkdirs ----------


def _make_folders(pack_dir, here):
    top = next((real for real in (os.path.realpath(root) for root in directories(pack_dir)) if _under(here, real) is not None), None)
    if top is None:
        raise Refused(403, "it is outside the ComfyUI's directories")
    missing = []
    at = here
    while at != top and not os.path.lexists(at):
        missing.insert(0, at)
        at = os.path.dirname(at)
    info = os.lstat(at)
    if stat.S_ISLNK(info.st_mode):
        raise Refused(403, SYMLINKED)
    if not stat.S_ISDIR(info.st_mode):
        raise Refused(409, f"{at} is not a folder", "NOT_DIR")
    first = None
    for path in missing:
        try:
            os.mkdir(path, NEW_FOLDER_MODE)
            first = first or path
        except FileExistsError:
            # Made by someone else meanwhile: theirs, and fine, if it is a folder.
            if not stat.S_ISDIR(os.lstat(path).st_mode):
                raise Partly(Refused(409, f"{path} is not a folder", "NOT_DIR"), first) from None
        except OSError as error:
            raise Partly(error, first) from None
    return first


async def _mkdirs(request, pack_dir):
    """Makes the folder and any parents; one already there is fine. `{"first": path}` names the shallowest it made, or null."""
    body = await _body(request)
    path = body.get("path")
    _plain(path)
    return web.json_response({"first": await _off_loop(_make_folders, pack_dir, _folder(pack_dir, path))})


ROUTES = {
    "mkdirs": _mkdirs,
    "write": _write,
    "replace": _replace,
    "rename": _rename,
    "rename-folder": _rename_folder_route,
    "unlink": _unlink,
    "rmdir": _rmdir,
    "unlink-placed": _unlink_placed_route,
}


def _failed(error, extra=None):
    code = errno.errorcode.get(error.errno, "EIO")
    missing = error.errno in (errno.ENOENT, errno.ENOTDIR)
    body = {"error": "it could not be written", "code": code, **(extra or {})}
    return web.json_response(body, status=404 if missing else 500)


def _answer_failure(error):
    """A failure that is not a refusal, as JSON naming nothing sent: a folder walk cut short says the first folder it made."""
    if isinstance(error, Partly):
        first = {"first": error.first}
        if isinstance(error.error, Refused):
            return web.json_response({"error": error.error.sentence, "code": error.error.code, **first}, status=error.error.status)
        if isinstance(error.error, OSError):
            return _failed(error.error, first)
        return web.json_response({"error": "the pack could not answer", "code": "EIO", **first}, status=500)
    if isinstance(error, OSError):
        return _failed(error)
    return web.json_response({"error": "the pack could not answer", "code": "EIO"}, status=500)


def register(routes, pack_dir):
    """Adds every write route to ComfyUI's route table, each POST only and each behind the signature, `write`'s over the body it streams, once what a ComfyUI that died in a write left is cleared."""
    _clear_leftovers(pack_dir)
    for name, handler in ROUTES.items():
        routes.post(f"{PREFIX}/{name}")(pack_trust.guard(pack_dir, handler, _answer_failure, streamed=name == "write"))
