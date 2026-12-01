# Fathom node pack

Fathom's own ComfyUI nodes, in the Fathom category: Fathom fal, Fathom Replicate, Fathom CLIP image embed, Fathom CLIP text embed and Fathom animatic. The pack also adds routes under `/fathom/v1/` that Fathom scans this ComfyUI's models through, writes its model files through, and fetches a Download from CivitAI or Hugging Face straight onto this disk through (`fetch` and `fetch-commit`). The fetch routes need Python 3.11 or later and `blake3`; on an older Python the pack serves the rest and Fathom fetches each Download on its own machine.

This copy is pack d724d496dcc26a76, published with Fathom v0.299.0. Its source lives in Fathom's repository at `extensions/comfyui/fathom_nodes`; change it there, not here.

## Install

In ComfyUI-Manager, open the Install Custom Nodes list, find Fathom node pack and choose Install, then restart ComfyUI. ComfyUI-Manager installs it from the Comfy Registry into `custom_nodes/fathom-node-pack` with its requirements.

On a ComfyUI that listens beyond 127.0.0.1, this pack's install expects `security_level = normal` and `network_mode = personal_cloud` in `[default]` of ComfyUI-Manager's `config.ini`, then a restart of ComfyUI.

While the Registry holds this pack's versions as Flagged, ComfyUI-Manager 4.4.3 installs one on such a ComfyUI only with `fathom-node-pack` on a line of `<USER_DIRECTORY>/__manager/nodepack-whitelist.list`, or with `allow_flagged_nodepack_install = true` in `[default]` of `config.ini`. `network_mode = personal_cloud` alone does not allow it. Add the whitelist line first: it allows this pack alone, and Manager reads the file on every install check, so no restart is needed. `<USER_DIRECTORY>` is `<ComfyUI>/user` unless ComfyUI starts with `--user-directory`. The setting allows every Flagged pack, so set it only on a ComfyUI that your own network alone can reach, and restart ComfyUI after saving `config.ini`. When Manager refuses, ComfyUI's UI says only that the current security configuration does not allow the action; the terminal ComfyUI runs in gives the reason.

Or clone it into ComfyUI's `custom_nodes` and install its requirements in ComfyUI's Python:

```sh
cd custom_nodes
git clone https://github.com/rzem-ai/fathom-node-pack
pip install -r fathom-node-pack/requirements.txt
```

Then restart ComfyUI. It loads custom nodes only at start.

## The token

The pack's routes answer only a request carrying this ComfyUI's pack token. In Fathom, open the ComfyUI in Settings > Connections and choose Make token. Fathom shows it once. Save it, on its own line, as `~/.config/fathom-node-pack/token` for the user ComfyUI runs as, in a folder and a file readable by that user alone:

```sh
mkdir -p -m 700 ~/.config/fathom-node-pack
chmod 600 ~/.config/fathom-node-pack/token
```

The file lies outside this folder, so installing, reinstalling or updating the pack keeps it. Where `XDG_CONFIG_HOME` is set, the file is `$XDG_CONFIG_HOME/fathom-node-pack/token`; to keep it elsewhere, start ComfyUI with `FATHOM_PACK_TOKEN_FILE` naming its path. The pack never reads it from a folder ComfyUI can write, such as ComfyUI's own folder, its models, input, output or temp folders or its user folder, which holds ComfyUI's settings. While the file is there but others may read or change it, the pack serves nothing and its log and its refusals say so. A `.fathom-token` an older pack kept in this folder is moved there when ComfyUI starts, unless the file already holds a token, which then wins, the log saying the folder's file was ignored.

Making a new token in Fathom replaces the old one, so replace the file too. When more than one Fathom uses this ComfyUI, they share the one token: make it in one, keep it, and in each other Fathom choose Enter a token on the same ComfyUI and paste it there, rather than making another, which would replace the file the first one needs. The pack reads it on every request, so no restart is needed. Without it the routes serve nothing: Fathom scans and writes over SFTP and fetches each Download on its own machine.

## The directories

The routes reach only inside the model directories ComfyUI itself reports: its models directory, and every directory one of ComfyUI's own model folder types, such as `checkpoints` or `loras`, lists outside it, from `extra_model_paths.yaml` too. A folder type another custom node adds is never one, and no directory that is `/`, holds ComfyUI's folder, or reaches `custom_nodes`, this folder or ComfyUI's user, input, output or temp directory is either. A `.fathom-roots.json` an earlier Fathom wrote here still wins.

## Replacing a pushed copy

An earlier Fathom pushed this pack to `custom_nodes/fathom_nodes` over SSH. ComfyUI-Manager cannot update that folder, and ComfyUI loads it beside this one. Delete `custom_nodes/fathom_nodes`, install this pack as above, move its `.fathom-token` to `~/.config/fathom-node-pack/token` or make a new token in Fathom, then restart ComfyUI.

## Update

When Fathom says to update its node pack, choose Update for Fathom node pack in ComfyUI-Manager's Install Custom Nodes list, or run `git pull` in this folder, then restart ComfyUI. The token file lies outside this folder, so an update keeps it. `.fathom-roots.json` and a `.fathom-token` an older pack left are ignored by git, so they are never part of the pack ComfyUI-Manager downloads, and both a ComfyUI-Manager update and a git pull leave them in place.

## Keys and proxies

Each ComfyUI's source keys, named proxies and NordVPN credentials come from a config Fathom seals for it. In Fathom, open the ComfyUI's Pack config tab and copy the config. Then open this ComfyUI in a browser, go to Settings, then Fathom, then Pack config, and choose Paste, or click in the field and paste with Cmd-V or Ctrl-V where the browser won't let ComfyUI read the clipboard. The line under the field names the ComfyUI the config is for and the start of its fingerprint, or says the text isn't a Fathom Pack config; Clear empties it after asking. Close the settings when it's done. ComfyUI saves it in its own settings file and the pack reads it from there, so no restart is needed. Every secret in it is encrypted under a key only Fathom holds, which Fathom sends with each call. Paste it again whenever Fathom says the ComfyUI's config is out of date.

Fathom fal and Fathom Replicate take their keys from that config first, once Fathom has sent its key. Where the config holds none, they read `FAL_KEY` and `REPLICATE_API_TOKEN` from ComfyUI's environment, then from `~/.config/fathom/comfyui-keys.env` for the user ComfyUI runs as, or the path in `FATHOM_KEYS_FILE`: `NAME=value` lines, mode 600. The nodes never write, print or log a key.

## Licence

GPL-3.0. The full text is in `LICENSE`.
