# Fathom node pack

Fathom's own ComfyUI nodes, in the Fathom category: Fathom fal, Fathom Replicate, Fathom CLIP image embed, Fathom CLIP text embed, and Fathom Load Image, Fathom Load Album and Fathom Save, which bring your Fathom images into a graph and send its results back, and Fathom Krea 2 Fill and Fathom Fill Join, which paint what is under a mask with Krea 2. The pack also adds routes under `/fathom/v2/`, each answering only a Fathom it trusts, that Fathom scans this ComfyUI's models through, writes its model files through, puts new bytes in place of a workflow saved here through (`replace`), and fetches a Download from CivitAI or Hugging Face straight onto this disk through (`fetch` and `fetch-commit`). The fetch routes need Python 3.11 or later and `blake3`; on an older Python the pack serves the rest and Fathom fetches each Download on its own machine.

This copy is pack 2ccb85bc9248b12a, published with Fathom v0.601.0. Its source lives in Fathom's repository at `extensions/comfyui/fathom_nodes`; change it there, not here.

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

## Pairing

The pack's routes answer only a request signed by a Fathom this pack trusts. To pair it with Fathom:

1. Install the pack as above and restart ComfyUI.
2. In Fathom, add this ComfyUI in Settings > Connections and choose Pair within 10 minutes of ComfyUI starting.

A pack that trusts no Fathom yet takes the first one to choose Pair in those 10 minutes, then closes its pairing window. To let a second Fathom use this ComfyUI, choose Copy key in that Fathom's Settings > Connections, then in a Fathom this pack already trusts open the ComfyUI, choose Add a Fathom and paste it there. Any Fathom the pack trusts can remove another with Remove.

Where every Fathom the pack trusted is gone, or another Fathom paired first, delete `~/.config/fathom-node-pack/authorized_keys` on this machine, restart ComfyUI and choose Pair within 10 minutes.

That file lists the Fathoms the pack trusts, and Fathom keeps it; nobody edits it by hand. It lies outside this folder, so installing, reinstalling or updating the pack keeps it. Where `XDG_CONFIG_HOME` is set it is `$XDG_CONFIG_HOME/fathom-node-pack/authorized_keys`; to keep it elsewhere, start ComfyUI with `FATHOM_PACK_KEYS_FILE` naming its path. While it lies in a folder ComfyUI can write, such as ComfyUI's own folder, its models, input, output or temp folders or its user folder, or others may change it or its folder, the pack serves nothing and its log and its refusals say so, with the fix: move it to `~/.config/fathom-node-pack/authorized_keys`, or run `chmod go-w` on it. The pack makes its own key beside it on its first start, readable by the user ComfyUI runs as alone. The pack needs the `cryptography` package in its requirements to serve anything signed.

## The directories

The routes reach only inside the model directories ComfyUI itself reports: its models directory, and every directory one of ComfyUI's own model folder types, such as `checkpoints` or `loras`, lists outside it, from `extra_model_paths.yaml` too. A folder type another custom node adds is never one, and no directory that is `/`, holds ComfyUI's folder, or reaches `custom_nodes`, this folder or ComfyUI's user, input, output or temp directory is either. Beside them they reach the workflows folder of ComfyUI's default user, and nothing else in the user directory. `replace` reaches that folder alone: it takes only a `.json` there, never through a link, replaces it only while it still holds the bytes Fathom read, and keeps its mode, its modification time and, where the system allows it, its owner and group. A `.fathom-roots.json` an earlier Fathom wrote here still wins.

## Replacing a pushed copy

An earlier Fathom pushed this pack to `custom_nodes/fathom_nodes` over SSH. ComfyUI-Manager cannot update that folder, and ComfyUI loads it beside this one. Delete `custom_nodes/fathom_nodes`, install this pack as above, restart ComfyUI and pair it with Fathom.

## Update

When Fathom says to update its node pack, choose Update for Fathom node pack in ComfyUI-Manager's Install Custom Nodes list, or run `git pull` in this folder, then restart ComfyUI. The authorised keys file lies outside this folder, so an update keeps the Fathoms the pack trusts. A `.fathom-roots.json` an earlier Fathom left is ignored by git, so it is never part of the pack ComfyUI-Manager downloads, and both a ComfyUI-Manager update and a git pull leave it in place.

## Keys and proxies

Each Fathom's source keys, named proxies and NordVPN credentials reach the pack in a Pack config that Fathom seals to this pack's own key and sends itself once paired, and again whenever they change. There is nothing to copy. The pack keeps one for each Fathom it trusts and never shows what it holds.

Fathom fal and Fathom Replicate take their keys from the Pack config the last Fathom to run held. Where it holds none, they read `FAL_KEY` and `REPLICATE_API_TOKEN` from ComfyUI's environment, then from `~/.config/fathom/comfyui-keys.env` for the user ComfyUI runs as, or the path in `FATHOM_KEYS_FILE`: `NAME=value` lines, mode 600. The nodes never write, print or log a key.

## Fathom's images in a graph

Fathom Load Image, Fathom Load Album and Fathom Save let any graph work on your Fathom images: load an image or an album, process it in ComfyUI however you like, and send the results back to Fathom, which keeps each one beside its source with a Run marked Started in ComfyUI.

1. Add Fathom Load Image and give it an image's id, or paste the link Copy link address gives in Fathom. Or add Fathom Load Album, choose one of your albums, and set `favourites_only` and `limit` (0 loads them all). It hands on each album image on its own, at its own size, so the nodes after it run once per image, and Fathom Save sends each result beside its own source.
2. Connect its `image` or `images` output through whatever the graph does, into Fathom Save's `images`, and its `source` output straight into Fathom Save's `source`.
3. Queue the prompt. Fathom Save sends each result back to the Fathom `source` came from, saving it into its source's stack (or making a new stack with its source), and says how many it sent.

Each node's `fathom` widget names the Fathom it reaches, by the label it paired with; it starts on the only one, else the last one to run here. The nodes reach Fathom on its tailnet listener, at the address and with the pack credential its Pack config carries, so there is nothing to enter. They send that credential over plain http only to a tailnet host, an address in 100.64.0.0/10 or a name ending `.ts.net`, and over https otherwise. Where a node stops, it says why in one sentence: a Fathom with no tailnet listener cannot be reached from this ComfyUI, and a refused credential means pairing this ComfyUI again, or taking its new key in Fathom's Settings > Connections.

## Filling a mask with Krea 2

Fathom Krea 2 Fill and Fathom Fill Join paint what is under a mask, or the new area round a picture made larger. They need the AnyPaint LoRA, `krea2_anypaint_rank32.safetensors` from https://huggingface.co/rzem-ai/krea2-anypaint, in any folder under `loras`. Fathom's Compose uses them for a Mask and for Extend on Krea 2 once both are here.

1. Give Fathom Krea 2 Fill the Krea 2 model, its text encoder and VAE, the picture, the mask, white where it is painted anew, and a prompt that describes the whole finished picture. Turn `around_mask` off for a picture made larger.
2. Connect its `model`, `positive` and `latent` to a KSampler, and `positive` through a ConditioningZeroOut to the KSampler's `negative`.
3. Decode the result, and connect it and `fill` to Fathom Fill Join, which gives the picture at its own size.

## Licence

GPL-3.0. The full text is in `LICENSE`. `krea2_fill.py` is adapted from three projects under the MIT License, whose notices it carries.
