"""Fathom Krea 2 Fill and Fathom Fill Join (FTH-457): what is under a mask painted anew by Krea 2 with the AnyPaint LoRA, as LC Krea2 AnyPaint paints it.

Fathom Krea 2 Fill makes everything ComfyUI's KSampler needs, and Fathom Fill Join lays what it makes over the picture:

- the window, the whole picture or the part round the mask, is scaled to the area the LoRA is run at;
- the reference is the window with what is to be painted in one colour of the kept picture's own, small, shown to the text encoder and to
  the model. The model sees it at timestep 0, spread over the whole of the window, its tokens seeing only each other, as the LoRA was trained;
- the sampler paints the mask and a border round it, and puts the rest back after every step;
- the join pastes the painted area back with a soft edge inside that border, its colour shifted to meet the picture's, and leaves every other
  pixel the picture's own.

torch, scipy, einops and `comfy` come with ComfyUI and are imported only when a node runs, so the pack loads where one is missing.
"""

# Adapted from three projects under the MIT License: LC Krea2 AnyPaint of ComfyUI_LC_MaskMaker_nodes, the reference forward of
# alexw5702-afk/krea2-anypaint, and ostris's ComfyUI-Krea2-Ostris-Edit, which that one is adapted from.
#
# MIT License
#
# Copyright (c) 2026 lonecatone23
# Copyright (c) 2026 RealRebelAI
# Copyright (c) 2026 Ostris, LLC
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import math

from .clip_embed import filenames, full_path

LORA_FOLDER = "loras"
LORA_FILE_START = "krea2_anypaint"
LORA_STRENGTH = 1.0
# The side of the square whose area a window is redrawn at, and the step of each of its sides, in pixels.
WORKING_SIDE = 1280
WORKING_STEP = 32
# How much longer than the mask's own box a window round it is, each way, and the least it is.
WINDOW_MARGIN = 256
WINDOW_LEAST = 1280
# The border round the painted area that is redrawn with it, in the pixels of the redraw.
BORDER = 32
# How far from the painted area, in borders, the join's soft edge reaches.
EDGE_REACH = 1.25
# The longest side of the reference, and the step of its sides: Krea 2 has a token for every 16 pixels, two of its latent's each way.
REFERENCE_SIDE = 384
TOKEN = 16
TOKEN_LATENTS = 2
# The most the join shifts a colour by, of 1.
SEAM_MOST = 0.08
# A weight that sums to fewer pixels than this says too little of how far the colours are out.
SEAM_LEAST_PIXELS = 50.0
# Past this many pixels a blur is three box means, which cost the same however wide.
WIDEST_GAUSSIAN = 24.0

REFERENCE_TOKENS = "Picture 1: <|vision_start|><|image_pad|><|vision_end|>"
# The prompt where there is none: with no words at all the model makes up titles and people.
FILL_PROMPT = (
    "The same picture, extended: the scene continues past the edges with the same subject matter, style, colors and lighting. "
    "Plain natural continuation, nothing new added."
)


# ---------- where a picture is redrawn, and at what size ----------


def _span(start, end, side):
    """One side of the window round a box from `start` to `end`, in a picture `side` long."""
    length = min(side, max(WINDOW_LEAST, end - start + WINDOW_MARGIN))
    at = min(max((start + end - length) // 2, 0), side - length)
    return at, at + length


def window(box, width, height):
    """The part of a picture redrawn round a mask's box, as (x1, y1, x2, y2): centred on the box, and moved inside the picture."""
    x1, y1, x2, y2 = box
    left, right = _span(x1, x2, width)
    top, bottom = _span(y1, y2, height)
    return left, top, right, bottom


def working_size(width, height):
    """The size a window is redrawn at, in its own shape as near as whole steps allow."""
    scale = math.sqrt(WORKING_SIDE * WORKING_SIDE / (width * height))
    return tuple(max(WORKING_STEP, round(side * scale / WORKING_STEP) * WORKING_STEP) for side in (width, height))


# ---------- the sums, on a picture [1, height, width, 3] and a mask [height, width] ----------


def _resized(image, width, height):
    import comfy.utils

    return comfy.utils.common_upscale(image.movedim(-1, 1), width, height, "lanczos", "disabled").movedim(1, -1).clamp(0, 1)


def _painted(mask, width, height):
    """Where a mask paints, as true or false: where it is over half white, once it lies over the whole picture."""
    import torch

    one = (mask if mask.ndim == 3 else mask[None])[:1].float().cpu()
    if one.shape[-2:] != (height, width):
        one = torch.nn.functional.interpolate(one[:, None], size=(height, width), mode="nearest")[:, 0]
    return one[0] > 0.5


def _box_of(painted):
    import torch

    down, across = torch.where(painted)
    return int(across.min()), int(down.min()), int(across.max()) + 1, int(down.max()) + 1


def _reference(image, painted):
    """The picture the model is shown: small, with what is to be painted in the median colour of the rest, since it paints back what it sees there."""
    import torch

    shown = image.clone()
    kept = image[0][~painted]
    shown[0][painted] = kept.median(dim=0).values if len(kept) else torch.full((3,), 0.5)
    height, width = image.shape[1:3]
    scale = min(1.0, REFERENCE_SIDE / max(height, width))
    across, down = (max(TOKEN, round(side * scale) // TOKEN * TOKEN) for side in (width, height))
    return _resized(shown, across, down)


def _sampled(painted, height, width):
    """The mask the sampler takes, [1, height, width] of the latent: 1 in every token that the painted area or its border touches, and 0 elsewhere."""
    import torch
    import torch.nn.functional as F

    grown = painted[None, None].float()
    # Grown by rows and then by columns, which comes to the same square as both at once in far less time.
    grown = F.max_pool2d(grown, (1, 2 * BORDER + 1), stride=1, padding=(0, BORDER))
    grown = F.max_pool2d(grown, (2 * BORDER + 1, 1), stride=1, padding=(BORDER, 0))
    latents = F.interpolate(grown, size=(height, width), mode="nearest")
    tokens = F.max_pool2d(latents, TOKEN_LATENTS)
    sampled = torch.ones(1, height, width)
    tokens = tokens.repeat_interleave(TOKEN_LATENTS, 2).repeat_interleave(TOKEN_LATENTS, 3)[:, 0]
    sampled[:, : tokens.shape[1], : tokens.shape[2]] = tokens
    return sampled


def _window_sum(values, dim, reach):
    import torch

    length = values.shape[dim]
    summed = torch.cumsum(values, dim)
    summed = torch.cat([torch.zeros_like(summed.narrow(dim, 0, 1)), summed], dim)
    at = torch.arange(length, device=values.device)
    return summed.index_select(dim, (at + reach + 1).clamp(max=length)) - summed.index_select(dim, (at - reach).clamp(min=0))


def _box_mean(values, reach):
    """The mean of the square round each value, less whatever of it is past the edges."""
    import torch

    def total(one):
        return _window_sum(_window_sum(one, 2, reach), 3, reach)

    return total(values) / total(torch.ones_like(values[:1, :1]))


def _blurred(values, sigma):
    """A Gaussian blur of [batch, 1, height, width]."""
    import torch
    import torch.nn.functional as F

    if sigma > WIDEST_GAUSSIAN:
        reach = max(1, round((math.sqrt(4.0 * sigma * sigma + 1.0) - 1.0) / 2.0))
        for _ in range(3):
            values = _box_mean(values, reach)
        return values
    reach = max(1, math.ceil(sigma * 3.0))
    at = torch.arange(-reach, reach + 1, device=values.device, dtype=values.dtype)
    weights = torch.exp(-(at * at) / (2.0 * sigma * sigma))
    weights = weights / weights.sum()
    values = F.conv2d(F.pad(values, (reach, reach, 0, 0), mode="replicate"), weights.view(1, 1, 1, -1))
    return F.conv2d(F.pad(values, (0, 0, reach, reach), mode="replicate"), weights.view(1, 1, -1, 1))


def _edges(painted, border):
    """How much of the redraw is laid over each pixel, and how much of each was redrawn, for a border this many of the picture's own pixels wide."""
    import torch
    from scipy.ndimage import distance_transform_edt

    away = torch.from_numpy(distance_transform_edt(~painted.numpy())).float()

    def grown(reach):
        return (reach - away + 1.0).clamp(0.0, 1.0)

    soft = _blurred(grown(border * 0.5)[None, None], border * 0.25)[0, 0].clamp(0, 1)
    # The blur leaves a trace past where it should end, enough to move a pixel by one level.
    soft = torch.where(away > EDGE_REACH * border, torch.zeros_like(soft), soft)
    return torch.maximum(soft, painted.float()), grown(border)


def _colour_met(redraw, image, laid, redrawn):
    """The redraw with its colours shifted to meet the picture's. What was redrawn and is not laid over the picture shows how far they are out there, and that is spread smoothly over the rest."""
    import torch
    import torch.nn.functional as F

    weight = (redrawn * (1.0 - laid)).clamp(0, 1)
    if float(weight.sum()) < SEAM_LEAST_PIXELS:
        return redraw
    height, width = weight.shape
    out_by = (image - redraw)[0].permute(2, 0, 1) * weight[None]
    # Worked out small, since it is smooth.
    step = max(1, min(height, width) // 64)
    size = (max(1, height // step), max(1, width // step))
    weights, outs = (F.interpolate(one[None], size=size, mode="area")[0][:, None] for one in (weight[None], out_by))
    sigma = max(2.0, max(size) / 6.0)
    spread, under = _blurred(outs, sigma)[:, 0], _blurred(weights, sigma)[:, 0]
    overall = out_by.sum((1, 2)) / weight.sum()
    shift = torch.where(under > 1e-3, spread / under.clamp(min=1e-3), overall.view(3, 1, 1))
    shift = F.interpolate(shift[None], size=(height, width), mode="bilinear", align_corners=False)[0].clamp(-SEAM_MOST, SEAM_MOST)
    return (redraw + shift.permute(1, 2, 0)[None]).clamp(0, 1)


# ---------- the model ----------


def _filling_forward():
    """Krea 2's forward with its reference as the LoRA was trained to have it. It is a wrapper of this model's own, so it holds where another node pack has replaced ComfyUI's forward."""
    import comfy.ldm.common_dit
    import comfy.utils
    import torch
    from comfy.ldm.flux.layers import timestep_embedding
    from comfy.ldm.flux.math import apply_rope
    from comfy.ldm.modules.attention import optimized_attention_masked
    from einops import rearrange

    def patches(latent, side):
        return rearrange(latent, "b c (h ph) (w pw) -> b (h w) (c ph pw)", ph=side, pw=side)

    def reference_tokens(dit, references, batch, like, height, width):
        """Each reference's tokens and their places: a frame of its own, spread evenly over the whole of the picture's grid."""
        side = dit.patch
        tokens, places = [], []
        for frame, latent in enumerate(references, 1):
            if latent.ndim == 5:
                count, channels, frames, high, wide = latent.shape
                latent = latent.reshape(count * frames, channels, high, wide)
            latent = comfy.ldm.common_dit.pad_to_patch_size(latent.to(like.device, like.dtype), (side, side))
            latent = comfy.utils.repeat_to_batch_size(latent, batch)
            down, across = latent.shape[-2] // side, latent.shape[-1] // side
            tokens.append(patches(latent, side))
            place = torch.zeros(down, across, 3, device=like.device)
            place[..., 0] = float(frame)
            place[..., 1] = ((torch.arange(down, device=like.device) + 0.5) * (height / down) - 0.5)[:, None]
            place[..., 2] = ((torch.arange(across, device=like.device) + 0.5) * (width / across) - 0.5)[None, :]
            places.append(place.reshape(1, down * across, 3).repeat(batch, 1, 1))
        return torch.cat(tokens, 1), torch.cat(places, 1)

    def attention(attn, x, freqs, options, beside=None):
        """Krea 2's attention, with the reference's keys and values beside its own where they are given; and its own, before those."""
        q, k, v, gate = attn.wq(x), attn.wk(x), attn.wv(x), attn.gate(x)
        q = rearrange(q, "B L (H D) -> B H L D", H=attn.heads)
        k = rearrange(k, "B L (H D) -> B H L D", H=attn.kvheads)
        v = rearrange(v, "B L (H D) -> B H L D", H=attn.kvheads)
        q, k = attn.qknorm(q, k)
        q, k = apply_rope(q, k, freqs)
        own = (k, v)
        if beside is not None:
            k = torch.cat((k, beside[0].to(k.dtype)), 2)
            v = torch.cat((v, beside[1].to(v.dtype)), 2)
        if attn.kvheads != attn.heads:
            times = attn.heads // attn.kvheads
            k, v = k.repeat_interleave(times, 1), v.repeat_interleave(times, 1)
        out = optimized_attention_masked(q, k, v, attn.heads, mask=None, skip_reshape=True, transformer_options=options)
        return attn.wo(out * torch.sigmoid(gate)), own

    def through(block, x, vec, freqs, options, beside=None):
        """One block, and its keys and values."""
        prescale, preshift, pregate, postscale, postshift, postgate = block.mod(vec)
        attended, own = attention(block.attn, (1 + prescale) * block.prenorm(x) + preshift, freqs, options, beside)
        x = x + pregate * attended
        return x + postgate * block.mlp((1 + postscale) * block.postnorm(x) + postshift), own

    def reference_keys(dit, references, timesteps, batch, like, height, width, options):
        """The references alone through every block, at timestep 0, for the keys and values of each."""
        tokens, places = reference_tokens(dit, references, batch, like, height, width)
        x = dit.first(tokens)
        vec = dit.tproj(dit.tmlp(timestep_embedding(torch.zeros_like(timesteps), dit.tdim).unsqueeze(1).to(x.dtype)))
        freqs = dit.pe_embedder(places)
        keys = []
        for block in dit.blocks:
            x, own = through(block, x, vec, freqs, options)
            keys.append(own)
        return keys

    def forward(executor, x, timesteps, context, attention_mask=None, ref_latents=None, transformer_options=None, **kwargs):
        options = {} if transformer_options is None else transformer_options
        if not ref_latents:
            return executor(x, timesteps, context, attention_mask, ref_latents, options, **kwargs)
        dit = executor.class_obj
        shape = x.shape
        if x.ndim == 5:
            x = x.reshape(shape[0] * shape[2], shape[1], *shape[3:])
        batch, side = x.shape[0], dit.patch
        x = comfy.ldm.common_dit.pad_to_patch_size(x, (side, side))
        height, width = x.shape[-2] // side, x.shape[-1] // side
        keys = reference_keys(dit, ref_latents, timesteps, batch, x, height, width, options)
        words = dit.txtmlp(dit.txtfusion(dit._unpack_context(context), mask=None, transformer_options=options))
        image = dit.first(patches(x, side))
        time = dit.tmlp(timestep_embedding(timesteps, dit.tdim).unsqueeze(1).to(image.dtype))
        vec = dit.tproj(time)
        first, tokens = words.shape[1], image.shape[1]
        place = torch.zeros(height, width, 3, device=x.device)
        place[..., 1] = torch.arange(height, device=x.device)[:, None]
        place[..., 2] = torch.arange(width, device=x.device)[None, :]
        places = torch.cat((torch.zeros(batch, first, 3, device=x.device), place.reshape(1, tokens, 3).repeat(batch, 1, 1)), 1)
        freqs = dit.pe_embedder(places)
        both = torch.cat((words, image), 1)
        for block, beside in zip(dit.blocks, keys):
            both, _ = through(block, both, vec, freqs, options, beside)
        out = dit.last(both, time)[:, first : first + tokens]
        out = rearrange(out, "b (h w) (c ph pw) -> b c (h ph) (w pw)", h=height, w=width, ph=side, pw=side, c=dit.channels)
        out = out[:, :, : shape[-2], : shape[-1]]
        return out.reshape(shape[0], shape[2], dit.channels, *shape[3:]).movedim(1, 2) if len(shape) == 5 else out

    return forward


def _conditioning(clip, vae, prompt, reference):
    import node_helpers
    from comfy.text_encoders.krea2 import KREA2_TEMPLATE

    tokens = clip.tokenize(REFERENCE_TOKENS + prompt, images=[reference], llama_template=KREA2_TEMPLATE)
    conditioning = clip.encode_from_tokens_scheduled(tokens)
    conditioning = node_helpers.conditioning_set_values(conditioning, {"reference_latents": [vae.encode(reference)]}, append=True)
    return node_helpers.conditioning_set_values(conditioning, {"reference_latents_method": "index_timestep_zero"})


# ---------- the nodes ----------


def _lora_choice():
    """ComfyUI's LoRAs, starting on the first AnyPaint one."""
    files = filenames(LORA_FOLDER)
    chosen = next((file for file in files if file.replace("\\", "/").rpartition("/")[2].lower().startswith(LORA_FILE_START)), None)
    told = {"tooltip": "The AnyPaint LoRA for Krea 2, krea2_anypaint_rank32.safetensors. It is used at strength 1, for this fill alone."}
    return (files, told if chosen is None else {"default": chosen, **told})


class FathomKrea2Fill:
    CATEGORY = "Fathom"
    RETURN_TYPES = ("MODEL", "CONDITIONING", "LATENT", "FATHOM_FILL")
    RETURN_NAMES = ("model", "positive", "latent", "fill")
    FUNCTION = "prepare"

    def __init__(self):
        # The LoRA by its path, kept as ComfyUI's own LoRA loaders keep theirs: for as long as ComfyUI keeps this node.
        self.loaded_lora = None

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "Krea 2, with any LoRAs of your own already on it."}),
                "clip": ("CLIP", {"tooltip": "Krea 2's text encoder, Qwen3-VL 4B, loaded with the type krea2."}),
                "vae": ("VAE",),
                "image": ("IMAGE", {"tooltip": "The picture. Of a batch, the first is used."}),
                "mask": ("MASK", {"tooltip": "White where the picture is painted anew."}),
                "prompt": ("STRING", {"default": "", "multiline": True, "tooltip": "The whole finished picture, not the change alone. Left empty, the picture is continued as it is."}),
                "lora": _lora_choice(),
                "around_mask": ("BOOLEAN", {"default": True, "tooltip": "On, the part of the picture round the mask is redrawn, in the picture's own detail. Off, the whole picture is, as for one made larger."}),
            }
        }

    def _with_lora(self, model, lora):
        import comfy.sd
        import comfy.utils

        path = full_path(LORA_FOLDER, lora)
        if self.loaded_lora is None or self.loaded_lora[0] != path:
            self.loaded_lora = None
            self.loaded_lora = (path, comfy.utils.load_torch_file(path, safe_load=True))
        return comfy.sd.load_lora_for_models(model, None, self.loaded_lora[1], LORA_STRENGTH, 0.0)[0]

    def prepare(self, model, clip, vae, image, mask, prompt, lora, around_mask):
        import comfy.patcher_extension
        import torch

        original = image[:1].float().cpu()
        height, width = original.shape[1:3]
        painted = _painted(mask, width, height)
        part = window(_box_of(painted), width, height) if around_mask and painted.any() else (0, 0, width, height)
        x1, y1, x2, y2 = part
        across, down = working_size(x2 - x1, y2 - y1)
        scaled = _resized(original[:, y1:y2, x1:x2, :3], across, down)
        to_paint = torch.nn.functional.interpolate(painted[None, None, y1:y2, x1:x2].float(), size=(down, across), mode="nearest")[0, 0] > 0.5

        filling = self._with_lora(model, lora).clone()
        filling.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, "fathom_krea2_fill", _filling_forward())
        positive = _conditioning(clip, vae, prompt.strip() or FILL_PROMPT, _reference(scaled, to_paint))
        samples = vae.encode(scaled)
        latent = {"samples": samples, "noise_mask": _sampled(to_paint, *samples.shape[-2:])}
        return (filling, positive, latent, {"original": original, "painted": painted, "window": part, "size": (across, down)})


class FathomFillJoin:
    CATEGORY = "Fathom"
    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "join"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "fill": ("FATHOM_FILL", {"tooltip": "What Fathom Krea 2 Fill gives beside the latent."}),
                "image": ("IMAGE", {"tooltip": "The sampled latent, decoded."}),
            }
        }

    def join(self, fill, image):
        original = fill["original"]
        x1, y1, x2, y2 = fill["window"]
        painted = fill["painted"][y1:y2, x1:x2]
        if not painted.any():
            return (original,)
        part = original[:, y1:y2, x1:x2, :3]
        redraw = _resized(image[:1, ..., :3].float().cpu(), x2 - x1, y2 - y1)
        laid, redrawn = _edges(painted, max(1.0, BORDER * (x2 - x1) / fill["size"][0]))
        redraw = _colour_met(redraw, part, laid, redrawn)
        over = laid[None, ..., None]
        out = original.clone()
        out[:, y1:y2, x1:x2, :3] = part * (1.0 - over) + redraw * over
        return (out,)
