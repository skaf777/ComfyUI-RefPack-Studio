# ComfyUI-RefPack-Studio

**MiniMax H3 Reference to Video AutoCache** replaces the native conditioning node and caches individual visual VAE encodes on disk. **RefPack Builder** remains available as an optional standalone package tool. Both need a compatible ComfyUI version containing `comfy_extras.nodes_minimax_h3`, PyTorch and safetensors. No BExplains extension is required.

## Installation

Clone this repository into ComfyUI's `custom_nodes` directory, then restart ComfyUI:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/skaf777/ComfyUI-RefPack-Studio.git
```

A compatible ComfyUI installation and MiniMax H3 video VAE are required. No extra Python dependencies are required beyond those provided by ComfyUI.

## RefPack Prompt

Add **RefPack Studio → RefPack Prompt** and connect its `prompt` output to a STRING input. **Загрузить из буфера** replaces the text with the current clipboard contents. The node shows the SceneForge take ID, duration, and present characters with their Picture tags. For a `SPEAKER` and `DIALOGUE` pair in the take prompt, it displays the speaker and the first two words. Hover over the preview for the full line. The workflow stores and outputs the complete prompt, including the packet JSON.

The panel shows which take is loaded, who speaks in it, its status and recorded launches in SceneForge (red: marked as rendered or a recorded launch finished; amber: rendering), and the take that **Следующий дубль** will load. It refreshes every 10 seconds. A custom text is marked as such, and its launches are not recorded.

**Следующий дубль** loads the next take from a local SceneForge server (`http://127.0.0.1:8765`, or `SCENEFORGE_URL`), starting from the row marked «Начать отсюда» there. SceneForge generates the take prompt first when it is missing. **Генерация** is the ordinary Run. Every accepted launch, from this button or from Run, is reported to SceneForge with its result. Nothing is queued automatically.

If SceneForge runs on another computer in the home network, press **Адрес Кузни**, then **Найти**, or type its address (`192.168.1.10`) and save. First enable this computer in SceneForge under Настройки → КОМПЬЮТЕРЫ. The address is stored in `forge_address.txt` in this folder and takes priority over `SCENEFORGE_URL`. An empty address restores the default. Several computers share one queue and never get the same take.

If the browser blocks clipboard access, the button focuses a paste field. Press **Ctrl+V** or choose **Paste** there to replace the entire prompt.

## AutoCache

Restart ComfyUI, replace the native MiniMax H3 Reference to Video node with the AutoCache node, and reconnect the same inputs and outputs. `Auto Cache` defaults to ON. The Cache Status panel maps connected sockets to the native Picture/Video ordinals and reports HIT, UPDATED or BYPASS. `Clear Cache` removes only this extension's automatic cache files and invalidates the node's ComfyUI graph cache. OFF delegates the same native algorithm without reading or writing the disk cache. ComfyUI may reuse the entire node output when its inputs are unchanged, such as when only a downstream seed changes.

The native node still prepares every input, processes audio, sends the original prompt to the tokenizer and runs Qwen. The adapter intercepts only visual VAE calls. Each cache key fingerprints the prepared pixels, reference type, native code and VAE weights and settings; the saved file contains the exact latent and Qwen vision frames. Video is cached after native duration trimming; changing duration only invalidates a video if the prepared frames change. Pictures are keyed by actual prepared pixels, so `match` and `max` can share an entry when they produce the same input. Position, prompt and seed are excluded. Entries are stored in `cache/` inside this extension, atomically published, checked on load and limited to 20 GiB using least-recently-used file timestamps. Cache is local and can be safely deleted.

Persistent caching requires the stock `comfy.sd.VAE` with `MiniMaxH3VideoVAE`, no model patches, and fingerprintable weights. Unknown, patched or unsupported VAE objects bypass the cache and run natively; the console warning and Cache Status panel show the exact reason, and there is currently no separate session-only fallback. The fingerprint is computed once per node execution, not per reference. For ordinary tensors it is reused for that VAE object while tensor identities and version counters remain unchanged. Under ComfyUI's `torch.inference_mode()`, weights are inference tensors without version counters, so their current contents are hashed on each node execution with a parallel SHA-256 pass; in-place weight replacements are therefore detected instead of reusing stale latents. `vae.patcher.cached_patcher_init` is inspected only for source-file diagnostics: the file name or path alone is not used as identity because a replaced file at the same path must invalidate the cache. The cache keeps no VAE tensors in global memory. The code targets the locally installed native node interface; future ComfyUI changes should be checked for compatibility.

The console reports per-reference status and wall times for hashing, disk, VAE, Qwen and total. CUDA is synchronized around the selected VAE and Qwen device for timing; multi-device or non-CUDA backend timings may not measure all asynchronous work. The native preprocessing can resize or trim inputs exactly as it normally does; caching adds no resolution reduction. Audio and Qwen states are not cached.

### Previs control

The H3 Base Studio switch workflow uses the standard ComfyUI **Branch** node at **#751**. Choose **Clay**, **WorldRender** or **Mundo** there. Its text output drives the optional `previs_source` input on AutoCache. Selecting Mundo also switches the first pass to the clean model, Mundo guide, conditioning and sampler. Set the LoRA file and strength on AutoCache. Clay and WorldRender keep the native previs filter configured there.

Select **MUNDO** in `previs_mode` for the SpatialDirector Mundo pipeline. Connect the two outputs of SpatialDirector Mundo Previs to `ref_video_0` and `MUNDO_DATA`. Connect the clean H3 model, Qwen CLIP, video VAE and prompt. Use the original picture numbers: Picture 3 goes to `ref_image_2`, Picture 9 to `ref_image_8`. Mundo uses a 640×480, 124-frame proxy at 24 fps. Its Qwen and VAE order is proxy, context pictures, subject pictures. Additional video and audio references are inactive in this mode.

Choose **Mundo LoRA** and set **Mundo LoRA strength**. At 1 the trained adapter and subject embedding are applied at full strength. At 0 both are bypassed. Auto Cache reuses the sampled Mundo VAE latents across strength and prompt changes. Native H3 has a separate cache profile.

Set the output width, height and length directly on AutoCache in every mode. Width and height use 32-pixel increments. H3 uses 5, 22, 39, … frames at 24 fps. For a shorter Mundo output, the guide ends at the requested frame count. For a longer output, proxy guidance covers the first 124 frames. **Reference photo size** appears in native modes and controls how reference photos are scaled before encoding.

With `MUNDO_DATA` connected, picture tags keep their original socket numbers in every mode. A prompt can refer to Picture 9 even when earlier sockets are empty. In a native workflow without this connection, H3 numbers the connected pictures consecutively.

Connect AutoCache's `MODEL` and `positive` to the guider, and `latent`, `SAMPLER` and `SIGMAS` to SamplerCustomAdvanced. MUNDO supplies the paired Mundo sampler and 32-step schedule. To switch the same graph back to native sampling, connect the regular sampler and scheduler to `native_sampler` and `native_sigmas`. Existing workflows with direct sampler connections can keep using them in all native modes.

The existing AutoCache node has `previs_mode` (OFF by default), `previs_strength` (0.40, range 0–1), `blur_factor` (4, range 2–8), `smooth_radius` (2, range 1–4), `noise_seed` (0), and an optional MODEL input and third MODEL output. The original positive and latent outputs remain at positions 0 and 1. In native modes, setting `previs_strength` to 0 disables the previs filter. In MUNDO, setting `Mundo LoRA strength` to 0 still uses Mundo conditioning and its sampler.

BLUR blends the first connected video's VAE latent with a per-frame spatial low-pass after the original latent is cached. Strength 0.4 retains 60% of the original latent in this blend, not a measured influence on the generated result. SMOOTH filters only the first video's prepared RGB before VAE encoding with a per-frame edge-aware filter (color sigma 0.08, spatial sigma max(radius/1.5, 0.5), batches of 8). Its filtered pixels get their own ordinary cache entry. Both leave the Qwen presentation and other references unchanged; they require a video VAE and Video 1. Neither changes duration or temporal filtering. Actual output quality has not been evaluated.

SPATIAL_ONLY leaves the VAE frames, latents and cache untouched and blends only the first connected video's 2 fps Qwen RGB frames toward neutral gray (0.5). Strength 0 uses the original path, 0.5 blends halfway, and 1 sends gray frames to Qwen. The native tokenizer keeps its video blocks, labels, frame counts and timestamps; pictures, audio references, other videos and the prompt are not changed. Video 1 and a video VAE are required for an active setting. This does not isolate geometry from appearance: Qwen produces shared context, and changing it may affect the generated audio as well as video. The effect on generated output has not been tested. The mode does not patch or clone the MODEL; H3Turbo runtime compatibility has not been tested with model weights or sampling.

NOISE is an experimental modification of Video 1's VAE latent after it is loaded from or saved to the cache. It blends deviations from each channel's mean with locally seeded Gaussian noise scaled by the channel's standard deviation. Mean and scale are preserved only approximately for a finite random sample. It does not alter Qwen inputs, other references, the cache entry or the MODEL. Crucially, it does **not** adjust H3's timestep modulation to describe the added noise; this is not the native matched per-reference augmentation. Its effect on geometry, appearance and audio is unverified. Strength above 0.8 is applied as 0.8, with a warning in Cache Status and the console; the widget value itself is not changed. Seed defaults to 0. No MODEL connection is required.

For a manual comparison after restarting ComfyUI, keep the same prompt, references, seed, sampler, size and frame count; test OFF, BLUR at 0.40/factor 4, SMOOTH at 0.5/radius 2, and experimental NOISE at 0.50/seed 0 separately. Set the noise seed's control after generate to fixed. Compare the first-stage and final results for framing, cuts, layout and copied artifacts. These settings are starting hypotheses, not a quality guarantee.

## RefPack Builder

Restart ComfyUI and connect the H3 video VAE and at least one `Picture` or `Video` IMAGE input. Video inputs are decoded frame batches at 24 fps. Set the same generation `width`, `height` and `length` that will be used later, and choose a package name. Run the node as an output node. Files are created in `ComfyUI-RefPack-Studio/refpacks/`; existing files are never overwritten. The output strings contain the file path and reference map.

The builder uses the installed native H3 resize, canvas and temporal helpers. `max` follows the native 2048-pixel short-edge cap; `match` uses the generation pixel area. Images are snapped to 32-pixel dimensions. Videos follow the native canvas policy, are limited by the aligned generation length, and trimmed to the `17n+5` frame grid; fewer than five frames fail. The first frame of an image batch is used, as in the native node. There is no additional compression, resampling, or reduction beyond this native preparation.

Picture and video sockets are sorted by their numeric suffix. Connected pictures are numbered consecutively first, then connected videos are numbered separately, matching the native presentation order. Gaps are compacted; the reference map and manifest retain the original socket numbers. The V3 Autogrow API currently supports up to 100 names per group.

Each package has a versioned JSON `manifest` in safetensors metadata, and exact VAE latents and Qwen vision tensors in their original dtype. Video timestamps are stored at native 2 fps. `storage.load_pack(path)` restores these tensors and ordered entries on CPU. This is the RefPack Studio format, not a claim of binary compatibility with BExplains files. The manifest records VAE class, not a fingerprint of its weights; use the same VAE for reuse. Qwen encoding is not cached.

Builder packages are separate from AutoCache entries; there is no Builder package loading or conditioning node. A future RefPack Encoder must reconstruct the native `minimax_ref_items` and `minimax_refs` and enforce matching preprocessing settings. Existing packages cannot be used directly by the native H3 node. Native video preparation can reduce resolution or trim frames, and `match` depends on generation dimensions. Package files can be large. No audio, prompts, captions or automatic descriptions are stored.

## Sources and licenses

Storage and restoration are adapted from [BExplains/ComfyUI-RefPacks](https://github.com/BExplains/ComfyUI-RefPacks/tree/8864c326df2d238fcdcd4895e672ea21147b4f4e), and H3 reference preparation was informed by [BExplains/ComfyUI-MiniMax-H3-RefPacks](https://github.com/BExplains/ComfyUI-MiniMax-H3-RefPacks/tree/5e64d9721ccdade9405e59c68561f57cb3e07239). Their MIT notice is in `LICENSE-BExplains`. The project is distributed under GPL-3.0 in `LICENSE`, consistent with its integration with ComfyUI's native H3 code. The BExplains 0.3 MP preprocessing and float conversion are not used because they would change the native visual inputs.

## Test

From this directory, using the existing ComfyUI embedded Python:

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
$env:TEMP=(Get-Location).Path; $env:TMP=(Get-Location).Path
..\..\..\python_embeded\python.exe test_refpack.py
```

The tests compare prepared inputs, vision tensors, timestamps and mock-VAE outputs against the installed native H3 node, then round-trip the saved tensors and manifest. They do not establish numerical equivalence with real H3 VAE weights, Qwen conditioning, or generated video.


## AutoCache validation

Run `test_autocache.py` and `test_refpack.py` with the embedded Python as above. `check_registration.py` checks ComfyUI V3 registration. `test_real_vae.py` and `test_restart_cache.py` are optional local integration tests and require the environment variable `REFPACK_H3_VAE` to point to a compatible H3 video VAE safetensors file. They load the VAE and run the node inside `torch.inference_mode()`, matching ComfyUI execution, read the installed VAE, and create only temporary files within this project. The tests use a stub CLIP, so they do not prove numerical equivalence of real Qwen conditioning or generated video. The disk format and cache are internal implementation details, not a BExplains package format.
