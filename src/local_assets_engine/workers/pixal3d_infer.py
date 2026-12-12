"""Run Pixal3D (TencentARC, MIT) on Apple Silicon and keep the full model state.

Runs in the TRELLIS environment (Python 3.11, ``engines/trellis-mac/.venv``), which already
holds the Mac replacements for TRELLIS.2's CUDA libraries that Pixal3D shares. It must not
import ``local_assets_engine``. Pixal3D's source (``engines/pixal3d``) and NAF's
(``engines/naf``) are not edited; everything below patches them at runtime:

- every ``.cuda()`` and ``torch.cuda.synchronize/empty_cache`` goes to MPS,
- sparse and dense attention use PyTorch SDPA (Pixal3D ships that backend),
- sparse convolution uses Metal ``flex_gemm`` when it imports, else trellis-mac's
  ``conv_none`` with this engine's neighbor cache (same choice as the TRELLIS stage),
- mesh extraction uses this engine's ``mesh_extract`` (same as the TRELLIS stage), and
  the decode-time ``cumesh`` operations (hole filling, face removal, simplification) are
  skipped exactly as trellis-mac does for TRELLIS.2,
- NAF's NATTEN kernel is replaced by ``neighborhood_attention.na2d`` (same definition),
  and NAF loads from the pinned local clone and weights instead of ``torch.hub``,
- DINOv3 loads from the pinned official repo (Pixal3D names a byte-identical mirror),
- Pixal3D's background-removal model (RMBG-2.0, non-commercial) is never loaded: the
  engine hands over a cutout (BiRefNet) and the pipeline refuses opaque input.

The output NPZ has the same entries and frame as ``trellis_infer`` so the quality stages read
it unchanged: Pixal3D decodes in its projection grid (Y up, input camera on +Z), which is
turned into TRELLIS.2's frame (Z up, front toward -Y) with Pixal3D's own grid-to-world
rotation. Camera: Pixal3D lifts pixel features along camera rays, so it needs the input
view's horizontal field of view. ``--fov`` gives it in degrees; 0 estimates it with MoGe-1
(Microsoft, MIT; pinned clones of MoGe and utils3d-moge put on ``sys.path`` instead of the
MoGe-3 package and its dependencies) on the preprocessed crop, exactly what Pixal3D's own
inference.py does with MoGe-2 (non-commercial, not used).

Usage: python pixal3d_infer.py --pixal3d-root DIR --naf-root DIR --naf-weights FILE
       --naf-sha256 HEX --trellis-mac DIR --model-revision SHA --model-pins JSON
       --state-output source.npz [--moge-root DIR --utils3d-root DIR --moge-repo ID --moge-revision SHA]
       -- IMAGE --seed N --pipeline-type 1536_cascade --fov 30
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
import types
from pathlib import Path

MAIN_REPO = "TencentARC/Pixal3D"
DINO_REPO = "facebook/dinov3-vitl16-pretrain-lvd1689m"
HERE = Path(__file__).resolve().parent


def configure_backends() -> str:
    """Environment the sparse modules read at import time. Returns the conv backend."""
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ["ATTN_BACKEND"] = "sdpa"
    os.environ["SPARSE_ATTN_BACKEND"] = "sdpa"
    try:
        import flex_gemm  # noqa: F401  (Metal port, needs the Xcode toolchain)
        conv = "flex_gemm"
    except Exception:
        conv = "none"
    os.environ["SPARSE_CONV_BACKEND"] = conv
    return conv


def route_cuda_to_mps(torch) -> None:
    """Pixal3D and NAF hardcode CUDA; on this machine every such call means MPS."""
    device = torch.device("mps")
    torch.Tensor.cuda = lambda self, *args, **kwargs: self.to(device)
    torch.nn.Module.cuda = lambda self, *args, **kwargs: self.to(device)
    torch.cuda.synchronize = lambda *args, **kwargs: torch.mps.synchronize()
    torch.cuda.empty_cache = lambda: torch.mps.empty_cache()


def load_file_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def install_conv_none(trellis_mac: Path) -> None:
    """Register trellis-mac's pure-PyTorch sparse conv as Pixal3D's ``conv_none`` backend."""
    module = load_file_module("pixal3d.modules.sparse.conv.conv_none", trellis_mac / "backends/conv_none.py")
    import sparse_neighbors

    sparse_neighbors.patch(module)


def install_naf(naf_root: Path, weights: Path, sha256: str, feature_extractor) -> None:
    """Load NAF from the pinned clone and weights, with NATTEN replaced."""
    import torch
    import neighborhood_attention

    if hashlib.sha256(weights.read_bytes()).hexdigest() != sha256:
        raise ValueError(f"NAF 가중치 해시가 기록과 다릅니다: {weights}")
    sys.modules["natten"] = neighborhood_attention.natten_stub()
    # NAF's top-level names (src, utils, config, test) are generic: visible only for this import.
    sys.path.insert(0, str(naf_root))
    try:
        from src.model.naf import NAF
        from src.layers import attentions
    finally:
        sys.path.remove(str(naf_root))

    if not attentions.NATTEN_RECENT or getattr(attentions.na2d, "__module__", "") != "neighborhood_attention":
        raise RuntimeError("NAF가 대체 이웃 어텐션을 쓰지 않습니다.")
    state = torch.load(weights, map_location="cpu", weights_only=True)

    def load(self):
        if self.naf_model is None:
            model = NAF()
            model.load_state_dict(state)
            device = next(self.model.parameters()).device
            self.naf_model = model.to(device).eval().requires_grad_(False)

    feature_extractor._load_naf = load


def refuse_opaque_input(rembg_module) -> None:
    class CutoutOnly:
        def __init__(self, *args, **kwargs):
            pass

        def to(self, *args, **kwargs):
            return self

        cuda = cpu = to

        def __call__(self, image):
            raise ValueError("Pixal3D 입력은 배경을 지운 이미지(알파)여야 합니다. 엔진의 배경 제거를 켜세요.")

    rembg_module.BiRefNet = CutoutOnly


def to_engine_frame(vertices, coords, resolution: int):
    """Pixal3D's grid-to-world rotation (its ``ProjGrid``): world = (x, -z, y).

    ``coords`` are voxel cells, so the negated axis maps cell ``c`` to ``resolution - 1 - c``.
    The rotation is proper, so face winding is unchanged.
    """
    import numpy as np

    x, y, z = np.moveaxis(np.asarray(vertices), -1, 0)
    cx, cy, cz = np.moveaxis(np.asarray(coords), -1, 0)
    return (np.stack((x, -z, y), axis=-1),
            np.stack((cx, resolution - 1 - cz, cy), axis=-1).astype(np.asarray(coords).dtype))


def patch_mesh_ops(mesh_base, device) -> None:
    """trellis-mac skips these decode-time cumesh calls for TRELLIS.2 (Metal cumesh crashes on
    full-size decoder meshes). The quality stages rebuild the surface afterwards."""
    for name in ("fill_holes", "remove_faces", "simplify"):
        setattr(mesh_base.Mesh, name, lambda self, *a, **k: None)
    mesh_base.Mesh.cuda = lambda self, non_blocking=False: self.to(device, non_blocking=non_blocking)


def camera_for_fov(fov_degrees: float, image_resolution: int = 512, mesh_scale: float = 1.0) -> dict:
    """Pixal3D's camera for a horizontal FOV: the distance at which the unit cube's width
    spans the preprocessed (square, 10% margin) image. Same formula as its inference.py."""
    import torch

    angle = math.radians(fov_degrees)
    focal = 16.0 / math.tan(angle / 2.0)
    f_pixels = focal * image_resolution / 32.0
    rotation = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    point = (torch.tensor([-1.0, 0.0, 0.0]) @ rotation.T) / mesh_scale / 2
    x_ndc = 0 - image_resolution / 2.0
    distance = f_pixels * point[0].item() / x_ndc - point[1].item()
    return {"camera_angle_x": angle, "distance": float(distance), "mesh_scale": mesh_scale}


def estimate_fov(image, moge_root: Path, utils3d_root: Path, repo: str, revision: str) -> float:
    """MoGe-1's horizontal field of view (degrees) of ``image``, as Pixal3D computes it from
    MoGe-2's normalized intrinsics. The model is freed before generation continues."""
    import numpy as np
    import torch

    sys.path[:0] = [str(utils3d_root), str(moge_root)]
    from moge.model.v1 import MoGeModel

    model = MoGeModel.from_pretrained(repo, revision=revision, local_files_only=True).to("mps").eval()
    pixels = torch.from_numpy(np.asarray(image.convert("RGB"), dtype=np.float32) / 255).permute(2, 0, 1).to("mps")
    with torch.no_grad():
        intrinsics = model.infer(pixels)["intrinsics"].squeeze().cpu().numpy()
    del model
    torch.mps.empty_cache()
    return math.degrees(2 * math.atan(1 / (2 * float(intrinsics[0, 0]))))


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--pixal3d-root", type=Path, required=True)
    parser.add_argument("--naf-root", type=Path, required=True)
    parser.add_argument("--naf-weights", type=Path, required=True)
    parser.add_argument("--naf-sha256", required=True)
    parser.add_argument("--trellis-mac", type=Path, required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--model-pins", required=True)
    parser.add_argument("--state-output", type=Path, required=True)
    parser.add_argument("--moge-root", type=Path)
    parser.add_argument("--utils3d-root", type=Path)
    parser.add_argument("--moge-repo")
    parser.add_argument("--moge-revision")
    args, rest = parser.parse_known_args()
    if rest[:1] == ["--"]:
        rest = rest[1:]
    run = argparse.ArgumentParser()
    run.add_argument("image", type=Path)
    run.add_argument("--seed", type=int, required=True)
    run.add_argument("--pipeline-type", required=True, choices=["1024_cascade", "1536_cascade"])
    run.add_argument("--fov", type=float, required=True, help="horizontal field of view in degrees; 0 estimates it")
    options = run.parse_args(rest)
    if not (1.0 <= options.fov <= 120.0 or options.fov == 0):
        run.error("--fov는 1~120도여야 합니다(0은 화각 추정).")
    if options.fov == 0 and not all((args.moge_root, args.utils3d_root, args.moge_repo, args.moge_revision)):
        run.error("--fov 0에는 --moge-root, --utils3d-root, --moge-repo, --moge-revision이 필요합니다.")

    conv = configure_backends()
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(args.pixal3d_root))
    os.environ["HF_HUB_OFFLINE"] = "1"
    import huggingface_hub
    import trellis_runner

    pins = json.loads(args.model_pins)
    pins[MAIN_REPO] = args.model_revision
    if options.fov == 0:
        pins[args.moge_repo] = args.moge_revision
    provenance = trellis_runner.install_model_pins(pins, huggingface_hub)
    import torch
    from PIL import Image

    route_cuda_to_mps(torch)
    # trellis-mac's stand-ins for CUDA-only imports (nvdiffrast, cumesh, ...); real installs win.
    sys.path.append(str(args.trellis_mac / "stubs"))
    from transformers import DINOv3ViTModel

    original_dino = DINOv3ViTModel.from_pretrained

    def pinned_dino(name, *positional, **keywords):
        if str(name) not in pins:
            raise ValueError(f"고정되지 않은 이미지 조건 모델입니다: {name}")
        keywords.update(revision=pins[str(name)], local_files_only=True)
        return original_dino(name, *positional, **keywords)

    DINOv3ViTModel.from_pretrained = pinned_dino
    trellis_runner.dinov3_compat(DINOv3ViTModel)
    if conv == "none":
        install_conv_none(args.trellis_mac)
    from pixal3d.models.sc_vaes import fdg_vae
    from pixal3d import models
    from pixal3d.pipelines import rembg
    from pixal3d.pipelines.pixal3d_image_to_3d import Pixal3DImageTo3DPipeline as Pipeline
    from pixal3d.representations.mesh import base as mesh_base
    from pixal3d.trainers.flow_matching.mixins import image_conditioned_proj as proj
    import mesh_extract

    mesh_extract.patch(fdg_vae)
    patch_mesh_ops(mesh_base, torch.device("mps"))
    refuse_opaque_input(rembg)
    install_naf(args.naf_root, args.naf_weights, args.naf_sha256, proj.DinoV3ProjFeatureExtractor)
    inference = load_file_module("pixal3d_inference", args.pixal3d_root / "inference.py")

    print("Loading pipeline...", flush=True)
    started = time.perf_counter()
    config = huggingface_hub.hf_hub_download(MAIN_REPO, "pipeline.json", revision=args.model_revision)
    snapshot = str(Path(config).parent)
    trellis_runner.bind_checkpoint_loader(models, snapshot, MAIN_REPO, provenance)
    pipeline = Pipeline.from_pretrained(snapshot)
    stages = {}
    for key, name in (("ss", "image_cond_model_ss"), ("shape_512", "image_cond_model_shape_512"),
                      ("shape_1024", "image_cond_model_shape_1024"), ("tex_1024", "image_cond_model_tex_1024")):
        settings = {**inference.IMAGE_COND_CONFIGS[key], "model_name": DINO_REPO}
        stages[name] = settings
        setattr(pipeline, name, inference.build_image_cond_model(settings))
    pipeline.low_vram = False
    device = torch.device("mps")
    pipeline.to(device)
    for name in stages:
        extractor = getattr(pipeline, name).to(device)
        if extractor.use_naf_upsample:
            extractor._load_naf()
    load_seconds = time.perf_counter() - started
    print(f"Loaded in {load_seconds:.1f}s (conv={conv}, attention=sdpa)", flush=True)

    with Image.open(options.image) as source:
        image = source.convert("RGBA")
    prepared = pipeline.preprocess_image(image)
    fov, estimate = options.fov, None
    if not fov:
        started = time.perf_counter()
        fov = round(estimate_fov(prepared, args.moge_root, args.utils3d_root, args.moge_repo, args.moge_revision), 3)
        estimate = {"model": args.moge_repo, "revision": args.moge_revision, "seconds": time.perf_counter() - started}
        if not 1.0 <= fov <= 120.0:
            raise RuntimeError(f"MoGe-1이 추정한 화각 {fov}°가 1~120도를 벗어났습니다. fovDegrees를 직접 주세요.")
        print(f"Estimated FOV: {fov}° (MoGe-1, {estimate['seconds']:.1f}s)", flush=True)
    camera = camera_for_fov(fov)
    print(f"Generating 3D model (pipeline={options.pipeline_type}, seed={options.seed}, fov={fov}°)...", flush=True)
    started = time.perf_counter()
    torch.manual_seed(options.seed)  # as Pixal3D's inference.py does before run
    result = pipeline.run(prepared, camera_params=camera, seed=options.seed, preprocess_image=False,
                          pipeline_type=options.pipeline_type)[0]
    torch.mps.synchronize()
    generate_seconds = time.perf_counter() - started
    if not result.faces.numel():
        raise RuntimeError("Pixal3D가 빈 메시를 만들었습니다.")
    print(f"Mesh: {len(result.vertices):,} vertices, {len(result.faces):,} triangles", flush=True)
    sampling = {"structure": pipeline.sparse_structure_sampler_params,
                "shape": pipeline.shape_slat_sampler_params, "texture": pipeline.tex_slat_sampler_params}
    del pipeline
    torch.mps.empty_cache()

    import trellis_infer
    import upright

    resolution = round(1 / float(result.voxel_size))
    vertices, coords = to_engine_frame(result.vertices.float().cpu().numpy(), result.coords.cpu().numpy(), resolution)
    target = args.state_output
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".npz.tmp")
    trellis_infer.save_npz(temporary, [
        ("vertices", lambda: vertices), ("faces", lambda: result.faces.cpu().numpy()),
        ("coords", lambda: coords), ("attrs", lambda: result.attrs.float().cpu().numpy()),
        ("origin", lambda: result.origin.cpu().numpy()), ("voxel_size", lambda: float(result.voxel_size)),
    ])
    temporary.replace(target)
    # The mesh stays in the generation frame: texture sampling reads its voxel grid. The pose is
    # applied when the finished asset is scaled and placed (blender_post --rotation).
    _, pose = upright.estimate(vertices)
    print(f"Upright: tilt {pose['tiltDegrees']}° ({'applied' if pose['tiltApplied'] else 'skipped'}), "
          f"turn {pose['turnDegrees']}° ({'applied' if pose['turnApplied'] else 'skipped'})", flush=True)
    prepared.save(target.with_name("pixal3d-input.png"))
    metadata = {
        "version": 1, "model": MAIN_REPO, "revision": Path(snapshot).name,
        "seed": options.seed, "pipelineType": options.pipeline_type,
        "resolution": resolution, "frame": "trellis2 (Pixal3D grid rotated by its grid-to-world matrix)",
        "camera": {"fovDegrees": fov, "fovSource": "moge-1" if estimate else "manual",
                   **({"estimate": estimate} if estimate else {}), **camera},
        "upright": pose,
        "inputSha256": hashlib.sha256(options.image.read_bytes()).hexdigest(),
        "vertices": len(result.vertices), "triangles": len(result.faces),
        "loadSeconds": load_seconds, "generateSeconds": generate_seconds,
        "sampling": sampling, "imageConditioning": stages,
        "backends": {"conv": conv, "attention": "sdpa", "neighborhoodAttention": "neighborhood_attention.na2d"},
        "naf": {"weightsSha256": args.naf_sha256},
        "torch": torch.__version__,
        "models": provenance,
    }
    target.with_suffix(".json").write_text(json.dumps(metadata, indent=2, default=str), "utf-8")
    print(f"Saved: {target}", flush=True)
    sys.stdout.flush()


if __name__ == "__main__":
    main()
