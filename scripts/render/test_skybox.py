"""Standalone skybox test — figure out how to show an equirectangular HDRI as a TRADITIONAL
(non-dome) skybox on an inward sphere that is UNLIT and LETS LIGHT PASS, with scene contents visible.

Builds a tiny scene (ground + colored cubes + a DistantLight sun + a camera + a big sphere) and
renders several skybox-material approaches to PNGs so we can compare which one actually projects the
HDRI (vs a flat average color) while keeping the cubes + sun shadow visible.

Run:  ../.venv/bin/python scripts/render/test_skybox.py --headless --enable_cameras
Outputs: datasets/_skytest/<approach>.png
"""
import argparse, os, math
import numpy as np

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args, _ = parser.parse_known_args()
args.headless = True
args.enable_cameras = True
app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

# ---- after app launch, safe to import omni / pxr ----
import carb
import omni.usd
import omni.replicator.core as rep
from pxr import Usd, UsdGeom, UsdShade, UsdLux, Sdf, Gf, Vt
from PIL import Image

# tame exposure: auto-exposure OFF + low film ISO so the bright emissive/HDRI + sun don't blow out
_settings = carb.settings.get_settings()
_settings.set_bool("/rtx/post/histogram/enabled", False)
_settings.set_float("/rtx/post/tonemap/filmIso", 22.0)

HDRI = os.path.abspath("assets/environments/polyhaven/adams_place_bridge_2k.hdr")
OUT = os.path.abspath("datasets/_skytest")
os.makedirs(OUT, exist_ok=True)
W, H = 900, 506
SPHERE_R = 60.0

omni.usd.get_context().new_stage()
stage = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)


def preview_mat(path, diffuse=(0.35, 0.35, 0.35)):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/Shader")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*diffuse))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    mat.CreateSurfaceOutput().ConnectToSource(sh.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    return mat


def bind(prim, mat):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)


# --- ground plane (receives the sun shadow -> proves light passes) ---
def make_ground():
    m = UsdGeom.Mesh.Define(stage, "/World/Ground")
    s = 20.0
    m.CreatePointsAttr([Gf.Vec3f(-s, -s, 0), Gf.Vec3f(s, -s, 0), Gf.Vec3f(s, s, 0), Gf.Vec3f(-s, s, 0)])
    m.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    m.CreateFaceVertexCountsAttr([4])
    m.CreateNormalsAttr([Gf.Vec3f(0, 0, 1)] * 4)
    bind(m.GetPrim(), preview_mat("/World/Looks/Ground", (0.4, 0.4, 0.42)))
    return m


def make_cube(name, pos, color, size=0.4):
    c = UsdGeom.Cube.Define(stage, f"/World/{name}")
    c.CreateSizeAttr(size)
    xf = UsdGeom.Xformable(c); xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
    bind(c.GetPrim(), preview_mat(f"/World/Looks/{name}", color))
    return c


# --- equirectangular UV sphere (inward-visible skybox mesh) ---
def make_uv_sphere(path, radius, rings=64, sectors=128):
    pts, sts, faces, counts = [], [], [], []
    for i in range(rings + 1):
        v = i / rings; th = v * math.pi; st, ct = math.sin(th), math.cos(th)
        for j in range(sectors + 1):
            u = j / sectors; ph = u * 2 * math.pi
            pts.append((radius * st * math.cos(ph), radius * st * math.sin(ph), radius * ct))
            sts.append((u, 1.0 - v))
    Wr = sectors + 1
    for i in range(rings):
        for j in range(sectors):
            a = i * Wr + j
            faces += [a, a + 1, a + Wr + 1, a + Wr]; counts.append(4)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in pts]))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(faces))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray(counts))
    mesh.CreateDoubleSidedAttr(True)
    pv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                                 UsdGeom.Tokens.vertex)
    pv.Set(Vt.Vec2fArray([Gf.Vec2f(*s) for s in sts]))
    # don't cast shadows -> lets the sun pass through to the interior
    UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar(
        "doNotCastShadows", Sdf.ValueTypeNames.Bool, UsdGeom.Tokens.constant).Set(True)
    return mesh


# ---- three skybox material approaches ----
def sky_usdpreview_emissive(mesh, scale=0.25, hdri=None):
    """UsdPreviewSurface, emissiveColor <- UsdUVTexture(HDRI) via explicit st primvar reader.
    Unlit (black diffuse). This is the portable 'game-engine skybox' material."""
    hdri = hdri or HDRI
    base = "/World/Looks/SkyPreview"
    mat = UsdShade.Material.Define(stage, base)
    sh = UsdShade.Shader.Define(stage, base + "/Shader"); sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0, 0, 0))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    reader = UsdShade.Shader.Define(stage, base + "/stReader"); reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    st_out = reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    tex = UsdShade.Shader.Define(stage, base + "/Tex"); tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(hdri))
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
    tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(scale, scale, scale, 1.0))  # tame HDR
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(st_out)
    rgb = tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(rgb)
    mat.CreateSurfaceOutput().ConnectToSource(sh.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    bind(mesh.GetPrim(), mat)


def sky_omnipbr_emissive(mesh, intensity=40.0):
    """OmniPBR MDL emissive (the pipeline's current approach), high emissive_intensity."""
    from omni.usd.commands import CreateMdlMaterialPrimCommand
    base = "/World/Looks/SkyOmniPBR"
    CreateMdlMaterialPrimCommand(mtl_url="OmniPBR.mdl", mtl_name="OmniPBR",
                                 mtl_path=base, stage=stage, select_new_prim=False).do()
    sh = UsdShade.Shader(stage.GetPrimAtPath(base + "/Shader"))
    def sin(n, t, v):
        sh.CreateInput(n, t).Set(v)
    sin("enable_emission", Sdf.ValueTypeNames.Bool, True)
    sh.CreateInput("emissive_color_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(HDRI))
    sin("emissive_intensity", Sdf.ValueTypeNames.Float, float(intensity))
    sin("diffuse_color_constant", Sdf.ValueTypeNames.Color3f, Gf.Vec3f(0, 0, 0))
    bind(mesh.GetPrim(), UsdShade.Material(stage.GetPrimAtPath(base)))


def sky_dome(_mesh):
    """BASELINE: traditional Omni DomeLight IBL skybox (global) — reference for how the HDRI
    should look. Hide the sphere so only the dome shows."""
    UsdGeom.Imageable(_mesh.GetPrim()).MakeInvisible()
    dome = UsdLux.DomeLight.Define(stage, "/World/DomeSky")
    dome.CreateTextureFileAttr().Set(HDRI)
    dome.CreateIntensityAttr(250.0)
    dome.GetPrim().CreateAttribute("texture:format", Sdf.ValueTypeNames.Token).Set("latlong")


# ---- build the scene ----
make_ground()
make_cube("CubeR", (0.0, 0.0, 0.2), (0.85, 0.15, 0.15))
make_cube("CubeG", (0.6, 0.3, 0.2), (0.15, 0.7, 0.2))
make_cube("CubeB", (-0.5, 0.4, 0.2), (0.15, 0.3, 0.85))
sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
sun.CreateIntensityAttr(900.0)
sun.CreateAngleAttr(0.5)
UsdGeom.Xformable(sun.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(55.0, 0.0, 40.0))

sphere = make_uv_sphere("/World/SkySphere", SPHERE_R)

# ---- camera ----
cam = UsdGeom.Camera.Define(stage, "/World/Cam")
cam.CreateFocalLengthAttr(16.0)
cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 500.0))
# near-horizontal view so the SKYBOX fills the upper frame (not mostly ground)
eye, center, up = Gf.Vec3d(2.6, -2.6, 0.8), Gf.Vec3d(0, 0, 0.55), Gf.Vec3d(0, 0, 1)
view = Gf.Matrix4d().SetLookAt(eye, center, up)
UsdGeom.Xformable(cam.GetPrim()).AddTransformOp().Set(view.GetInverse())

# ---- render-product + rgb annotator ----
rp = rep.create.render_product("/World/Cam", (W, H))
rgb = rep.AnnotatorRegistry.get_annotator("rgb")
rgb.attach([rp])


def capture(name, warm=90):
    for _ in range(warm):
        simulation_app.update()
    data = rgb.get_data()
    arr = np.asarray(data)
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    Image.fromarray(arr.astype(np.uint8)).save(os.path.join(OUT, f"{name}.png"))
    # background = top 25% strip; report mean + spatial std (std>0 => texture projects, not flat)
    top = arr[: int(arr.shape[0] * 0.25)].astype(float)
    print(f"[skytest] {name}: full_mean={arr.mean():.1f}  bg_mean={top.mean():.1f}  "
          f"bg_spatial_std={top.std():.1f}  -> {os.path.join(OUT, name)}.png", flush=True)


HDRI_DIR = os.path.abspath("assets/environments")
def hd(n):
    return os.path.join(HDRI_DIR, n)
# unlit per-env sphere skybox (UsdPreviewSurface emissive + doNotCastShadows) across 3 different
# structured HDRIs -> shows a real, swappable skybox with contents + sun shadow visible.
APPROACHES = [
    ("sphere_bridge",   lambda: sky_usdpreview_emissive(sphere, 0.25, hd("adams_place_bridge_2k.hdr"))),
    ("sphere_garage",   lambda: sky_usdpreview_emissive(sphere, 0.25, hd("parking_garage_2k.hdr"))),
    ("sphere_machine",  lambda: sky_usdpreview_emissive(sphere, 0.25, hd("machine_shop_02_2k.hdr"))),
    ("dome_bridge_ref", lambda: sky_dome(sphere)),   # dome baseline (same bridge) for reference
]
for name, setup in APPROACHES:
    print(f"[skytest] === setting up {name} ===", flush=True)
    setup()
    capture(name)

print("[skytest] DONE", flush=True)
simulation_app.close()
