"""Find the sphere<->dome ALIGNMENT: which (u-flip, Z-rotation) makes the inward equirect sphere
show the SAME part of the HDRI as an Omni DomeLight. Viewing a sphere from inside mirrors the
equirect horizontally, so we test normal vs flipped u across 0/90/180/270 and rank by MSE vs the dome.

Also uses a LARGE radius + far camera clip to check the 'infinite backdrop' look.
Run: ../.venv/bin/python scripts/render/test_skybox_rot.py --headless --enable_cameras
"""
import argparse, os, math
import numpy as np
from isaaclab.app import AppLauncher
parser = argparse.ArgumentParser(); AppLauncher.add_app_launcher_args(parser)
args, _ = parser.parse_known_args(); args.headless = True; args.enable_cameras = True
simulation_app = AppLauncher(args).app

import carb, omni.usd, omni.replicator.core as rep
from pxr import UsdGeom, UsdShade, UsdLux, Sdf, Gf, Vt
from PIL import Image, ImageDraw

_s = carb.settings.get_settings()
_s.set_bool("/rtx/post/histogram/enabled", False)
_s.set_float("/rtx/post/tonemap/filmIso", 22.0)

HDRI = os.path.abspath("assets/environments/polyhaven/adams_place_bridge_2k.hdr")  # distinctive directional feature
OUT = os.path.abspath("datasets/_skyrot"); os.makedirs(OUT, exist_ok=True)
W, H = 900, 506
R = 500.0                         # large radius -> ~infinite backdrop
stage = omni.usd.get_context().new_stage() or omni.usd.get_context().get_stage()
stage = omni.usd.get_context().get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(stage, 1.0)


def bind(prim, mat):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)


def make_sphere(path, flip_u):
    rings, sectors = 64, 128
    pts, sts, faces, counts = [], [], [], []
    for i in range(rings + 1):
        v = i / rings; th = v * math.pi; st, ct = math.sin(th), math.cos(th)
        for j in range(sectors + 1):
            u = j / sectors; ph = u * 2 * math.pi
            pts.append((R * st * math.cos(ph), R * st * math.sin(ph), R * ct))
            sts.append(((1.0 - u) if flip_u else u, 1.0 - v))
    Wr = sectors + 1
    for i in range(rings):
        for j in range(sectors):
            a = i * Wr + j; faces += [a, a + 1, a + Wr + 1, a + Wr]; counts.append(4)
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in pts]))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray(faces)); m.CreateFaceVertexCountsAttr(Vt.IntArray(counts))
    m.CreateDoubleSidedAttr(True)
    UsdGeom.PrimvarsAPI(m).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                         UsdGeom.Tokens.vertex).Set(Vt.Vec2fArray([Gf.Vec2f(*s) for s in sts]))
    UsdGeom.PrimvarsAPI(m.GetPrim()).CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool,
                                                   UsdGeom.Tokens.constant).Set(True)
    rot = UsdGeom.Xformable(m).AddRotateZOp(UsdGeom.XformOp.PrecisionDouble)
    # unlit UsdPreviewSurface emissive HDRI
    base = path + "/Looks/Sky"; mat = UsdShade.Material.Define(stage, base)
    sh = UsdShade.Shader.Define(stage, base + "/S"); sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0, 0, 0))
    rdr = UsdShade.Shader.Define(stage, base + "/R"); rdr.CreateIdAttr("UsdPrimvarReader_float2")
    rdr.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    tex = UsdShade.Shader.Define(stage, base + "/T"); tex.CreateIdAttr("UsdUVTexture")
    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(HDRI))
    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
    tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(0.25, 0.25, 0.25, 1))
    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(rdr.CreateOutput("result", Sdf.ValueTypeNames.Float2))
    sh.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
    mat.CreateSurfaceOutput().ConnectToSource(sh.CreateOutput("surface", Sdf.ValueTypeNames.Token))
    bind(m.GetPrim(), mat)
    return m, rot


# minimal scene: one cube for reference + a camera
c = UsdGeom.Cube.Define(stage, "/World/Cube"); c.CreateSizeAttr(0.4)
UsdGeom.Xformable(c).AddTranslateOp().Set(Gf.Vec3d(0, 0, 0.2))
cam = UsdGeom.Camera.Define(stage, "/World/Cam"); cam.CreateFocalLengthAttr(16.0)
cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 2000.0))     # far clip past the big sphere
eye, ctr, up = Gf.Vec3d(2.0, -2.0, 0.7), Gf.Vec3d(0, 0, 0.5), Gf.Vec3d(0, 0, 1)
UsdGeom.Xformable(cam.GetPrim()).AddTransformOp().Set(Gf.Matrix4d().SetLookAt(eye, ctr, up).GetInverse())

sph_norm, rot_norm = make_sphere("/World/SphN", flip_u=False)
sph_flip, rot_flip = make_sphere("/World/SphF", flip_u=True)

rp = rep.create.render_product("/World/Cam", (W, H))
rgb = rep.AnnotatorRegistry.get_annotator("rgb"); rgb.attach([rp])


def hide(m):
    UsdGeom.Imageable(m.GetPrim()).MakeInvisible()
def show(m):
    UsdGeom.Imageable(m.GetPrim()).MakeVisible()


def cap(name, warm=70):
    for _ in range(warm):
        simulation_app.update()
    a = np.asarray(rgb.get_data())
    if a.ndim == 3 and a.shape[2] == 4: a = a[:, :, :3]
    a = a.astype(np.uint8); Image.fromarray(a).save(os.path.join(OUT, f"{name}.png"))
    return a


imgs = {}
# dome reference (hide both spheres)
hide(sph_norm); hide(sph_flip)
dome = UsdLux.DomeLight.Define(stage, "/World/Dome"); dome.CreateTextureFileAttr().Set(HDRI)
dome.CreateIntensityAttr(250.0)
dome.GetPrim().CreateAttribute("texture:format", Sdf.ValueTypeNames.Token).Set("latlong")
imgs["dome"] = cap("dome")
UsdGeom.Imageable(dome.GetPrim()).MakeInvisible()   # dome off for sphere shots
dome.CreateIntensityAttr(0.0)

# sphere variants
def strip(a):  # background top strip, mean-normalized (compare structure, not brightness)
    t = a[: int(a.shape[0] * 0.32)].astype(float)
    return t - t.mean()
dref = strip(imgs["dome"])
scores = []
for flip, (m, rot) in [(False, (sph_norm, rot_norm)), (True, (sph_flip, rot_flip))]:
    show(m)
    for deg in (0, 90, 180, 270):
        rot.Set(float(deg)); other = sph_flip if not flip else sph_norm; hide(other)
        nm = f"sph_{'flip' if flip else 'norm'}_{deg:03d}"
        a = cap(nm); imgs[nm] = a
        mse = float(((strip(a) - dref) ** 2).mean())
        scores.append((mse, nm)); print(f"[skyrot] {nm}: MSE_vs_dome={mse:.1f}", flush=True)
    hide(m)
scores.sort()
print(f"[skyrot] BEST match to dome: {scores[0][1]} (MSE {scores[0][0]:.1f})", flush=True)

# montage: dome + all 8 variants
order = ["dome"] + [f"sph_{f}_{d:03d}" for f in ("norm", "flip") for d in (0, 90, 180, 270)]
w, h = W, H; cols = 3; rows = (len(order) + cols - 1) // cols; lab = 24
G = Image.new("RGB", (cols * w, rows * (h + lab)), "white"); dr = ImageDraw.Draw(G)
for i, nm in enumerate(order):
    r, cc = divmod(i, cols); x = cc * w; y = r * (h + lab)
    tag = nm + ("  <-- BEST" if nm == scores[0][1] else ("  (DOME REF)" if nm == "dome" else ""))
    dr.rectangle([x, y, x + w, y + lab], fill=(20, 20, 20)); dr.text((x + 6, y + 6), tag, fill=(255, 255, 255))
    G.paste(Image.fromarray(imgs[nm]), (x, y + lab))
G.save(os.path.join(OUT, "rot_montage.png"))
print(f"[skyrot] saved {OUT}/rot_montage.png  DONE", flush=True)
simulation_app.close()
