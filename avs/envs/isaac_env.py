"""Isaac Sim backend with asymmetric T-zone PBR maps and lightweight specular glasses."""

from __future__ import annotations

import importlib
import os
from typing import Dict, List, Optional, Sequence

import numpy as np

from ..actions import Viewpoint, sph_to_vec
from ..types import Frame, OracleInfo, RenderError
from .base import ViewpointEnv


def _look_at_quat_usd_wxyz(cam_pos: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Exact quaternion (w, x, y, z) for USD camera axes (+X right, +Y up, -Z forward)."""
    from pxr import Gf

    fwd = np.asarray(target, dtype=float) - np.asarray(cam_pos, dtype=float)
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    if np.linalg.norm(right) < 1e-6:
        right = np.array([0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    m = Gf.Matrix4d(
        float(right[0]), float(right[1]), float(right[2]), 0.0,
        float(up[0]), float(up[1]), float(up[2]), 0.0,
        float(-fwd[0]), float(-fwd[1]), float(-fwd[2]), 0.0,
        0.0, 0.0, 0.0, 1.0,
    )
    q = m.ExtractRotationQuat()
    im = q.GetImaginary()
    return np.array([float(q.GetReal()), float(im[0]), float(im[1]), float(im[2])], dtype=float)


class IsaacViewpointEnv(ViewpointEnv):
    exact_restore = False

    def __init__(
        self,
        assets: Dict[str, str],
        radius: float = 0.70,
        head_center=(0.0, 0.0, 1.6),
        head_rotate_xyz: Sequence[float] = (0.0, 0.0, 90.0),
        resolution=(640, 480),
        headless: bool = True,
        warmup_frames: int = 12,
        key_light_base_intensity: float = 3000.0,
        dome_base_intensity: float = 1000.0,
        skin_shader_path: Optional[str] = None,
        arm_controller: Optional[str] = None,
        enroll_light: Optional[Dict] = None,
        asym_skin_enabled: bool = True,
        roughness_tex: str = "assets/roughness_tzone_asym.png",
        specular_tex: str = "assets/specular_asym.png",
        bump_tex: str = "assets/bump_grain_asym.png",
        enable_glasses: bool = True,
        glasses_usd_path: str = "assets/Glasses.usdz",
        glasses_translate: Sequence[float] = (0.050, 0.0, 0.015),
        glasses_rotate_xyz: Sequence[float] = (0.0, 0.0, 90.0),
        glasses_scale: Sequence[float] = (0.017, 0.017, 0.017),
        debug_save_dir: Optional[str] = None,
    ):
        if not assets:
            raise ValueError("isaac backend needs env.isaac.assets: {identity: usd_path}")
        from isaacsim import SimulationApp

        self._app = SimulationApp({"headless": headless})
        self._register_deferred_app_close()
        from isaacsim.core.api import World
        from isaacsim.sensors.camera import Camera

        self.assets = {k: os.path.abspath(v) for k, v in assets.items()}
        self.radius = float(radius)
        self.center = np.asarray(head_center, dtype=float)
        self.head_rotate_xyz = tuple(float(v) for v in head_rotate_xyz)
        self.warmup = int(warmup_frames)
        self.key_base, self.dome_base = float(key_light_base_intensity), float(dome_base_intensity)
        self.skin_shader_path = skin_shader_path
        self.enroll_light = enroll_light or {
            "light_intensity": 1.0,
            "env_intensity": 0.8,
            "light_az": 15.0,
            "light_el": 20.0,
            "roughness": None,
        }

        self.asym_skin_enabled = bool(asym_skin_enabled)
        self.roughness_tex = os.path.abspath(roughness_tex) if roughness_tex else ""
        self.specular_tex = os.path.abspath(specular_tex) if specular_tex else ""
        self.bump_tex = os.path.abspath(bump_tex) if bump_tex else ""

        self.enable_glasses = bool(enable_glasses)
        self.glasses_usd_path = os.path.abspath(glasses_usd_path) if glasses_usd_path else ""
        self.glasses_translate = tuple(float(v) for v in glasses_translate)
        self.glasses_rotate_xyz = tuple(float(v) for v in glasses_rotate_xyz)
        self.glasses_scale = tuple(float(v) for v in glasses_scale)

        self.debug_save_dir = debug_save_dir
        self._debug_saved_count = 0
        if self.debug_save_dir:
            os.makedirs(self.debug_save_dir, exist_ok=True)

        self._arm = None
        if arm_controller:
            mod, fn = arm_controller.split(":")
            self._arm = getattr(importlib.import_module(mod), fn)

        self.world = World(stage_units_in_meters=1.0)
        self.stage = self.world.stage
        self._make_lights()
        self.camera = Camera(prim_path="/World/RGBDCamera", resolution=tuple(resolution))
        self.world.reset()
        self.camera.initialize()
        from pxr import Gf, UsdGeom
        cam_usd = UsdGeom.Camera(self.stage.GetPrimAtPath("/World/RGBDCamera"))
        old_clip = cam_usd.GetClippingRangeAttr().Get()
        self.camera.set_clipping_range(0.05, 100.0)
        cam_usd.CreateClippingRangeAttr().Set(Gf.Vec2f(0.05, 100.0))
        fl = float(self.camera.get_focal_length())
        ha = float(self.camera.get_horizontal_aperture())
        if ha > 0 and not (0.8 <= fl / ha <= 2.0):
            self.camera.set_focal_length(ha * 1.15)
            fl = float(self.camera.get_focal_length())
        print(
            f"[IsaacEnv] Camera init: old_clip={old_clip}, new_clip={cam_usd.GetClippingRangeAttr().Get()}, "
            f"focal={fl:.4f}, h_aperture={ha:.4f}",
            flush=True,
        )
        self.camera.add_distance_to_image_plane_to_frame()
        self._scene: Optional[Dict] = None
        self._loaded_identity: Optional[str] = None
        self._detected_skin_shaders: List[str] = []
        self._vp = Viewpoint(0.0, 0.0, self.radius)

    # ------------------------------------------------------------ scene setup
    def _make_lights(self):
        from pxr import Gf, UsdLux

        self.key = UsdLux.DistantLight.Define(self.stage, "/World/KeyLight")
        self.key.CreateAngleAttr().Set(1.5)
        self.key.CreateColorAttr().Set(Gf.Vec3f(1.0, 0.98, 0.95))
        self.dome = UsdLux.DomeLight.Define(self.stage, "/World/EnvLight")
        self.dome.CreateColorAttr().Set(Gf.Vec3f(0.85, 0.85, 0.88))

    def _discover_skin_shaders(self) -> List[str]:
        from pxr import Usd, UsdShade

        if self.skin_shader_path:
            prim = self.stage.GetPrimAtPath(self.skin_shader_path)
            if prim.IsValid():
                return [self.skin_shader_path]

        found = []
        head_prim = self.stage.GetPrimAtPath("/World/Head")
        if not head_prim.IsValid():
            return found
        for prim in Usd.PrimRange(head_prim):
            if prim.IsA(UsdShade.Shader):
                sh = UsdShade.Shader(prim)
                sid = str(sh.GetShaderId() or "")
                # 只抓取表面著色器，略過 UsdUVTexture / UsdPrimvarReader
                if sid in ("UsdPreviewSurface", "") or "pbr" in str(prim.GetPath()).lower():
                    if sid not in ("UsdUVTexture", "UsdPrimvarReader_float2"):
                        found.append(str(prim.GetPath()))
        print(f"[IsaacEnv] Discovered head surface shaders: {found}", flush=True)
        return found

    def _attach_eyeglasses(self):
        if not self.enable_glasses or not self.glasses_usd_path or not os.path.exists(self.glasses_usd_path):
            return
        from isaacsim.core.utils.stage import add_reference_to_stage
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

        # 掛載於子節點 /World/Eyeglasses/Model，保留 unitsResolve，只變換父節點 /World/Eyeglasses
        glasses_root = self.stage.DefinePrim("/World/Eyeglasses", "Xform")
        add_reference_to_stage(self.glasses_usd_path, "/World/Eyeglasses/Model")
        self.world.step(render=False)

        bc = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(),
            [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy],
        )
        raw_range = bc.ComputeWorldBound(glasses_root).ComputeAlignedRange()
        raw_size = raw_range.GetSize()
        raw_mid = raw_range.GetMidpoint()
        # 眼鏡 X 軸為鏡寬（鏡框左右寬度），縮放到 0.16m 貼合真人頭寬
        width_dim = max(float(raw_size[0]), 1e-6)
        g_scale = 0.16 / width_dim

        target_pos = Gf.Vec3d(
            float(self.center[0] + self.glasses_translate[0]),
            float(self.center[1] + self.glasses_translate[1]),
            float(self.center[2] + self.glasses_translate[2]),
        )
        xf = UsdGeom.Xformable(glasses_root)
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(target_pos)
        xf.AddRotateXYZOp().Set(Gf.Vec3f(*self.glasses_rotate_xyz))
        xf.AddScaleOp().Set(Gf.Vec3f(g_scale, g_scale, g_scale))
        xf.AddTranslateOp(opSuffix="pivot").Set(
            Gf.Vec3d(-float(raw_mid[0]), -float(raw_mid[1]), -float(raw_mid[2]))
        )

        # 設定 UsdPreviewSurface 材質：半透明高反光鏡片 + 深色霧面鏡框
        for prim in Usd.PrimRange(glasses_root):
            if prim.IsA(UsdShade.Shader):
                sh = UsdShade.Shader(prim)
                if str(sh.GetShaderId() or "") in ("UsdUVTexture", "UsdPrimvarReader_float2"):
                    continue
                p_low = str(prim.GetPath()).lower()
                if "material_002" in p_low or "lens" in p_low or "glass" in p_low:
                    sh.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(0)
                    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.03, 0.03, 0.04))
                    sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(0.22)
                    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.02)
                    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.15)
                    sh.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(1.0)
                    sh.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).Set(0.01)
                    sh.CreateInput("ior", Sdf.ValueTypeNames.Float).Set(1.5)
                else:
                    sh.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(0)
                    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.04, 0.04, 0.04))
                    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.35)
                    sh.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.1)

        self.world.step(render=False)
        bc.Clear()
        final_r = bc.ComputeWorldBound(glasses_root).ComputeAlignedRange()
        print(
            f"[IsaacEnv] Glasses raw_size={tuple(round(float(x), 4) for x in raw_size)}, "
            f"g_scale={g_scale:.5f}, final_size={tuple(round(float(x), 4) for x in final_r.GetSize())}, "
            f"final_mid={tuple(round(float(x), 4) for x in final_r.GetMidpoint())}",
            flush=True,
        )

    def _apply_asymmetric_skin_textures(self):
        from pxr import Gf, Sdf, UsdShade

        for sp in self._detected_skin_shaders:
            prim = self.stage.GetPrimAtPath(sp)
            if not prim.IsValid():
                continue
            shader = UsdShade.Shader(prim)
            sid = str(shader.GetShaderId() or "")
            if sid == "UsdPreviewSurface":
                mat_path = prim.GetParent().GetPath()
                uv_prim = self.stage.GetPrimAtPath(mat_path.AppendChild("uvset0"))
                if self.asym_skin_enabled and self.roughness_tex and os.path.exists(self.roughness_tex) and uv_prim.IsValid():
                    uv_shader = UsdShade.Shader(uv_prim)
                    tex_path = mat_path.AppendChild("tex_asym_roughness")
                    tex = UsdShade.Shader.Define(self.stage, tex_path)
                    tex.CreateIdAttr("UsdUVTexture")
                    tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(self.roughness_tex))
                    tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
                    tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
                    tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
                    tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
                        uv_shader.ConnectableAPI(), "result"
                    )
                    tex_out = tex.CreateOutput("r", Sdf.ValueTypeNames.Float)
                    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).ConnectToSource(tex_out)
                    shader.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(0.65)
                    shader.CreateInput("clearcoatRoughness", Sdf.ValueTypeNames.Float).ConnectToSource(tex_out)
                else:
                    r_inp = shader.GetInput("roughness")
                    if r_inp and r_inp.HasConnectedSource():
                        r_inp.DisconnectSource()
                    cc_inp = shader.GetInput("clearcoatRoughness")
                    if cc_inp and cc_inp.HasConnectedSource():
                        cc_inp.DisconnectSource()
                    shader.CreateInput("clearcoat", Sdf.ValueTypeNames.Float).Set(0.0)
            else:
                if self.asym_skin_enabled:
                    if self.roughness_tex and os.path.exists(self.roughness_tex):
                        shader.CreateInput("reflectionroughness_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(self.roughness_tex))
                        shader.CreateInput("reflection_roughness_texture_influence", Sdf.ValueTypeNames.Float).Set(1.0)
                    if self.specular_tex and os.path.exists(self.specular_tex):
                        shader.CreateInput("specular_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(self.specular_tex))
                        shader.CreateInput("specular_level", Sdf.ValueTypeNames.Float).Set(1.0)
                    if self.bump_tex and os.path.exists(self.bump_tex):
                        shader.CreateInput("normalmap_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(self.bump_tex))
                        shader.CreateInput("bump_factor", Sdf.ValueTypeNames.Float).Set(0.35)
                else:
                    shader.CreateInput("reflection_roughness_texture_influence", Sdf.ValueTypeNames.Float).Set(0.0)

    def _load_asset(self, identity: str):
        if identity == self._loaded_identity:
            return
        from isaacsim.core.utils.prims import delete_prim, is_prim_path_valid
        from isaacsim.core.utils.stage import add_reference_to_stage
        from pxr import Gf, Usd, UsdGeom

        if is_prim_path_valid("/World/Head"):
            delete_prim("/World/Head")
        if is_prim_path_valid("/World/Eyeglasses"):
            delete_prim("/World/Eyeglasses")

        # 掛載於子節點 /World/Head/Model，保留 metrics.assembler 的 unitsResolve 不被清除
        head_root = self.stage.DefinePrim("/World/Head", "Xform")
        add_reference_to_stage(self.assets[identity], "/World/Head/Model")
        self.world.step(render=False)

        bc = UsdGeom.BBoxCache(
            Usd.TimeCode.Default(),
            [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy],
        )
        raw_range = bc.ComputeWorldBound(head_root).ComputeAlignedRange()
        raw_min = raw_range.GetMin()
        raw_size = raw_range.GetSize()
        raw_mid = raw_range.GetMidpoint()
        max_dim = max(float(raw_size[0]), float(raw_size[1]), float(raw_size[2]), 1e-6)

        # 0.3~0.7m 為真人半身胸像尺寸（1:1 保留）；若為其他單位則正規化到 0.45m 胸像尺度
        unit_scale = 1.0 if 0.30 <= max_dim <= 0.70 else (0.45 / max_dim)
        # 半身胸像的臉部中心位於高度 70% 處（雙眼/鼻樑高度），而非胸口
        face_pivot_z = float(raw_min[2]) + 0.70 * float(raw_size[2])

        xf = UsdGeom.Xformable(head_root)
        xf.ClearXformOpOrder()
        xf.AddTranslateOp().Set(Gf.Vec3d(*self.center))
        xf.AddRotateXYZOp().Set(Gf.Vec3f(*self.head_rotate_xyz))
        xf.AddScaleOp().Set(Gf.Vec3f(unit_scale, unit_scale, unit_scale))
        xf.AddTranslateOp(opSuffix="pivot").Set(
            Gf.Vec3d(-float(raw_mid[0]), -float(raw_mid[1]), -face_pivot_z)
        )

        self.world.step(render=False)
        bc.Clear()
        final_r = bc.ComputeWorldBound(head_root).ComputeAlignedRange()
        print(
            f"[IsaacEnv] Loaded {identity}: raw_size={tuple(round(float(x), 4) for x in raw_size)}, "
            f"unit_scale={unit_scale:.5f}, final_size={tuple(round(float(x), 4) for x in final_r.GetSize())}, "
            f"final_mid={tuple(round(float(x), 4) for x in final_r.GetMidpoint())}",
            flush=True,
        )

        self._detected_skin_shaders = self._discover_skin_shaders()
        self._apply_asymmetric_skin_textures()
        self._attach_eyeglasses()
        self._loaded_identity = identity

    def _set_lighting(self, s: Dict):
        from pxr import Gf, UsdGeom

        self.key.CreateIntensityAttr().Set(self.key_base * float(s["light_intensity"]))
        self.dome.CreateIntensityAttr().Set(self.dome_base * float(s["env_intensity"]))

        # 以精確正交矩陣對齊光源：UsdLux DistantLight 沿本地 -Z 射出光線，故本地 +Z 指向光源方向 d
        d = sph_to_vec(float(s["light_az"]), float(s["light_el"]))
        z_axis = d / max(float(np.linalg.norm(d)), 1e-6)
        ref_up = np.array([0.0, 0.0, 1.0]) if abs(z_axis[2]) < 0.99 else np.array([1.0, 0.0, 0.0])
        x_axis = np.cross(ref_up, z_axis)
        x_axis /= np.linalg.norm(x_axis)
        y_axis = np.cross(z_axis, x_axis)
        m = Gf.Matrix4d(
            float(x_axis[0]), float(x_axis[1]), float(x_axis[2]), 0.0,
            float(y_axis[0]), float(y_axis[1]), float(y_axis[2]), 0.0,
            float(z_axis[0]), float(z_axis[1]), float(z_axis[2]), 0.0,
            0.0, 0.0, 0.0, 1.0,
        )
        xf = UsdGeom.Xformable(self.key.GetPrim())
        xf.ClearXformOpOrder()
        xf.AddTransformOp().Set(m)

    def _set_roughness(self, roughness):
        if self.asym_skin_enabled:
            return
        if roughness is None or not self._detected_skin_shaders:
            return
        from pxr import Sdf, UsdShade

        for sp in self._detected_skin_shaders:
            shader = UsdShade.Shader(self.stage.GetPrimAtPath(sp))
            if str(shader.GetShaderId() or "") == "UsdPreviewSurface":
                shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
            else:
                shader.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(float(roughness))

    def _settle(self):
        for _ in range(self.warmup):
            self.world.step(render=True)

    # -------------------------------------------------------------- interface
    def identities(self) -> List[str]:
        return list(self.assets)

    def load_scene(self, scene: Dict) -> None:
        self._load_asset(scene["identity"])
        self._set_lighting(scene)
        self._set_roughness(scene.get("roughness"))
        self._scene = dict(scene)

    def move_to(self, vp: Viewpoint) -> None:
        vp = Viewpoint(float(vp.azimuth), float(vp.elevation), self.radius)
        if self._arm is not None:
            self._arm(self, vp)
        else:
            pos = self.center + vp.position()
            self.camera.set_world_pose(pos, _look_at_quat_usd_wxyz(pos, self.center), camera_axes="usd")
        self._vp = vp

    def current_viewpoint(self) -> Viewpoint:
        return self._vp

    def render(self) -> Frame:
        try:
            self._settle()
            rgba = self.camera.get_rgba()
            depth = self.camera.get_depth()
            for _ in range(10):
                if rgba is not None and depth is not None and np.size(rgba) > 0 and np.size(depth) > 0:
                    break
                self.world.step(render=True)
                rgba = self.camera.get_rgba()
                depth = self.camera.get_depth()
        except Exception as e:
            raise RenderError(f"isaac render failed: {e}") from e
        if rgba is None or depth is None or np.size(rgba) == 0 or np.size(depth) == 0:
            raise RenderError(
                f"isaac returned an empty frame (rgba_size={0 if rgba is None else np.size(rgba)}, "
                f"depth_size={0 if depth is None else np.size(depth)})"
            )
        rgb = np.asarray(rgba)[..., :3].astype(np.uint8)
        depth_f = np.asarray(depth, dtype=np.float32)

        if self.debug_save_dir and self._debug_saved_count < 10:
            try:
                from PIL import Image

                out_p = os.path.join(
                    self.debug_save_dir,
                    f"frame_{self._debug_saved_count:03d}_az{int(self._vp.azimuth)}_el{int(self._vp.elevation)}.png",
                )
                Image.fromarray(rgb).save(out_p)
                valid_d = depth_f[np.isfinite(depth_f) & (depth_f > 0.01) & (depth_f < 10.0)]
                d_med = float(np.median(valid_d)) if valid_d.size > 0 else -1.0
                print(
                    f"[IsaacEnv] Saved {out_p} | rgb min={int(rgb.min())} max={int(rgb.max())} "
                    f"mean={float(rgb.mean()):.1f} | depth_med={d_med:.3f}m",
                    flush=True,
                )
                self._debug_saved_count += 1
            except Exception as save_err:
                print(f"[IsaacEnv] Warning: failed to save debug frame: {save_err}", flush=True)

        return Frame(rgb, depth_f, self._vp)

    def get_state(self):
        return {"scene": dict(self._scene), "vp": self._vp}

    def set_state(self, state) -> None:
        if state["scene"] != self._scene:
            self.load_scene(state["scene"])
        self.move_to(state["vp"])

    def oracle(self) -> OracleInfo:
        s = self._scene
        return OracleInfo(s["scene_id"], s["identity"], {k: v for k, v in s.items() if k not in ("scene_id", "identity")})

    def enrollment_frame(self, identity: str) -> Frame:
        prev_scene, prev_vp = self._scene, self._vp
        self.load_scene({"scene_id": -1, "identity": identity, **self.enroll_light})
        self.move_to(Viewpoint(0.0, 0.0, self.radius))
        frame = self.render()
        if prev_scene is not None:
            self.set_state({"scene": prev_scene, "vp": prev_vp})
        return frame

    def _register_deferred_app_close(self) -> None:
        import atexit, sys

        state = {"unhandled_exc": False, "closed": False}
        orig_hook = sys.excepthook

        def _hook(exc_type, exc_val, exc_tb):
            state["unhandled_exc"] = True
            orig_hook(exc_type, exc_val, exc_tb)

        sys.excepthook = _hook

        def _shutdown():
            if state["closed"]:
                return
            state["closed"] = True
            sys.stdout.flush()
            sys.stderr.flush()
            if state["unhandled_exc"]:
                os._exit(1)
            self._app.close()

        atexit.register(_shutdown)

    def close(self) -> None:
        # 延後至 atexit 關閉，確保 collect / evaluate 完成所有存檔後才釋放 Isaac Sim
        pass
