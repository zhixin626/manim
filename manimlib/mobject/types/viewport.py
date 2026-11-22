from __future__ import annotations

import moderngl
import numpy as np

from manimlib.camera.camera import Camera
from manimlib.camera.camera_frame import CameraFrame
from manimlib.constants import BLACK, DL, DR, FRAME_HEIGHT, FRAME_SHAPE, ORIGIN, RIGHT, UL, UP, UR,BLUE
from manimlib.mobject.mobject import Mobject
from manimlib.mobject.geometry import Rectangle
from manimlib.shader_wrapper import ShaderWrapper
from manimlib.utils.family_ops import extract_mobject_family_members
from manimlib.utils.family_ops import recursive_mobject_remove
from manimlib.utils.iterables import batch_by_property, listify, resize_with_interpolation

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Sequence, Tuple
    from manimlib.camera.camera import Camera as ParentCamera
    from manimlib.scene.scene import Scene
    from manimlib.typing import ManimColor, Vect3


class Viewport(Mobject):
    """A rectangular view of mobjects rendered by an independent camera."""

    resolution: tuple[int, int] = (1920, 1080)
    # 自己的着色器：采样时把预乘的 alpha 除回去，透明背景下细线才不会变细
    shader_folder: str = "viewport"
    data_dtype: Sequence[Tuple[str, type, Tuple[int]]] = [
        ("point", np.float32, (3,)),
        ("im_coords", np.float32, (2,)),
        ("opacity", np.float32, (1,)),
    ]
    render_primitive: int = moderngl.TRIANGLES
    # 缩小显示时用 mipmap 采样，避免细线在镜头移动时闪烁
    use_mipmaps: bool = True

    def __init__(
        self,
        width: float | None = None,
        height: float | None = None,
        background_color: ManimColor = BLACK,
        background_opacity: float = 1.0,
        frame_config: dict | None = None,
        light_source_position: Vect3 = np.array([-10, 10, 10]),
        resolution: tuple[int, int] | None = None,
        match_parent_stroke: bool = False,
        **kwargs,
    ):
        """
        resolution: 纹理分辨率，默认 1920x1080；要把主镜头推进来、让它占满屏幕时，给它更高的分辨率（如 3840x2160）才不会糊。
        match_parent_stroke: 线宽按 viewport 在屏幕上的大小自动补偿，里面的线和主场景同样线宽的线看起来一样粗。
        """
        if resolution is not None:
            self.resolution = tuple(resolution)
        self.match_parent_stroke = match_parent_stroke
        if width is None and height is None:
            height = FRAME_HEIGHT / 2
            width = height * self.resolution[0] / self.resolution[1]
        elif width is None:
            width = height * self.resolution[0] / self.resolution[1]
        elif height is None:
            height = width * self.resolution[1] / self.resolution[0]
        self.viewport_width = width
        self.viewport_height = height
        # 透明背景时清屏颜色必须是黑色，纹理才是标准的预乘 alpha
        self.background_color = BLACK if background_opacity == 0 else background_color
        self.background_opacity = background_opacity
        self.light_source_position = np.array(light_source_position, dtype=float)

        self.mobjects: list[Mobject] = []
        self.camera: Camera | None = None
        self.texture: moderngl.Texture | None = None
        self.parent_camera: ParentCamera | None = None
        self.scene: Scene | None = None
        self.frozen = False

        self.frame = CameraFrame(**(frame_config or {}))
        super().__init__(texture_paths={}, **kwargs)
        self.source_viewport: Viewport = self
        self.frame.render_owner = self

    def init_data(self) -> None:
        super().init_data(length=6)
        self.data["point"][:] = [UL, DL, UR, DR, UR, DL]
        self.data["im_coords"][:] = [
            (0, 1), (0, 0), (1, 1),
            (1, 0), (1, 1), (0, 0),
        ]
        self.data["opacity"][:] = self.opacity

    def init_points(self) -> None:
        self.set_width(self.viewport_width, stretch=True)
        self.set_height(self.viewport_height, stretch=True)
        self.refresh_crop()

    def get_crop_factors(self) -> tuple[float, float]:
        """Return the visible fractions of the 16:9 source texture."""
        source_aspect = self.resolution[0] / self.resolution[1]
        viewport_aspect = self.get_width() / self.get_height()
        if viewport_aspect > source_aspect:
            return 1.0, source_aspect / viewport_aspect
        return viewport_aspect / source_aspect, 1.0

    def get_visible_frame_shape(self) -> tuple[float, float]:
        """Return the cropped frame shape used by fixed-in-frame mobjects."""
        visible_width, visible_height = self.get_crop_factors()
        return (
            FRAME_SHAPE[0] * visible_width,
            FRAME_SHAPE[1] * visible_height,
        )

    def get_visible_frame_rectangle(self,**kwargs):
        final_kwargs = dict(fill_opacity=0.5, fill_color=BLUE, stroke_opacity=0)
        final_kwargs.update(kwargs)
        rec=Rectangle(*self.get_visible_frame_shape(),**final_kwargs)
        self.own(rec)
        func = self.frame.get_pretend_mobject_fix_in_frame_func()
        rec.apply_points_function(func, about_point=None, about_edge=None)
        return rec

    def point_to_scene(self, point: Vect3) -> np.ndarray:
        """Map a point in this Viewport's world onto its main-scene rectangle."""
        source = self.get_source_viewport()
        frame = source.frame

        frame_point = frame.to_fixed_frame_point(point)
        z_factor = frame.get_scale() / frame.get_focal_distance()
        perspective = 1 - z_factor * frame_point[2]
        if np.isclose(perspective, 0):
            raise ValueError("Point lies on the Viewport camera plane")
        frame_point = frame_point / perspective

        frame_scale = frame.get_scale()
        half_frame_shape = np.array([
            0.5 * frame.get_width() / frame_scale,
            0.5 * frame.get_height() / frame_scale,
        ])
        visible_width, visible_height = self.get_crop_factors()
        x, y = (
            frame_point[:2]
            / half_frame_shape
            / np.array([visible_width, visible_height])
        )

        upper_left, lower_left, upper_right = self.get_points()[:3]
        horizontal = 0.5 * (x + 1)
        vertical = 0.5 * (1 - y)
        scene_point = (
            upper_left
            + horizontal * (upper_right - upper_left)
            + vertical * (lower_left - upper_left)
        )

        if self.is_fixed_in_frame():
            if source.parent_camera is None:
                raise RuntimeError(
                    "Add the Viewport to a Scene before converting fixed-frame points"
                )
            return source.parent_camera.frame.from_fixed_frame_point(scene_point)
        return scene_point

    def p2s(self, point: Vect3) -> np.ndarray:
        return self.point_to_scene(point)

    def refresh_crop(self) -> Viewport:
        """Center-crop the fixed 16:9 texture to the Viewport's shape."""
        if not self.has_points():
            return self
        visible_width, visible_height = self.get_crop_factors()
        u_min = 0.5 * (1 - visible_width)
        u_max = 0.5 * (1 + visible_width)
        v_min = 0.5 * (1 - visible_height)
        v_max = 0.5 * (1 + visible_height)
        # An FBO texture has its origin at the lower-left.
        self.data["im_coords"][:] = [
            (u_min, v_max), (u_min, v_min), (u_max, v_max),
            (u_max, v_min), (u_max, v_max), (u_min, v_min),
        ]
        return self

    def stretch(self, factor: float, dim: int, **kwargs) -> Viewport:
        super().stretch(factor, dim, **kwargs)
        if dim in (0, 1):
            self.refresh_crop()
        return self

    def init_shader_wrapper(self, ctx: moderngl.Context) -> None:
        if self.texture is None:
            raise RuntimeError("Add the Viewport to a Scene before rendering it")
        self.shader_wrapper = ShaderWrapper(
            ctx=ctx,
            vert_data=self.data,
            shader_folder=self.shader_folder,
            mobject_uniforms=self.uniforms,
            texture_paths={},
            depth_test=self.depth_test,
            render_primitive=self.render_primitive,
            code_replacements=self.shader_code_replacements,
        )
        self.shader_wrapper.add_texture("Texture", self.texture)
        # Different viewports must not be grouped under one texture binding.
        self.shader_wrapper.texture_paths = {"Texture": id(self.texture)}
        self.shader_wrapper.refresh_id()

    def attach_to_camera(self, parent_camera: ParentCamera) -> Viewport:
        source = self.get_source_viewport()
        if source is not self:
            source.attach_to_camera(parent_camera)
            self.sync_with_source()
            return self
        if self.parent_camera is parent_camera and self.camera is not None:
            return self
        if self.camera is not None:
            raise ValueError("A Viewport cannot be attached to more than one camera")

        self.parent_camera = parent_camera
        self.camera = Camera(
            window=None,
            ctx=parent_camera.ctx,
            resolution=self.resolution,
            background_color=self.background_color,
            background_opacity=self.background_opacity,
            light_source_position=self.light_source_position,
            samples=0,
        )
        self.camera.frame = self.frame
        self.camera.light_source.render_owner = self
        # The child world is always rendered as 16:9.  The Viewport's shape
        # only selects a centered crop of that fixed source image.
        self.camera.resize_frame_shape(fixed_dimension=True)
        self.frame.make_shape_default()
        self.texture = self.camera.fbo.color_attachments[0]
        if self.use_mipmaps:
            self.texture.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            # 先生成一次：冻结后从未渲染的 viewport 也需要完整的 mipmap，
            # 否则采样不完整的纹理会得到纯黑
            self.texture.build_mipmaps()
        self.shader_wrapper = None
        self._data_has_changed = True

        # Camera construction binds the child FBO; leave the parent camera active.
        parent_camera.fbo.use()
        return self

    def get_source_viewport(self) -> Viewport:
        return self.source_viewport

    def freeze(self) -> Viewport:
        """Keep the current texture and stop updating this viewport's world."""
        source = self.get_source_viewport()
        # 先按当前状态渲染一次再冻结。跳过动画（-s、-se）时 viewport 可能从没渲染过，
        # 不渲染的话冻住的是一张旧的、甚至空白的纹理。
        if source.camera is not None and not source.frozen:
            source.render_world()
            source.parent_camera.fbo.use()
        source.frozen = True
        return self

    def unfreeze(self) -> Viewport:
        """Resume updating and rendering this viewport's world."""
        source = self.get_source_viewport()
        source.frozen = False
        return self

    def sync_with_source(self) -> Viewport:
        source = self.get_source_viewport()
        if source is self:
            return self
        texture_changed = self.texture is not source.texture
        self.camera = source.camera
        self.texture = source.texture
        self.parent_camera = source.parent_camera
        self.frame = source.frame
        self.mobjects = source.mobjects
        if texture_changed:
            self.shader_wrapper = None
            self._data_has_changed = True
        return self

    def render_world(self, only_if_changed: bool = False) -> None:
        """
        only_if_changed：交互模式下只由鼠标、键盘事件触发的帧，时间没走，
        世界里没有 updater、自己的镜头没动（鼠标在 viewport 里缩放、拖动、按 d 转视角改的是它）、
        线宽补偿也没变（主画面没缩放）时画面不会变，就不重画。
        """
        source = self.get_source_viewport()
        if source is not self:
            source.render_world(only_if_changed)
            return
        if self.frozen:
            return
        if self.camera is None:
            raise RuntimeError("The Viewport has not been added to a Scene")
        stroke_scale = self.get_stroke_compensation() if self.match_parent_stroke else 1.0
        frame_state = self.get_frame_state()
        last_frame_state = getattr(self, "rendered_frame_state", None)
        if (
            only_if_changed
            and stroke_scale == getattr(self.camera, "stroke_scale", None)
            and last_frame_state is not None
            and all(np.array_equal(a, b) for a, b in zip(frame_state, last_frame_state))
            and not self.has_world_updaters()
        ):
            return
        self.camera.stroke_scale = stroke_scale
        self.rendered_frame_state = frame_state
        self.camera.capture(*self.get_render_groups())
        if self.use_mipmaps:
            self.texture.build_mipmaps()

    def get_render_groups(self) -> list[Mobject]:
        """
        和 Scene.assemble_render_groups 一样，把相邻的同类物体合成一组，一次画完。
        几十个单独的 Dot 各画一次，一帧就要几十毫秒（从组里 remove 一个子物体，组就会被拆成一个个单独的物体）。
        只合并相邻的，前后顺序不变；物体列表变了才重新分组。
        """
        key = tuple(map(id, self.mobjects))
        if key != getattr(self, "render_groups_key", None):
            for group in getattr(self, "render_groups", []):
                group.clear()  # 断开旧组和物体的父子关系
            batches = batch_by_property(
                self.mobjects,
                lambda m: str(type(m)) + str(m.get_shader_wrapper(self.camera.ctx).get_id()) + str(m.z_index)
            )
            self.render_groups = [batch[0].get_group_class()(*batch) for batch, key in batches]
            self.render_groups_key = key
        return self.render_groups

    def get_frame_state(self) -> tuple:
        """这个世界的镜头状态：位置和大小、朝向、视角，用来判断上次渲染后镜头动没动。"""
        return (
            self.frame.get_points().copy(),
            self.frame.get_orientation().as_quat(),
            self.frame.get_field_of_view(),
        )

    def update_world(self, dt: float = 0) -> None:
        source = self.get_source_viewport()
        if source is not self:
            source.update_world(dt)
            return
        if self.frozen:
            return
        self.frame.update(dt)
        self.camera.light_source.update(dt)
        for mobject in self.mobjects:
            mobject.update(dt)

    def has_world_updaters(self) -> bool:
        source = self.get_source_viewport()
        if source is not self:
            return source.has_world_updaters()
        if self.frozen:
            return False
        return any(
            mobject.has_updaters()
            for mobject in (
                self.frame,
                self.camera.light_source,
                *self.mobjects,
            )
        )

    def get_stroke_compensation(self) -> float:
        """
        线宽是按各自镜头的屏幕大小算的；viewport 的画面缩进它在父场景里的矩形后线会变细，
        返回的倍数乘到线宽上，看起来就和父场景里的线一样粗。
        """
        if self.parent_camera is None:
            return 1.0
        parent_height = self.parent_camera.frame.get_height()
        return parent_height * self.get_crop_factors()[1] / self.get_height()

    def s2p(self, point: Vect3) -> np.ndarray:
        """
        p2s 的反过程：父场景里的点 → 这个 Viewport 世界里的点。
        屏幕上的一个点在 3D 世界里对应一整条视线，这里取视线和「过镜头中心、正对镜头的平面」的交点：
        这张平面上没有透视缩放，平面镜头时就是世界的 z = 0 平面（和以前一样）；
        镜头转成斜视角时也对，不会像只解 z = 0 那样，因为那张平面斜着而偏到别处。
        """
        source = self.get_source_viewport()
        frame = source.frame
        scene_point = np.array(point, dtype=float)
        if self.is_fixed_in_frame():
            if source.parent_camera is None:
                raise RuntimeError(
                    "Add the Viewport to a Scene before converting fixed-frame points"
                )
            scene_point = source.parent_camera.frame.to_fixed_frame_point(scene_point)

        # point_to_scene 最后一步的反过程：在 viewport 矩形里的位置 → 归一化的 (x, y)
        upper_left, lower_left, upper_right = self.get_points()[:3]
        basis = np.array([upper_right - upper_left, lower_left - upper_left])[:, :2].T
        horizontal, vertical = np.linalg.solve(basis, (scene_point - upper_left)[:2])
        x, y = 2 * horizontal - 1, 1 - 2 * vertical

        frame_scale = frame.get_scale()
        half_frame_shape = np.array([
            0.5 * frame.get_width() / frame_scale,
            0.5 * frame.get_height() / frame_scale,
        ])
        visible_width, visible_height = self.get_crop_factors()
        frame_xy = np.array([x, y]) * half_frame_shape * np.array([visible_width, visible_height])
        return frame.from_fixed_frame_point([*frame_xy, 0.0])  # 镜头坐标里 z = 0 就是那张正对镜头的平面

    def give_to_scene(self, *mobjects: Mobject) -> Viewport:
        """
        把这个 Viewport 世界里的物体交给它所在的父场景，画面上看起来没动：
        每个点换算到它显示在父场景里的位置，再换 owner。
        会顺便解冻，免得冻住的画面里还留着这些物体；什么时候再冻由调用的地方决定。
        """
        owner = self.get_render_owner()
        self.unfreeze()
        for mobject in mobjects:
            mobject.apply_function(self.p2s)
        owner.own(*mobjects)
        owner.add(*mobjects)
        return self

    def take_from_scene(self, *mobjects: Mobject) -> Viewport:
        """give_to_scene 的反过程：把父场景里的物体收进这个 Viewport，画面上看起来没动。"""
        self.unfreeze()
        for mobject in mobjects:
            mobject.apply_function(self.s2p)
        self.add(*mobjects)
        return self

    def own(self, *mobjects: Mobject) -> Viewport:
        """Transfer mobjects to this Viewport without displaying them."""
        source = self.get_source_viewport()
        for mobject in mobjects:
            current_owner = mobject.get_render_owner()
            if current_owner is source:
                continue
            if current_owner is not None:
                current_owner.remove(mobject)
            mobject.set_render_owner(source)
        return self

    def add(self, *mobjects: Mobject) -> Viewport:
        source = self.get_source_viewport()
        if source is not self:
            source.add(*mobjects)
            return self
        self.own(*mobjects)
        self.mobjects.extend(mobjects)
        # 和 Scene.add 一样按 z_index 排；sort 是稳定的，z_index 相同的保持加入顺序
        self.mobjects.sort(key=lambda m: m.z_index)
        return self

    def remove(self, *mobjects: Mobject) -> Viewport:
        source = self.get_source_viewport()
        if source is not self:
            source.remove(*mobjects)
            return self
        self._remove_owned_mobjects(*mobjects)
        return self

    def _remove_owned_mobjects(self, *mobjects):
        to_remove = set(
            extract_mobject_family_members(mobjects)
        )
        new_mobjects, changed = recursive_mobject_remove(
            self.mobjects,
            to_remove,
        )
        if changed:
            self.mobjects[:] = new_mobjects

    def clear(self) -> Viewport:
        source = self.get_source_viewport()
        source.mobjects.clear()
        return self

    def get_mobjects(self) -> list[Mobject]:
        return list(self.get_source_viewport().mobjects)

    def get_active_mobjects(self) -> list[Mobject]:
        source = self.get_source_viewport()
        active_mobjects = [source.frame, *source.mobjects]
        if source.camera is not None:
            active_mobjects.insert(1, source.camera.light_source)
        return active_mobjects

    def copy(self, deep: bool = False) -> Viewport:
        """Return an independent display of the same live rendered world."""
        result = Mobject.copy(self, deep=False)
        source = self.get_source_viewport()
        result.source_viewport = source
        result.scene = None
        result.camera = source.camera
        result.texture = source.texture
        result.parent_camera = source.parent_camera
        result.frame = source.frame
        result.mobjects = source.mobjects
        return result

    @Mobject.affects_data
    def set_opacity(self, opacity: float, recurse: bool = True) -> Viewport:
        self.data["opacity"][:, 0] = resize_with_interpolation(
            np.array(listify(opacity)),
            self.get_num_points(),
        )
        if recurse:
            for submobject in self.submobjects:
                submobject.set_opacity(opacity)
        return self

    def set_color(self, color, opacity=None, recurse=None) -> Viewport:
        return self
