from __future__ import annotations

import moderngl
import numpy as np

from manimlib.camera.camera import Camera
from manimlib.camera.camera_frame import CameraFrame
from manimlib.constants import BLACK, DL, DR, UL, UR
from manimlib.mobject.mobject import Mobject, Point
from manimlib.mobject.shape_matchers import SurroundingRectangle
from manimlib.shader_wrapper import ShaderWrapper
from manimlib.utils.family_ops import extract_mobject_family_members
from manimlib.utils.family_ops import recursive_mobject_remove
from manimlib.utils.iterables import listify, resize_with_interpolation

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Sequence, Tuple
    from manimlib.camera.camera import Camera as ParentCamera
    from manimlib.scene.scene import Scene
    from manimlib.typing import ManimColor, Vect3


class Viewport(Mobject):
    """A rectangular view of mobjects rendered by an independent camera."""

    shader_folder: str = "image"
    data_dtype: Sequence[Tuple[str, type, Tuple[int]]] = [
        ("point", np.float32, (3,)),
        ("im_coords", np.float32, (2,)),
        ("opacity", np.float32, (1,)),
    ]
    render_primitive: int = moderngl.TRIANGLES

    def __init__(
        self,
        width: float = 6.0,
        height: float | None = None,
        resolution: tuple[int, int] = (960, 540),
        background_color: ManimColor = BLACK,
        background_opacity: float = 1.0,
        frame_config: dict | None = None,
        light_source_position: Vect3 = np.array([-10, 10, 10]),
        **kwargs,
    ):
        self.resolution = tuple(map(int, resolution))
        if min(self.resolution) <= 0:
            raise ValueError("Viewport resolution values must be positive")
        if height is None:
            height = width * self.resolution[1] / self.resolution[0]
        self.viewport_width = width
        self.viewport_height = height
        self.background_color = background_color
        self.background_opacity = background_opacity
        self.light_source_position = np.array(light_source_position, dtype=float)

        self.mobjects: list[Mobject] = []
        self.camera: Camera | None = None
        self.texture: moderngl.Texture | None = None
        self.parent_camera: ParentCamera | None = None
        self.scene: Scene | None = None

        self.frame = CameraFrame(**(frame_config or {}))
        self.light_source = Point(self.light_source_position)
        super().__init__(texture_paths={}, **kwargs)
        self.source_viewport: Viewport = self
        self.frame._render_owner = self
        self.light_source._render_owner = self
        self.border: SurroundingRectangle | None = None

    def init_data(self) -> None:
        super().init_data(length=6)
        self.data["point"][:] = [UL, DL, UR, DR, UR, DL]
        # An FBO texture has its origin at the lower-left, unlike image file data.
        self.data["im_coords"][:] = [
            (0, 1), (0, 0), (1, 1),
            (1, 0), (1, 1), (0, 0),
        ]
        self.data["opacity"][:] = self.opacity

    def init_points(self) -> None:
        self.set_width(self.viewport_width, stretch=True)
        self.set_height(self.viewport_height, stretch=True)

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
        self.camera.light_source = self.light_source
        # Preserve the vertical field of view and crop or extend horizontally
        # to match the render texture's aspect ratio.
        self.camera.resize_frame_shape(fixed_dimension=True)
        self.frame.make_shape_default()
        self.texture = self.camera.fbo.color_attachments[0]
        self.shader_wrapper = None
        self._data_has_changed = True

        # Camera construction binds the child FBO; leave the parent camera active.
        parent_camera.fbo.use()
        return self

    def get_source_viewport(self) -> Viewport:
        return self.source_viewport

    def is_render_source(self) -> bool:
        return self.source_viewport is self

    def sync_with_source(self) -> Viewport:
        source = self.get_source_viewport()
        if source is self:
            return self
        texture_changed = self.texture is not source.texture
        self.camera = source.camera
        self.texture = source.texture
        self.parent_camera = source.parent_camera
        self.frame = source.frame
        self.light_source = source.light_source
        self.mobjects = source.mobjects
        if texture_changed:
            self.shader_wrapper = None
            self._data_has_changed = True
        return self

    def render_world(self) -> None:
        source = self.get_source_viewport()
        if source is not self:
            source.render_world()
            return
        if self.camera is None:
            raise RuntimeError("The Viewport has not been added to a Scene")
        self.camera.capture(*self.mobjects)

    def update_world(self, dt: float = 0) -> None:
        source = self.get_source_viewport()
        if source is not self:
            source.update_world(dt)
            return
        self.frame.update(dt)
        self.light_source.update(dt)
        for mobject in self.mobjects:
            mobject.update(dt)

    def has_world_updaters(self) -> bool:
        source = self.get_source_viewport()
        if source is not self:
            return source.has_world_updaters()
        return any(
            mobject.has_updaters()
            for mobject in (
                self.frame,
                self.light_source,
                *self.mobjects,
            )
        )

    def add_border(self, buff: float = 0, **style) -> Viewport:
        self.remove_border()
        self.border = SurroundingRectangle(self, buff=buff, **style)
        Mobject.add(self, self.border)
        return self

    def remove_border(self) -> Viewport:
        if self.border is not None:
            Mobject.remove(self, self.border, recurse=False)
            self.border = None
        return self

    def set_submobjects(self, submobjects: list[Mobject]) -> Viewport:
        if self.submobjects == submobjects:
            return self
        Mobject.remove(self, *self.submobjects, recurse=False)
        Mobject.add(self, *submobjects)
        return self

    def add(self, *mobjects: Mobject) -> Viewport:
        source = self.get_source_viewport()
        if source is not self:
            source.add(*mobjects)
            return self
        self._add_owned_mobjects(*mobjects)
        return self

    def _add_owned_mobjects(self, *mobjects: Mobject) -> None:
        for mobject in mobjects:
            mobject._claim_render_owner(self)
            self.mobjects.append(mobject)

    def remove(self, *mobjects: Mobject) -> Viewport:
        source = self.get_source_viewport()
        if source is not self:
            source.remove(*mobjects)
            return self
        self._remove_owned_mobjects(*mobjects)
        return self

    def _remove_owned_mobjects(self, *mobjects: Mobject) -> None:
        to_remove = set(extract_mobject_family_members(mobjects))
        old_mobjects = list(self.mobjects)
        new_mobjects, changed = recursive_mobject_remove(
            self.mobjects,
            to_remove,
        )
        if not changed:
            return
        self.mobjects[:] = new_mobjects
        for mobject in old_mobjects:
            if mobject._render_owner is self:
                mobject._render_owner = None
        for mobject in self.mobjects:
            mobject._render_owner = self

    def clear(self) -> Viewport:
        source = self.get_source_viewport()
        if source is not self:
            source.clear()
            return self
        for mobject in self.mobjects:
            if mobject._render_owner is self:
                mobject._render_owner = None
        self.mobjects.clear()
        return self

    def get_mobjects(self) -> list[Mobject]:
        return list(self.get_source_viewport().mobjects)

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
        result.light_source = source.light_source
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
