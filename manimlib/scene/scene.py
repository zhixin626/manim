from __future__ import annotations

from collections import OrderedDict
import platform
import random
import inspect
import time
from functools import wraps
from contextlib import contextmanager
from contextlib import ExitStack

import numpy as np
from tqdm.auto import tqdm as ProgressDisplay
from pyglet.window import key as PygletWindowKeys

from manimlib.animation.animation import prepare_animation
from manimlib.animation.composition import AnimationGroup
from manimlib.animation.transform import Transform
from manimlib.camera.camera import Camera
from manimlib.camera.camera_frame import CameraFrame
from manimlib.config import manim_config
from manimlib.constants import FRAME_HEIGHT, FRAME_WIDTH
from manimlib.event_handler import EVENT_DISPATCHER
from manimlib.event_handler.event_type import EventType
from manimlib.logger import log
from manimlib.mobject.mobject import _AnimationBuilder
from manimlib.mobject.mobject import Group
from manimlib.mobject.mobject import Mobject
from manimlib.mobject.mobject import Point
from manimlib.mobject.types.viewport import Viewport
from manimlib.mobject.types.vectorized_mobject import VGroup
from manimlib.mobject.types.vectorized_mobject import VMobject
from manimlib.scene.scene_embed import InteractiveSceneEmbed
from manimlib.scene.scene_embed import CheckpointManager
from manimlib.scene.scene_file_writer import SceneFileWriter
from manimlib.utils.dict_ops import merge_dicts_recursively
from manimlib.utils.family_ops import extract_mobject_family_members
from manimlib.utils.family_ops import recursive_mobject_remove
from manimlib.utils.iterables import batch_by_property
from manimlib.utils.sounds import play_sound
from manimlib.utils.color import color_to_rgba
from manimlib.window import Window

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Callable, Iterable, TypeVar, Optional
    from manimlib.typing import Vect3

    T = TypeVar('T')

    from PIL.Image import Image

    from manimlib.animation.animation import Animation


# 鼠标在 Viewport 里时，按住这个键改为操作主镜头：Mac 是 command，其他系统没有这个键，用 ctrl
MAIN_FRAME_KEYS = (
    (PygletWindowKeys.LCOMMAND, PygletWindowKeys.RCOMMAND)
    if platform.system() == "Darwin" else
    (PygletWindowKeys.LCTRL, PygletWindowKeys.RCTRL)
)


class Scene(object):
    random_seed: int = 0
    pan_sensitivity: float = 0.5
    scroll_sensitivity: float = 20
    drag_to_pan: bool = True
    max_num_saved_states: int = 50
    default_camera_config: dict = dict()
    default_file_writer_config: dict = dict()
    samples = 0
    # Euler angles, in degrees
    default_frame_orientation = (0, 0)

    def __init__(
        self,
        window: Optional[Window] = None,
        camera_config: dict = dict(),
        file_writer_config: dict = dict(),
        skip_animations: bool = False,
        always_update_mobjects: bool = False,
        start_at_animation_number: int | None = None,
        end_at_animation_number: int | None = None,
        show_animation_progress: bool = False,
        leave_progress_bars: bool = False,
        preview_while_skipping: bool = True,
        preview_interval: float | None = 0.1,
        presenter_mode: bool = False,
        default_wait_time: float = 1.0,
    ):
        self.skip_animations = skip_animations
        self.always_update_mobjects = always_update_mobjects
        self.start_at_animation_number = start_at_animation_number
        self.end_at_animation_number = end_at_animation_number
        self.show_animation_progress = show_animation_progress
        self.leave_progress_bars = leave_progress_bars
        self.preview_while_skipping = preview_while_skipping
        # 跳过动画时多久画一帧预览（秒）：0 每个动画都画，None 不画；## 小节开头总会画一帧
        self.preview_interval = preview_interval
        self.last_preview_time = -np.inf
        self.presenter_mode = presenter_mode
        self.default_wait_time = default_wait_time

        self.camera_config = merge_dicts_recursively(
            manim_config.camera,         # Global default
            self.default_camera_config,  # Updated configuration that subclasses may specify
            camera_config,               # Updated configuration from instantiation
        )
        self.file_writer_config = merge_dicts_recursively(
            manim_config.file_writer,
            self.default_file_writer_config,
            file_writer_config,
        )

        self.window = window
        if self.window:
            self.window.init_for_scene(self)
            # Make sure camera and Pyglet window sync
            self.camera_config["fps"] = 30

        # Core state of the scene
        self.camera: Camera = Camera(
            window=self.window,
            samples=self.samples,
            **self.camera_config
        )
        self.frame: CameraFrame = self.camera.frame
        self.frame.reorient(*self.default_frame_orientation)
        self.frame.make_orientation_default()

        self.file_writer = SceneFileWriter(self, **self.file_writer_config)
        self.mobjects: list[Mobject] = []
        self.camera.frame.render_owner = self
        self.viewports: list[Mobject] = []
        self.render_groups: list[Mobject] = []
        self.render_groups_dirty = True
        self.id_to_mobject_map: dict[int, Mobject] = dict()
        self.num_plays: int = 0
        self.time: float = 0
        self.skip_time: float = 0
        self.original_skipping_status: bool = self.skip_animations
        self.undo_stack = []
        self.redo_stack = []
        # -se 时 ## 小节开头存的档：{"## 标题": (场景状态, 变量快照)}，进 embed 后登记成 checkpoint
        self.section_checkpoints: dict[str, tuple] = dict()

        if self.start_at_animation_number is not None:
            self.skip_animations = True
        if self.file_writer.has_progress_display():
            self.show_animation_progress = False

        # Items associated with interaction
        self.mouse_point = Point()
        self.mouse_drag_point = Point()
        # 拖动、按住 d/f 移动鼠标这类连续操作，开始时锁定作用的世界，鼠标移出 viewport 也不换
        self.drag_frame_target: tuple[CameraFrame, Viewport | None] | None = None
        self.key_pan_frame_target: tuple[CameraFrame, Viewport | None] | None = None
        self.hold_on_wait = self.presenter_mode
        self.quit_interaction = False

        # Much nicer to work with deterministic scenes
        if self.random_seed is not None:
            random.seed(self.random_seed)
            np.random.seed(self.random_seed)

    def __str__(self) -> str:
        return self.__class__.__name__

    def get_window(self) -> Window | None:
        return self.window

    def run(self) -> None:
        self.virtual_animation_start_time: float = 0
        self.real_animation_start_time: float = time.time()
        self.file_writer.begin()

        self.setup()
        try:
            self.construct()
            self.interact()
        except EndScene:
            pass
        except KeyboardInterrupt:
            # Get rid keyboard interupt symbols
            print("", end="\r")
            self.file_writer.ended_with_interrupt = True
        self.tear_down()

    def setup(self) -> None:
        """
        This is meant to be implement by any scenes which
        are comonly subclassed, and have some common setup
        involved before the construct method is called.
        """
        pass

    def construct(self) -> None:
        # Where all the animation happens
        # To be implemented in subclasses
        pass

    def tear_down(self) -> None:
        self.stop_skipping()
        self.file_writer.finish()
        if self.window:
            self.window.destroy()
            self.window = None

    def interact(self) -> None:
        """
        If there is a window, enter a loop
        which updates the frame while under
        the hood calling the pyglet event loop
        """
        if self.window is None:
            return
        log.info(
            "\nTips: Using the keys `d`, `f`, or `z` " +
            "you can interact with the scene. " +
            "Press `command + q` or `esc` to quit"
        )
        self.skip_animations = False
        while not self.is_window_closing():
            self.update_frame(1 / self.camera.fps)

    def embed(
        self,
        close_scene_on_exit: bool = True,
        show_animation_progress: bool = False,
    ) -> None:
        if not self.window:
            # Embed is only relevant for interactive development with a Window
            return
        self.show_animation_progress = show_animation_progress
        self.stop_skipping()
        self.update_frame(force_draw=True)

        InteractiveSceneEmbed(self).launch()

        # End scene when exiting an embed
        if close_scene_on_exit:
            raise EndScene()

    # Only these methods should touch the camera

    def get_image(self) -> Image:
        self.render_viewports()
        if self.window is not None:
            self.camera.use_window_fbo(False)
            self.camera.capture(*self.get_render_groups())
        image = self.camera.get_image()
        if self.window is not None:
            self.camera.use_window_fbo(True)
        return image

    def show(self) -> None:
        self.update_frame(force_draw=True)
        self.get_image().show()

    def update_frame(self, dt: float = 0, force_draw: bool = False, event_only: bool = False) -> None:
        """event_only：这一帧只是交互模式下的鼠标、键盘事件触发的，没有 updater 的 viewport 不用重画。"""
        if self.window and dt == 0 and not force_draw and not self.window.has_undrawn_event():
            # 交互模式下空闲：时间没走、窗口也没有新事件，画面不会变，
            # 就不跑 updater、不渲染，只处理窗口事件
            if self.is_window_closing():
                raise EndScene()
            self.window._window.dispatch_events()
            return

        self.increment_time(dt)
        self.update_mobjects(dt)
        if self.skip_animations and not force_draw:
            return

        if self.is_window_closing():
            raise EndScene()

        self.render_viewports(only_if_changed=event_only)
        self.camera.capture(*self.get_render_groups())

        if self.window and not self.skip_animations:
            vt = self.time - self.virtual_animation_start_time
            rt = time.time() - self.real_animation_start_time
            time.sleep(max(vt - rt, 0))

    def emit_frame(self) -> None:
        if not self.skip_animations:
            self.file_writer.write_frame(self.camera)

    # Related to updating

    def update_mobjects(self, dt: float) -> None:
        self.frame.update(dt)
        for mobject in self.mobjects:
            mobject.update(dt)
        for viewport in self.viewports:
            viewport.update_world(dt)

    def should_update_mobjects(self) -> bool:
        return self.always_update_mobjects or any(
            mobject.has_updaters()
            for mobject in (
                self.frame,
                *self.mobjects,
            )
        ) or any(
            viewport.has_world_updaters()
            for viewport in self.viewports
        )

    # Related to time

    def get_time(self) -> float:
        return self.time

    def increment_time(self, dt: float) -> None:
        self.time += dt

    # Related to internal mobject organization

    def get_top_level_mobjects(self) -> list[Mobject]:
        # Return only those which are not in the family
        # of another mobject from the scene
        mobjects = self.get_mobjects()
        families = [m.get_family() for m in mobjects]

        def is_top_level(mobject):
            num_families = sum([
                (mobject in family)
                for family in families
            ])
            return num_families == 1
        return list(filter(is_top_level, mobjects))

    def get_mobject_family_members(self) -> list[Mobject]:
        return extract_mobject_family_members(self.mobjects)

    def get_render_groups(self) -> list[Mobject]:
        if self.render_groups_dirty:
            self.assemble_render_groups()
            self.render_groups_dirty = False
        return self.render_groups

    def assemble_render_groups(self):
        """
        Rendering can be more efficient when mobjects of the
        same type are grouped together, so this function creates
        Groups of all clusters of adjacent Mobjects in the scene
        """
        batches = batch_by_property(
            self.mobjects,
            lambda m: str(type(m)) + str(m.get_shader_wrapper(self.camera.ctx).get_id()) + str(m.z_index)
        )

        for group in self.render_groups:
            group.clear()
        self.render_groups = [
            batch[0].get_group_class()(*batch)
            for batch, key in batches
        ]

    @staticmethod
    def affects_mobject_list(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(self, *args, **kwargs):
            func(self, *args, **kwargs)
            self._refresh_viewports()
            # 物体列表一变就重新分组太费时间（跳过动画时 add/remove 成千上万次），画之前再分
            self.render_groups_dirty = True
            return self
        return wrapper

    @staticmethod
    def _split_mixed_owner_groups(mobjects, skip_displayed: bool = False, inside_mixed: bool = False) -> list[Mobject]:
        """
        把 MixedOwnerGroup 拆成成员，让每个成员交给自己的 owner。
        skip_displayed：添加时，拆出来的成员如果已经是别的显示中物体的子物体，就不再单独添加。
        否则 add 会先把它从父物体里移走，父物体被换成剩下的子物体，自己的点就丢了
        （比如 AnimationGroup 里动 NumberLine 的一个数字，数轴的线会消失）。
        """
        result = []
        for mobject in mobjects:
            if mobject.unifies_render_owner:
                if not (skip_displayed and inside_mixed and Scene._is_displayed_submobject(mobject)):
                    result.append(mobject)
            else:
                result.extend(Scene._split_mixed_owner_groups(mobject.submobjects, skip_displayed, True))
        return result

    @staticmethod
    def _is_displayed_submobject(mobject: Mobject) -> bool:
        """mobject 是不是它的 owner 正在显示的某个物体的子物体（自己不是顶层）。"""
        owner = mobject.get_render_owner()
        if owner is None:
            return False
        return any(
            top is not mobject and mobject in top.get_family()
            for top in owner.mobjects
        )

    def own(self, *mobjects: Mobject) -> Self:
        for mobject in mobjects:
            current_owner = mobject.get_render_owner()
            if current_owner is self:
                continue
            if current_owner is not None:
                current_owner.remove(mobject)
            mobject.set_render_owner(self)
        return self

    @affects_mobject_list
    def add(self, *new_mobjects: Mobject):
        """
        Mobjects will be displayed, from background to
        foreground in the order with which they are added.
        """
        new_mobjects = self._split_mixed_owner_groups(new_mobjects, skip_displayed=True)
        self.remove(*new_mobjects)
        for mobject in new_mobjects:
            owner = mobject.get_render_owner()

            if owner is None or owner is self:
                mobject.set_render_owner(self)
                self.mobjects.append(mobject)
            else:
                owner.add(mobject)

        # Reorder based on z_index
        id_to_scene_order = {id(m): idx for idx, m in enumerate(self.mobjects)}
        self.mobjects.sort(key=lambda m: (m.z_index, id_to_scene_order[id(m)]))

        self.id_to_mobject_map.update({
            id(sm): sm
            for m in new_mobjects
            for sm in m.get_family()
        })
        return self

    def _activate_viewport(self, viewport: Viewport) -> None:
        source = viewport.get_source_viewport()
        source.attach_to_camera(self.camera)
        source.scene = self
        viewport.sync_with_source()

    def _refresh_viewports(self) -> None:
        # 维护当前有哪些 Viewport 内部世界需要参与每一帧
        displayed_viewports = list(dict.fromkeys(
            member
            for mobject in self.mobjects
            for member in mobject.get_family()
            if isinstance(member, Viewport)
        ))
        sources = list(dict.fromkeys(
            viewport.get_source_viewport()
            for viewport in displayed_viewports
        ))
        for source in self.viewports:
            if source not in sources and source.scene is self:
                source.scene = None
        for viewport in displayed_viewports:
            self._activate_viewport(viewport)
        self.viewports = sources

    def render_viewports(self, only_if_changed: bool = False) -> None:
        for viewport in self.viewports:
            viewport.render_world(only_if_changed=only_if_changed)

    def add_mobjects_among(self, values: Iterable):
        """
        This is meant mostly for quick prototyping,
        e.g. to add all mobjects defined up to a point,
        call self.add_mobjects_among(locals().values())
        """
        self.add(*filter(
            lambda m: isinstance(m, Mobject),
            values
        ))
        return self

    def _remove_owned_mobjects(self, *mobjects: Mobject) -> None:
        to_remove = set(extract_mobject_family_members(mobjects))
        self.mobjects, changed = recursive_mobject_remove(
            self.mobjects,
            to_remove,
        )
        if changed:
            for mobject in self.mobjects:
                if mobject.render_owner is not self:
                    mobject.set_render_owner(self)
        # 离开场景的物体回到未分配状态，之后可以放进任何容器或 viewport。
        # Viewport 不这样做：own 过的物体移除后仍记得自己属于哪个 viewport。
        released = [m for m in to_remove if m.render_owner is self]
        if released:
            displayed = set(extract_mobject_family_members(self.mobjects))
            for mobject in released:
                if mobject not in displayed:
                    mobject.render_owner = None

    @affects_mobject_list
    def replace(self, mobject: Mobject, *replacements: Mobject):
        if mobject in self.mobjects:
            index = self.mobjects.index(mobject)
            self._remove_owned_mobjects(mobject)
            for replacement in replacements:
                replacement.set_render_owner(self)
            self.mobjects[index:index] = replacements
        return self

    @affects_mobject_list
    def remove(self, *mobjects_to_remove: Mobject):
        """
        Removes anything in mobjects from scenes mobject list, but in the event that one
        of the items to be removed is a member of the family of an item in mobject_list,
        the other family members are added back into the list.

        For example, if the scene includes Group(m1, m2, m3), and we call scene.remove(m1),
        the desired behavior is for the scene to then include m2 and m3 (ungrouped).
        """
        mobjects_to_remove = self._split_mixed_owner_groups(mobjects_to_remove)
        owner_to_mobjects = {}
        for mobject in mobjects_to_remove:
            owner = mobject.get_render_owner()
            if owner is None:
                owner = self
            if owner not in owner_to_mobjects:
                owner_to_mobjects[owner] = []
            owner_to_mobjects[owner].append(mobject)
        for owner, mobjects in owner_to_mobjects.items():
            owner._remove_owned_mobjects(*mobjects)

    @affects_mobject_list
    def remove_all_except(self, *mobjects_to_keep : Mobject):
        self.clear()
        self.add(*mobjects_to_keep)

    def bring_to_front(self, *mobjects: Mobject):
        self.add(*mobjects)
        return self

    @affects_mobject_list
    def bring_to_back(self, *mobjects: Mobject):
        self.remove(*mobjects)
        for mobject in mobjects:
            mobject.set_render_owner(self)
        self.mobjects = list(mobjects) + self.mobjects
        return self

    @affects_mobject_list
    def clear(self):
        self.mobjects = []
        for viewport in self.viewports:
            if viewport.scene is self:
                viewport.scene = None
        self.viewports = []
        return self

    def get_mobjects(self) -> list[Mobject]:
        return list(self.mobjects)

    def get_active_mobjects(self) -> list[Mobject]:
        return [self.frame, *self.mobjects]

    def get_mobject_copies(self) -> list[Mobject]:
        return [m.copy() for m in self.mobjects]

    def point_to_mobject(
        self,
        point: np.ndarray,
        search_set: Iterable[Mobject] | None = None,
        buff: float = 0
    ) -> Mobject | None:
        """
        E.g. if clicking on the scene, this returns the top layer mobject
        under a given point
        """
        if search_set is None:
            search_set = self.mobjects
        for mobject in reversed(search_set):
            if mobject.is_point_touching(point, buff=buff):
                return mobject
        return None

    def get_group(self, *mobjects):
        if all(isinstance(m, VMobject) for m in mobjects):
            return VGroup(*mobjects)
        else:
            return Group(*mobjects)

    def id_to_mobject(self, id_value):
        return self.id_to_mobject_map[id_value]

    def ids_to_group(self, *id_values):
        return self.get_group(*filter(
            lambda x: x is not None,
            map(self.id_to_mobject, id_values)
        ))

    def i2g(self, *id_values):
        return self.ids_to_group(*id_values)

    def i2m(self, id_value):
        return self.id_to_mobject(id_value)

    # Related to skipping

    def update_skipping_status(self) -> None:
        if self.start_at_animation_number is not None:
            if self.num_plays == self.start_at_animation_number:
                self.skip_time = self.time
                if not self.original_skipping_status:
                    self.stop_skipping()
        if self.end_at_animation_number is not None:
            if self.num_plays >= self.end_at_animation_number:
                raise EndScene()

    def stop_skipping(self) -> None:
        self.virtual_animation_start_time = self.time
        self.real_animation_start_time = time.time()
        self.skip_animations = False

    # Methods associated with running animations

    def get_time_progression(
        self,
        run_time: float,
        n_iterations: int | None = None,
        desc: str = "",
        override_skip_animations: bool = False
    ) -> list[float] | np.ndarray | ProgressDisplay:
        if self.skip_animations and not override_skip_animations:
            return [run_time]

        times = np.arange(0, run_time, 1 / self.camera.fps) + 1 / self.camera.fps

        self.file_writer.set_progress_display_description(sub_desc=desc)

        if self.show_animation_progress:
            return ProgressDisplay(
                times,
                total=n_iterations,
                leave=self.leave_progress_bars,
                ascii=True if platform.system() == 'Windows' else None,
                desc=desc,
                bar_format="{l_bar} {n_fmt:3}/{total_fmt:3} {rate_fmt}{postfix}",
            )
        else:
            return times

    def get_run_time(self, animations: Iterable[Animation]) -> float:
        return np.max([animation.get_run_time() for animation in animations])

    def get_animation_time_progression(
        self,
        animations: Iterable[Animation]
    ) -> list[float] | np.ndarray | ProgressDisplay:
        animations = list(animations)
        run_time = self.get_run_time(animations)
        description = f"{self.num_plays} {animations[0]}"
        if len(animations) > 1:
            description += ", etc."
        time_progression = self.get_time_progression(run_time, desc=description)
        return time_progression

    def get_wait_time_progression(
        self,
        duration: float,
        stop_condition: Callable[[], bool] | None = None
    ) -> list[float] | np.ndarray | ProgressDisplay:
        kw = {"desc": f"{self.num_plays} Waiting"}
        if stop_condition is not None:
            kw["n_iterations"] = -1  # So it doesn't show % progress
            kw["override_skip_animations"] = True
        return self.get_time_progression(duration, **kw)

    def pre_play(self):
        if self.presenter_mode and self.num_plays == 0:
            self.hold_loop()

        self.update_skipping_status()

        if not self.skip_animations:
            self.file_writer.begin_animation()

        if self.window:
            self.virtual_animation_start_time = self.time
            self.real_animation_start_time = time.time()

    def post_play(self):
        if not self.skip_animations:
            self.file_writer.end_animation()

        if self.preview_while_skipping and self.skip_animations and self.window is not None:
            self.preview_skipped_frame()

        self.num_plays += 1

    def preview_skipped_frame(self, force: bool = False) -> None:
        """
        跳过动画时画一帧预览（画面停在刚播完的那个动画的最后一帧）。
        每个动画都画太慢（渲染 + 等屏幕刷新），所以最多每 preview_interval 秒画一帧；
        没到时间就只处理窗口事件，跳过的时候窗口也不会卡住。force 时一定画（## 小节开头）。
        """
        if self.window is None:
            return
        now = time.time()
        interval = self.preview_interval
        if force or (interval is not None and now - self.last_preview_time >= interval):
            self.update_frame(dt=0, force_draw=True)
            self.last_preview_time = time.time()
        else:
            self.window._window.dispatch_events()

    def begin_animations(self, animations: Iterable[Animation]) -> None:
        active_mobjects = self.get_active_mobjects()

        for viewport in self.viewports:
            active_mobjects.extend(viewport.get_active_mobjects())

        all_mobjects = set(
            extract_mobject_family_members(active_mobjects)
        )
        for animation in animations:
            animation.begin()
            # Anything animated that's not already in the
            # scene gets added to the scene.
            for mobject in self.get_mobjects_to_display(animation):
                if mobject not in all_mobjects:
                    self.add(mobject)
                    all_mobjects = all_mobjects.union(mobject.get_family())

    @staticmethod
    def get_mobjects_to_display(animation: Animation) -> list[Mobject]:
        """
        动画开始时要加进场景的物体。AnimationGroup 自己打包的组不加，展开成各个子动画的物体：
        加这个组会先把组里已在显示的子物体移走，父物体被换成剩下的子物体、自己的点丢失
        （比如动 NumberLine 的一个数字时，数轴的线消失）。
        """
        if getattr(animation, "packs_mobjects", False):
            return [
                mobject
                for sub_animation in animation.animations
                for mobject in Scene.get_mobjects_to_display(sub_animation)
            ]
        return [animation.mobject]

    def progress_through_animations(self, animations: Iterable[Animation]) -> None:
        last_t = 0
        for t in self.get_animation_time_progression(animations):
            dt = t - last_t
            last_t = t
            for animation in animations:
                animation.update_mobjects(dt)
                alpha = t / animation.run_time
                animation.interpolate(alpha)
            self.update_frame(dt)
            self.emit_frame()

    def finish_animations(self, animations: Iterable[Animation]) -> None:
        for animation in animations:
            animation.finish()
            animation.clean_up_from_scene(self)
        # Note that the passage of time during the animation, including
        # for the case of skipped animations, is handled by update_frame
        self.update_mobjects(0)

    @affects_mobject_list
    def play(
        self,
        *proto_animations: Animation | _AnimationBuilder,
        run_time: float | None = None,
        rate_func: Callable[[float], float] | None = None,
        lag_ratio: float | None = None,
    ) -> None:
        if len(proto_animations) == 0:
            log.warning("Called Scene.play with no animations")
            return
        animations = list(map(prepare_animation, proto_animations))
        for anim in animations:
            anim.update_rate_info(run_time, rate_func, lag_ratio)
        self.pre_play()
        self.begin_animations(animations)
        self.progress_through_animations(animations)
        self.finish_animations(animations)
        self.post_play()

    def wait(
        self,
        duration: Optional[float] = None,
        stop_condition: Callable[[], bool] = None,
        note: str = None,
        ignore_presenter_mode: bool = False
    ):
        if duration is None:
            duration = self.default_wait_time
        self.pre_play()
        self.update_mobjects(dt=0)  # Any problems with this?
        if self.presenter_mode and not self.skip_animations and not ignore_presenter_mode:
            if note:
                log.info(note)
            self.hold_loop()
        else:
            time_progression = self.get_wait_time_progression(duration, stop_condition)
            last_t = 0
            for t in time_progression:
                dt = t - last_t
                last_t = t
                self.update_frame(dt)
                self.emit_frame()
                if stop_condition is not None and stop_condition():
                    break
        self.post_play()

    def hold_loop(self):
        while self.hold_on_wait:
            self.update_frame(dt=1 / self.camera.fps)
        self.hold_on_wait = True

    def wait_until(
        self,
        stop_condition: Callable[[], bool],
        max_time: float = 60
    ):
        self.wait(max_time, stop_condition=stop_condition)

    def force_skipping(self):
        self.original_skipping_status = self.skip_animations
        self.skip_animations = True
        return self

    def revert_to_original_skipping_status(self):
        if hasattr(self, "original_skipping_status"):
            self.skip_animations = self.original_skipping_status
        return self

    def add_sound(
        self,
        sound_file: str,
        time_offset: float = 0,
        gain: float | None = None,
        gain_to_background: float | None = None
    ):
        if self.skip_animations:
            return
        time = self.get_time() + time_offset
        self.file_writer.add_sound(sound_file, time, gain, gain_to_background)

    # Helpers for interactive development

    def get_state(self) -> SceneState:
        return SceneState(self)

    @affects_mobject_list
    def restore_state(self, scene_state: SceneState):
        scene_state.restore_scene(self)

    def rewind(self, scene_state: SceneState) -> None:
        """
        在场景里直接回到之前用 get_state() 存下的画面（硬切）。
        和 restore_state 的区别：不把 time、num_plays 倒回去，
        否则正式渲染时音效时间点、updater 的 dt 和 -n 的动画计数都会乱。
        """
        time, num_plays = self.time, self.num_plays
        self.restore_state(scene_state)
        self.time, self.num_plays = time, num_plays

    def mark_section(self, key: str, namespace: dict | None = None) -> None:
        """
        ## 小节开头存档，-se 时由 extract_scene.mark_key_sections 自动插入。
        进 embed 后：粘贴以这行 ## 开头的代码块再 checkpoint_paste() 会先回到这里；goto("标题") 只回到这里。
        跳过动画时顺便画一帧预览（上一节的最后一帧）。
        """
        from manimlib.scene.variable_snapshot import VariableSnapshot
        snapshot = None
        if namespace is not None:
            # 交互界面的变量 = 模块全局 + construct 的局部变量；只记局部的话，
            # 回溯时 WHITE、PI 这些全局名字会被当成"之后才出现的变量"删掉
            caller_globals = inspect.currentframe().f_back.f_globals
            snapshot = VariableSnapshot({**caller_globals, **namespace}, self)
        self.section_checkpoints[key] = (self.get_state(), snapshot)
        if self.skip_animations:
            self.preview_skipped_frame(force=True)

    def get_states(self) -> None:
        """打印存着的检查点（交互界面里也可以直接输入 states）。"""
        manager = getattr(self, "checkpoint_manager", None)
        if manager is not None:
            print(manager.describe(self))
        elif self.section_checkpoints:
            print("\n".join(self.section_checkpoints))
        else:
            print("还没有检查点")

    def save_state(self) -> None:
        state = self.get_state()
        if self.undo_stack and state.mobjects_match(self.undo_stack[-1]):
            return
        self.redo_stack = []
        self.undo_stack.append(state)
        if len(self.undo_stack) > self.max_num_saved_states:
            self.undo_stack.pop(0)

    def undo(self):
        if self.undo_stack:
            self.redo_stack.append(self.get_state())
            self.restore_state(self.undo_stack.pop())

    def redo(self):
        if self.redo_stack:
            self.undo_stack.append(self.get_state())
            self.restore_state(self.redo_stack.pop())

    @contextmanager
    def temp_skip(self):
        prev_status = self.skip_animations
        self.skip_animations = True
        try:
            yield
        finally:
            if not prev_status:
                self.stop_skipping()

    @contextmanager
    def temp_progress_bar(self):
        prev_progress = self.show_animation_progress
        self.show_animation_progress = True
        try:
            yield
        finally:
            self.show_animation_progress = prev_progress

    @contextmanager
    def temp_record(self, fps: float | None = None):
        previous_fps = self.camera.fps
        if fps is not None:
            self.camera.fps = fps
            self.camera_config["fps"] = fps
        self.camera.use_window_fbo(False)
        self.file_writer.begin_insert()
        try:
            yield
        finally:
            self.file_writer.end_insert()
            self.camera.use_window_fbo(True)
            self.camera.fps = previous_fps
            self.camera_config["fps"] = previous_fps

    def temp_config_change(
        self,
        skip=False,
        record=False,
        progress_bar=False,
        fps: float | None = None,
    ):
        stack = ExitStack()
        if skip:
            stack.enter_context(self.temp_skip())
        if record:
            stack.enter_context(self.temp_record(fps=fps))
        if progress_bar:
            stack.enter_context(self.temp_progress_bar())
        return stack

    def is_window_closing(self):
        return self.window and (self.window.is_closing or self.quit_interaction)

    # Event handling
    def _project_point_to_screen(self, point: Vect3) -> np.ndarray:
        frame_point = self.frame.to_fixed_frame_point(point)
        z_factor = self.frame.get_scale() / self.frame.get_focal_distance()
        perspective = 1 - z_factor * frame_point[2]
        if np.isclose(perspective, 0):
            return frame_point
        return frame_point / perspective

    def _get_viewport_screen_points(self, viewport: Viewport) -> np.ndarray:
        points = viewport.get_points()
        if viewport.is_fixed_in_frame():
            return points
        return np.array([
            self._project_point_to_screen(point)
            for point in points
        ])

    @staticmethod
    def _point_in_screen_triangle(
        point: np.ndarray,
        triangle: np.ndarray,
    ) -> bool:
        p = point[:2]
        a, b, c = triangle[:, :2]

        def cross(v1, v2):
            return v1[0] * v2[1] - v1[1] * v2[0]

        signs = np.array([
            cross(b - a, p - a),
            cross(c - b, p - b),
            cross(a - c, p - c),
        ])
        return bool(np.all(signs >= -1e-8) or np.all(signs <= 1e-8))

    def get_viewport_at_point(self, point: Vect3) -> Viewport | None:
        screen_point = self._project_point_to_screen(point)
        displayed_viewports = list(dict.fromkeys(
            member
            for mobject in self.mobjects
            for member in mobject.get_family()
            if isinstance(member, Viewport)
        ))
        for viewport in reversed(displayed_viewports):
            points = self._get_viewport_screen_points(viewport)
            if any(
                self._point_in_screen_triangle(screen_point, triangle)
                for triangle in (points[:3], points[3:6])
            ):
                return viewport
        return None

    def _point_to_viewport_coordinates(
        self,
        point: Vect3,
        viewport: Viewport,
    ) -> np.ndarray:
        screen_point = self._project_point_to_screen(point)
        upper_left, lower_left, upper_right = (
            self._get_viewport_screen_points(viewport)[:3]
        )
        basis = np.column_stack([
            (upper_right - upper_left)[:2],
            (lower_left - upper_left)[:2],
        ])
        horizontal, vertical = np.linalg.solve(
            basis,
            (screen_point - upper_left)[:2],
        )
        viewport_coordinates = np.array([
            2 * horizontal - 1,
            1 - 2 * vertical,
            0,
        ])
        visible_width, visible_height = viewport.get_crop_factors()
        return viewport_coordinates * np.array([
            visible_width,
            visible_height,
            1,
        ])

    def _point_to_viewport_frame(
        self,
        point: Vect3,
        viewport: Viewport,
    ) -> np.ndarray:
        frame = viewport.get_source_viewport().frame
        coordinates = self._point_to_viewport_coordinates(point, viewport)
        frame_scale = frame.get_scale()
        fixed_point = coordinates * np.array([
            0.5 * frame.get_width() / frame_scale,
            0.5 * frame.get_height() / frame_scale,
            0,
        ])
        return frame.from_fixed_frame_point(fixed_point)

    def get_frame_at_point(
        self,
        point: Vect3,
    ) -> tuple[CameraFrame, Viewport | None]:
        if self.window is not None and any(
            self.window.is_key_pressed(key)
            for key in MAIN_FRAME_KEYS
        ):
            return self.frame, None
        viewport = self.get_viewport_at_point(point)
        if viewport is None:
            return self.frame, None
        return viewport.get_source_viewport().frame, viewport

    def get_key_pan_symbols(self) -> tuple[int, int]:
        """按住后移动鼠标就转视角（d）、平移镜头（f）的两个键。"""
        return (
            ord(manim_config.key_bindings.pan_3d),
            ord(manim_config.key_bindings.pan),
        )

    def _get_frame_pan_delta(
        self,
        point: Vect3,
        d_point: Vect3,
        viewport: Viewport | None,
    ) -> np.ndarray:
        if viewport is None:
            return d_point
        return (
            self._point_to_viewport_frame(point, viewport)
            - self._point_to_viewport_frame(point - d_point, viewport)
        )

    def _get_frame_rotation_delta(
        self,
        point: Vect3,
        d_point: Vect3,
        viewport: Viewport | None,
    ) -> np.ndarray:
        if viewport is None:
            return self.frame.to_fixed_frame_point(d_point, relative=True)
        coordinate_delta = (
            self._point_to_viewport_coordinates(point, viewport)
            - self._point_to_viewport_coordinates(point - d_point, viewport)
        )
        return 0.5 * coordinate_delta * np.array([
            FRAME_WIDTH,
            FRAME_HEIGHT,
            0,
        ])

    def set_floor_plane(self, plane: str = "xy"):
        if plane == "xy":
            self.frame.set_euler_axes("zxz")
        elif plane == "xz":
            self.frame.set_euler_axes("zxy")
        else:
            raise Exception("Only `xz` and `xy` are valid floor planes")

    def on_mouse_motion(
        self,
        point: Vect3,
        d_point: Vect3
    ) -> None:
        assert self.window is not None
        self.mouse_point.move_to(point)

        event_data = {"point": point, "d_point": d_point}
        propagate_event = EVENT_DISPATCHER.dispatch(EventType.MouseMotionEvent, **event_data)
        if propagate_event is not None and propagate_event is False:
            return

        frame, viewport = self.key_pan_frame_target or self.get_frame_at_point(point)
        # Handle perspective changes
        if self.window.is_key_pressed(ord(manim_config.key_bindings.pan_3d)):
            ff_d_point = self._get_frame_rotation_delta(
                point,
                d_point,
                viewport,
            )
            ff_d_point *= self.pan_sensitivity
            # 地面是这个镜头的工作平面（frame.set_work_plane，command + f 切回世界 xy）
            frame.drag_euler_angles(dtheta=-ff_d_point[0], dphi=ff_d_point[1])
        # Handle frame movements
        elif self.window.is_key_pressed(ord(manim_config.key_bindings.pan)):
            frame.shift(-self._get_frame_pan_delta(point, d_point, viewport))

    def on_mouse_drag(
        self,
        point: Vect3,
        d_point: Vect3,
        buttons: int,
        modifiers: int
    ) -> None:
        self.mouse_drag_point.move_to(point)
        if self.drag_to_pan:
            frame, viewport = self.drag_frame_target or self.get_frame_at_point(point)
            frame.shift(-self._get_frame_pan_delta(point, d_point, viewport))

        event_data = {"point": point, "d_point": d_point, "buttons": buttons, "modifiers": modifiers}
        propagate_event = EVENT_DISPATCHER.dispatch(EventType.MouseDragEvent, **event_data)
        if propagate_event is not None and propagate_event is False:
            return

    def on_mouse_press(
        self,
        point: Vect3,
        button: int,
        mods: int
    ) -> None:
        self.mouse_drag_point.move_to(point)
        self.drag_frame_target = self.get_frame_at_point(point)  # 从哪个世界开始拖，松开前一直拖它
        event_data = {"point": point, "button": button, "mods": mods}
        propagate_event = EVENT_DISPATCHER.dispatch(EventType.MousePressEvent, **event_data)
        if propagate_event is not None and propagate_event is False:
            return

    def on_mouse_release(
        self,
        point: Vect3,
        button: int,
        mods: int
    ) -> None:
        self.drag_frame_target = None
        event_data = {"point": point, "button": button, "mods": mods}
        propagate_event = EVENT_DISPATCHER.dispatch(EventType.MouseReleaseEvent, **event_data)
        if propagate_event is not None and propagate_event is False:
            return

    def on_mouse_scroll(
        self,
        point: Vect3,
        offset: Vect3,
        x_pixel_offset: float,
        y_pixel_offset: float
    ) -> None:
        event_data = {"point": point, "offset": offset}
        propagate_event = EVENT_DISPATCHER.dispatch(EventType.MouseScrollEvent, **event_data)
        if propagate_event is not None and propagate_event is False:
            return

        frame, viewport = self.get_frame_at_point(point)
        about_point = (
            point
            if viewport is None
            else self._point_to_viewport_frame(point, viewport)
        )
        rel_offset = y_pixel_offset / self.camera.get_pixel_height()
        frame.scale(
            1 - self.scroll_sensitivity * rel_offset,
            about_point=about_point,
        )

    def on_key_release(
        self,
        symbol: int,
        modifiers: int
    ) -> None:
        if symbol in self.get_key_pan_symbols():
            self.key_pan_frame_target = None
        event_data = {"symbol": symbol, "modifiers": modifiers}
        propagate_event = EVENT_DISPATCHER.dispatch(EventType.KeyReleaseEvent, **event_data)
        if propagate_event is not None and propagate_event is False:
            return

    def on_key_press(
        self,
        symbol: int,
        modifiers: int
    ) -> None:
        try:
            char = chr(symbol)
        except OverflowError:
            log.warning("The value of the pressed key is too large.")
            return

        if symbol in self.get_key_pan_symbols() and self.key_pan_frame_target is None:
            # 按下 d/f 时鼠标在哪个世界，松开前移动鼠标都转、移那个世界的镜头
            self.key_pan_frame_target = self.get_frame_at_point(self.mouse_point.get_center())
        event_data = {"symbol": symbol, "modifiers": modifiers}
        propagate_event = EVENT_DISPATCHER.dispatch(EventType.KeyPressEvent, **event_data)
        if propagate_event is not None and propagate_event is False:
            return

        if char == manim_config.key_bindings.reset:
            frame, _ = self.get_frame_at_point(
                self.mouse_point.get_center()
            )
            # 设了工作平面就正对它，否则回默认状态
            self.play(Transform(frame, frame.get_reset_target()))
        elif char == "z" and (modifiers & (PygletWindowKeys.MOD_COMMAND | PygletWindowKeys.MOD_CTRL)):
            self.undo()
        elif char == "z" and (modifiers & (PygletWindowKeys.MOD_COMMAND | PygletWindowKeys.MOD_CTRL | PygletWindowKeys.MOD_SHIFT)):
            self.redo()
        # command + q
        elif char == manim_config.key_bindings.quit and (modifiers & (PygletWindowKeys.MOD_COMMAND | PygletWindowKeys.MOD_CTRL)):
            self.quit_interaction = True
        # Space or right arrow
        elif char == " " or symbol == PygletWindowKeys.RIGHT:
            self.hold_on_wait = False

    def on_resize(self, width: int, height: int) -> None:
        pass

    def on_show(self) -> None:
        pass

    def on_hide(self) -> None:
        pass

    def on_close(self) -> None:
        pass

    def focus(self) -> None:
        """
        Puts focus on the ManimGL window.
        """
        if not self.window:
            return
        self.window.focus()

    def set_background_color(self, background_color, background_opacity=1) -> None:
        self.camera.background_rgba = list(color_to_rgba(
            background_color, background_opacity
        ))


def _extra_attributes_match(mobject: Mobject, mobject_copy: Mobject) -> bool:
    """
    looks_identical 只比较有点的物体的点数据；快照沿用旧副本前，还要确认 updater、是否暂停、z_index、
    stroke_behind、font_size 也没变。没有点的物体（ValueTracker 的数值就在 uniforms 里）比较 uniforms
    """
    return all(
        sm.updaters == sm_copy.updaters
        and sm.updating_suspended == sm_copy.updating_suspended
        and (sm.has_points() or _uniforms_match(sm, sm_copy))
        and sm.z_index == sm_copy.z_index
        and getattr(sm, "stroke_behind", None) == getattr(sm_copy, "stroke_behind", None)
        and getattr(sm, "font_size", None) == getattr(sm_copy, "font_size", None)
        for sm, sm_copy in zip(mobject.get_family(), mobject_copy.get_family())
    )


def _uniforms_match(mobject: Mobject, mobject_copy: Mobject) -> bool:
    return mobject.uniforms.keys() == mobject_copy.uniforms.keys() and all(
        np.array_equal(value, mobject_copy.uniforms[key])
        for key, value in mobject.uniforms.items()
    )


def _restore_extra_attributes(mobject: Mobject, mobject_copy: Mobject) -> None:
    """
    become 只拷贝数据和最外层的 updater；回溯时把每个成员的 updater、suspend_updating 的状态、
    z_index、stroke_behind、font_size 也恢复成快照里的值。
    font_size：DecimalNumber 按它画 set_value 后的新数字，不恢复的话，回溯前被缩小过的数字下一次更新会变小
    """
    for sm, sm_copy in zip(mobject.get_family(), mobject_copy.get_family()):
        sm.updaters = list(sm_copy.updaters)
        sm.refresh_has_updater_status()
        sm.updating_suspended = sm_copy.updating_suspended
        sm.z_index = sm_copy.z_index
        if hasattr(sm_copy, "font_size"):
            sm.font_size = sm_copy.font_size
        behind = getattr(sm_copy, "stroke_behind", None)
        if behind is not None and sm.stroke_behind != behind:
            sm.stroke_behind = behind
            sm.refresh_shader_wrapper_id()


class ViewportState():
    def __init__(self, viewport: Mobject, last_state=None):
        self.viewport = viewport
        self.frame_copy = self._get_mobject_copy(
            viewport.frame,
            getattr(last_state, "frame_copy", None),
        )
        self.frozen = viewport.get_source_viewport().frozen
        self.frame_euler_axes = viewport.frame.euler_axes
        self.frame_default_orientation = viewport.frame.default_orientation
        self.light_source_copy = self._get_mobject_copy(
            viewport.camera.light_source,
            getattr(last_state, "light_source_copy", None),
        )

        self.mobjects_to_copies = OrderedDict.fromkeys(
            viewport.mobjects
        )
        last_m2c = (
            last_state.mobjects_to_copies
            if last_state is not None
            else {}
        )
        for mobject in self.mobjects_to_copies:
            self.mobjects_to_copies[mobject] = self._get_mobject_copy(
                mobject,
                last_m2c.get(mobject),
            )

    @staticmethod
    def _get_mobject_copy(mobject: Mobject, previous_copy=None):
        if (
            previous_copy is not None
            and previous_copy.looks_identical(mobject)
            and previous_copy.updaters == mobject.updaters
            and _extra_attributes_match(mobject, previous_copy)
        ):
            return previous_copy
        return mobject.copy()

    def matches(self, state) -> bool:
        return all((
            self.viewport is state.viewport,
            self.frozen == state.frozen,
            self.frame_copy is state.frame_copy,
            self.frame_euler_axes == state.frame_euler_axes,
            self.frame_default_orientation is state.frame_default_orientation,
            self.light_source_copy is state.light_source_copy,
            self.mobjects_to_copies == state.mobjects_to_copies,
        ))

    def prepare_family(self) -> None:
        viewport = self.viewport
        Mobject.remove(viewport, *viewport.submobjects, recurse=False)

    def restore(self, scene: Scene) -> None:
        viewport = self.viewport
        viewport.scene = scene
        viewport.frame.render_owner = viewport
        viewport.camera.light_source.render_owner = viewport

        viewport.frame.become(self.frame_copy, match_updaters=True)
        viewport.frame.euler_axes = self.frame_euler_axes
        viewport.frame.default_orientation = self.frame_default_orientation
        viewport.camera.light_source.become(
            self.light_source_copy,
            match_updaters=True,
        )

        restored_mobjects = [
            mobject.become(mobject_copy, match_updaters=True)
            for mobject, mobject_copy in self.mobjects_to_copies.items()
        ]
        for mobject, mobject_copy in self.mobjects_to_copies.items():
            _restore_extra_attributes(mobject, mobject_copy)
        viewport.clear()
        viewport.add(*restored_mobjects)

        self.prepare_family()

        if viewport.camera is not None:
            viewport.camera.frame = viewport.frame


class SceneState():
    def __init__(self, scene: Scene, ignore: list[Mobject] | None = None):
        self.time = scene.time
        self.num_plays = scene.num_plays
        self.mobjects_to_copies = OrderedDict.fromkeys([
            scene.frame,
            *scene.mobjects,
        ])
        if ignore:
            for mob in ignore:
                self.mobjects_to_copies.pop(mob, None)

        last_m2c = scene.undo_stack[-1].mobjects_to_copies if scene.undo_stack else dict()
        for mob in self.mobjects_to_copies:
            # If it hasn't changed since the last state, just point to the
            # same copy as before
            if mob in last_m2c and last_m2c[mob].looks_identical(mob) and _extra_attributes_match(mob, last_m2c[mob]):
                self.mobjects_to_copies[mob] = last_m2c[mob]
            else:
                self.mobjects_to_copies[mob] = mob.copy()

        self.viewports = [
            viewport
            for viewport in scene.viewports
            if not ignore or viewport not in ignore
        ]
        last_state = scene.undo_stack[-1] if scene.undo_stack else None
        last_viewport_states = (
            last_state.viewport_states
            if last_state is not None
            else {}
        )
        self.viewport_states = {
            viewport: ViewportState(
                viewport,
                last_viewport_states.get(viewport),
            )
            for viewport in self.viewports
        }

    def __eq__(self, state: SceneState):
        return all((
            self.time == state.time,
            self.num_plays == state.num_plays,
            self.mobjects_to_copies == state.mobjects_to_copies,
            self.viewports_match(state),
        ))

    def mobjects_match(self, state: SceneState):
        return all((
            self.mobjects_to_copies == state.mobjects_to_copies,
            self.viewports_match(state),
        ))

    def viewports_match(self, state: SceneState) -> bool:
        if self.viewports != state.viewports:
            return False
        return all(
            self.viewport_states[viewport].matches(
                state.viewport_states[viewport]
            )
            for viewport in self.viewports
        )

    def n_changes(self, state: SceneState):
        m2c = state.mobjects_to_copies
        main_changes = sum(
            1 - int(mob in m2c and mob.looks_identical(m2c[mob]))
            for mob in self.mobjects_to_copies
        )
        viewport_changes = int(not self.viewports_match(state))
        return main_changes + viewport_changes

    def restore_scene(self, scene: Scene):
        scene.time = self.time
        scene.num_plays = self.num_plays
        for viewport_state in self.viewport_states.values():
            viewport_state.prepare_family()
        restored_mobjects = [
            mob.become(mob_copy, match_updaters=True)
            for mob, mob_copy in self.mobjects_to_copies.items()
        ]
        for mob, mob_copy in self.mobjects_to_copies.items():
            _restore_extra_attributes(mob, mob_copy)
        for mobject in scene.mobjects:
            if mobject.render_owner is scene:
                mobject.render_owner = None
        scene.mobjects = []
        for mobject in restored_mobjects:
            if mobject is scene.frame:
                mobject.render_owner = scene
                continue
            mobject.set_render_owner(scene)
            scene.mobjects.append(mobject)
        for viewport in scene.viewports:
            if viewport not in self.viewports and viewport.scene is scene:
                viewport.scene = None
        scene.viewports = list(self.viewports)
        for viewport in scene.viewports:
            self.viewport_states[viewport].restore(scene)
        # 冻结状态最后恢复：所有物体都回到快照里的样子之后，冻着的窗口重新渲染一次再冻，
        # 否则它显示的还是回溯前（后面段落里）冻住的画面
        for viewport in scene.viewports:
            viewport.unfreeze()
            if self.viewport_states[viewport].frozen:
                viewport.freeze()


class EndScene(Exception):
    pass


class ThreeDScene(Scene):
    samples = 4
    default_frame_orientation = (-30, 70)
    always_depth_test = True

    def add(self, *mobjects: Mobject, set_depth_test: bool = True, perp_stroke: bool = True):
        for mob in mobjects:
            if set_depth_test and not mob.is_fixed_in_frame() and self.always_depth_test:
                mob.apply_depth_test()
            if isinstance(mob, VMobject) and mob.has_stroke() and perp_stroke:
                mob.set_flat_stroke(False)
        super().add(*mobjects)
