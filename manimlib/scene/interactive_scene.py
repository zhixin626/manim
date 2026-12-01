from __future__ import annotations

import itertools as it
import re
import numpy as np
import pyperclip
from IPython.core.getipython import get_ipython
from pyglet.window import key as PygletWindowKeys

from manimlib.animation.fading import FadeIn
from manimlib.config import manim_config
from manimlib.constants import DL, DOWN, DR, LEFT, ORIGIN, RIGHT, UL, UP, UR
from manimlib.constants import FRAME_WIDTH, FRAME_HEIGHT, SMALL_BUFF
from manimlib.constants import PI
from manimlib.constants import DEG
from manimlib.constants import MANIM_COLORS, WHITE, GREY_A, GREY_C
from manimlib.mobject.geometry import Line
from manimlib.mobject.geometry import Rectangle
from manimlib.mobject.geometry import Square
from manimlib.mobject.mobject import Group
from manimlib.mobject.mobject import Mobject
from manimlib.mobject.numbers import DecimalNumber
from manimlib.mobject.svg.tex_mobject import Tex
from manimlib.mobject.svg.text_mobject import Text
from manimlib.mobject.types.dot_cloud import DotCloud
from manimlib.mobject.types.surface import Surface
from manimlib.mobject.types.vectorized_mobject import VGroup
from manimlib.mobject.types.vectorized_mobject import VHighlight
from manimlib.mobject.types.vectorized_mobject import VMobject
from manimlib.mobject.types.viewport import Viewport
from manimlib.scene.scene import Scene
from manimlib.scene.scene import SceneState
from manimlib.utils.family_ops import extract_mobject_family_members
from manimlib.utils.space_ops import get_norm
from manimlib.utils.tex_file_writing import LatexError

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from manimlib.typing import Vect3


SELECT_KEY = manim_config.key_bindings.select
UNSELECT_KEY = manim_config.key_bindings.unselect
GRAB_KEY = manim_config.key_bindings.grab
X_GRAB_KEY = manim_config.key_bindings.x_grab
Y_GRAB_KEY = manim_config.key_bindings.y_grab
Z_GRAB_KEY = manim_config.key_bindings.z_grab
GRAB_KEYS = [GRAB_KEY, X_GRAB_KEY, Y_GRAB_KEY, Z_GRAB_KEY]
RESIZE_KEY = manim_config.key_bindings.resize  # TODO
COLOR_KEY = manim_config.key_bindings.color
INFORMATION_KEY = manim_config.key_bindings.information
CURSOR_KEY = manim_config.key_bindings.cursor
NAME_KEY = manim_config.key_bindings.get("name") or "n"  # 按住点击，终端打印点中物体的变量名

# For keyboard interactions

ARROW_SYMBOLS: list[int] = [
    PygletWindowKeys.LEFT,
    PygletWindowKeys.UP,
    PygletWindowKeys.RIGHT,
    PygletWindowKeys.DOWN,
]

ALL_MODIFIERS = PygletWindowKeys.MOD_CTRL | PygletWindowKeys.MOD_COMMAND | PygletWindowKeys.MOD_SHIFT

# Note, a lot of the functionality here is still buggy and very much a work in progress.


def get_reorient_call(frame) -> str:
    """
    Code that puts a frame back where it is now, e.g. "reorient(0, 0, 0, (1.0, 2.0, 0.0), 9.55)".
    When the center is the origin it is left out, so the height must then be passed by keyword:
    as the fourth positional argument it would be read as the center.
    """
    center = frame.get_center()
    height = frame.get_height()
    theta, phi, gamma = (frame.get_euler_angles() / DEG).round().astype(int)  # 29.9999° 不该变成 29

    args = [f"{theta}, {phi}, {gamma}"]
    has_center = any(center != 0)
    if has_center:
        args.append(str(tuple(round(float(v), 2) for v in center)))
    if not np.isclose(height, FRAME_HEIGHT):
        height_str = "{:.2f}".format(height)
        args.append(height_str if has_center else f"height={height_str}")
    return f"reorient({', '.join(args)})"


class InteractiveScene(Scene):
    """
    To select mobjects on screen, hold ctrl and move the mouse to highlight a region,
    or just tap ctrl to select the mobject under the cursor.

    Pressing command + t will toggle between modes where you either select top level
    mobjects part of the scene, or low level pieces.

    Hold 'g' to grab the selection and move it around
    Hold 'h' to drag it constrained in the horizontal direction
    Hold 'v' to drag it constrained in the vertical direction
    Hold 't' to resize selection, adding 'shift' to resize with respect to a corner

    Command + 'c' copies the ids of selections to clipboard
    Command + 'v' will paste either:
        - The copied mobject
        - A Tex mobject based on copied LaTeX
        - A Text mobject based on copied Text
    Command + 'z' restores selection back to its original state
    Command + 's' saves the selected mobjects to file
    """
    corner_dot_config = dict(
        color=WHITE,
        radius=0.05,
        glow_factor=2.0,
    )
    selection_rectangle_stroke_color = WHITE
    selection_rectangle_stroke_width = 1.0
    palette_colors = MANIM_COLORS
    selection_nudge_size = 0.05
    cursor_location_config = dict(
        font_size=24,
        fill_color=GREY_C,
        num_decimal_places=3,
    )
    time_label_config = dict(
        font_size=24,
        fill_color=GREY_C,
        num_decimal_places=1,
    )
    crosshair_width = 0.2
    crosshair_style = dict(
        stroke_color=GREY_A,
        stroke_width=[3, 0, 3],
    )

    def setup(self):
        self.selection = Group()
        self.selection_highlight = self.get_selection_highlight()
        self.selection_rectangle = self.get_selection_rectangle()
        self.crosshair = self.get_crosshair()
        self.information_label = self.get_information_label()
        self.color_palette = self.get_color_palette()
        self.unselectables = [
            self.selection,
            self.selection_highlight,
            self.selection_rectangle,
            self.crosshair,
            self.information_label,
            self.camera.frame
        ]
        self.select_top_level_mobs = True
        self.regenerate_selection_search_set()

        self.is_selecting = False
        self.is_grabbing = False

        self.add(self.selection_highlight)

    def get_selection_rectangle(self):
        rect = Rectangle(
            stroke_color=self.selection_rectangle_stroke_color,
            stroke_width=self.selection_rectangle_stroke_width,
        )
        rect.fix_in_frame()
        rect.fixed_corner = ORIGIN
        rect.add_updater(self.update_selection_rectangle)
        return rect

    def update_selection_rectangle(self, rect: Rectangle):
        p1 = rect.fixed_corner
        p2 = self.frame.to_fixed_frame_point(self.mouse_point.get_center())
        rect.set_points_as_corners([
            p1, np.array([p2[0], p1[1], 0]),
            p2, np.array([p1[0], p2[1], 0]),
            p1,
        ])
        return rect

    def get_selection_highlight(self):
        result = Group()
        result.tracked_mobjects = []
        result.add_updater(self.update_selection_highlight)
        return result

    def update_selection_highlight(self, highlight: Mobject):
        if set(highlight.tracked_mobjects) == set(self.selection):
            return

        # Otherwise, refresh contents of highlight
        highlight.tracked_mobjects = list(self.selection)
        highlight.set_submobjects([
            self.get_highlight(mob)
            for mob in self.selection
        ])
        try:
            index = min((
                i for i, mob in enumerate(self.mobjects)
                for sm in self.selection
                if sm in mob.get_family()
            ))
            self.mobjects.remove(highlight)
            self.mobjects.insert(index - 1, highlight)
        except ValueError:
            pass

    def get_crosshair(self):
        lines = VMobject().replicate(2)
        lines[0].set_points([LEFT, ORIGIN, RIGHT])
        lines[1].set_points([UP, ORIGIN, DOWN])
        crosshair = VGroup(*lines)

        crosshair.set_width(self.crosshair_width)
        crosshair.set_style(**self.crosshair_style)
        crosshair.set_animating_status(True)
        crosshair.fix_in_frame()
        return crosshair

    def get_color_palette(self):
        palette = VGroup(*(
            Square(fill_color=color, fill_opacity=1, side_length=1)
            for color in self.palette_colors
        ))
        palette.set_stroke(width=0)
        palette.arrange(RIGHT, buff=0.5)
        palette.set_width(FRAME_WIDTH - 0.5)
        palette.to_edge(DOWN, buff=SMALL_BUFF)
        palette.fix_in_frame()
        return palette

    def get_information_label(self):
        loc_label = VGroup(*(
            DecimalNumber(**self.cursor_location_config)
            for n in range(3)
        ))

        def update_coords(loc_label):
            for mob, coord in zip(loc_label, self.mouse_point.get_location()):
                mob.set_value(coord)
            loc_label.arrange(RIGHT, buff=loc_label.get_height())
            loc_label.to_corner(DR, buff=SMALL_BUFF)
            loc_label.fix_in_frame()
            return loc_label

        loc_label.add_updater(update_coords)

        time_label = DecimalNumber(0, **self.time_label_config)
        time_label.to_corner(DL, buff=SMALL_BUFF)
        time_label.fix_in_frame()
        time_label.add_updater(lambda m, dt: m.increment_value(dt))

        return VGroup(loc_label, time_label)

    # Overrides
    def get_state(self):
        return SceneState(self, ignore=[
            self.selection_highlight,
            self.selection_rectangle,
            self.crosshair,
        ])

    def restore_state(self, scene_state: SceneState):
        super().restore_state(scene_state)
        self.mobjects.insert(0, self.selection_highlight)

    def add(self, *mobjects: Mobject):
        super().add(*mobjects)
        self.regenerate_selection_search_set()

    def remove(self, *mobjects: Mobject):
        super().remove(*mobjects)
        self.regenerate_selection_search_set()

    def remove_all_except(self, *mobjects_to_keep : Mobject):
        super().remove_all_except(*mobjects_to_keep)
        self.regenerate_selection_search_set()

    # Related to selection

    def toggle_selection_mode(self):
        self.select_top_level_mobs = not self.select_top_level_mobs
        self.refresh_selection_scope()
        self.regenerate_selection_search_set()

    def get_selection_search_set(self) -> list[Mobject]:
        return self.selection_search_set

    def regenerate_selection_search_set(self):
        selectable = list(filter(
            lambda m: m not in self.unselectables,
            self.mobjects
        ))
        if self.select_top_level_mobs:
            self.selection_search_set = selectable
        else:
            self.selection_search_set = [
                submob
                for mob in selectable
                for submob in mob.family_members_with_points()
            ]

    def refresh_selection_scope(self):
        curr = list(self.selection)
        if self.select_top_level_mobs:
            self.selection.set_submobjects([
                mob
                for mob in self.mobjects
                if any(sm in mob.get_family() for sm in curr)
            ])
            self.selection.refresh_bounding_box(recurse_down=True)
        else:
            self.selection.set_submobjects(
                extract_mobject_family_members(
                    curr, exclude_pointless=True,
                )
            )

    def get_corner_dots(self, mobject: Mobject) -> Mobject:
        dots = DotCloud(**self.corner_dot_config)
        radius = float(self.corner_dot_config["radius"])
        if mobject.get_depth() < 1e-2:
            vects = [DL, UL, UR, DR]
        else:
            vects = np.array(list(it.product(*3 * [[-1, 1]])))
        dots.add_updater(lambda d: d.set_points([
            mobject.get_corner(v) + v * radius
            for v in vects
        ]))
        return dots

    def get_highlight(self, mobject: Mobject) -> Mobject:
        if isinstance(mobject, VMobject) and mobject.has_points() and not self.select_top_level_mobs:
            length = max([mobject.get_height(), mobject.get_width()])
            result = VHighlight(
                mobject,
                max_stroke_addition=min([50 * length, 10]),
            )
            result.add_updater(lambda m: m.replace(mobject, stretch=True))
            return result
        elif isinstance(mobject, DotCloud):
            return Mobject()
        else:
            return self.get_corner_dots(mobject)

    def add_to_selection(self, *mobjects: Mobject):
        mobs = list(filter(
            lambda m: m not in self.unselectables and m not in self.selection,
            mobjects
        ))
        if len(mobs) == 0:
            return
        self.selection.add(*mobs)
        for mob in mobs:
            mob.set_animating_status(True)

    def toggle_from_selection(self, *mobjects: Mobject):
        for mob in mobjects:
            if mob in self.selection:
                self.selection.remove(mob)
                mob.set_animating_status(False)
                mob.refresh_bounding_box()
            else:
                self.add_to_selection(mob)

    def clear_selection(self):
        for mob in self.selection:
            mob.set_animating_status(False)
            mob.refresh_bounding_box()
        self.selection.set_submobjects([])

    def disable_interaction(self, *mobjects: Mobject):
        for mob in mobjects:
            for sm in mob.get_family():
                self.unselectables.append(sm)
        self.regenerate_selection_search_set()

    def enable_interaction(self, *mobjects: Mobject):
        for mob in mobjects:
            for sm in mob.get_family():
                if sm in self.unselectables:
                    self.unselectables.remove(sm)
        self.regenerate_selection_search_set()

    # Functions for keyboard actions

    def get_embed_namespace(self) -> dict:
        """
        交互界面（embed）的变量。优先用 embed 启动时交给场景的那一份：
        reload() 会在同一个进程里新开一个交互界面，get_ipython() 却一直返回第一个，那里的变量指向 reload 之前的旧物体。
        """
        namespace = getattr(self, "embed_namespace", None)
        if namespace is not None:
            return namespace
        shell = get_ipython()
        return shell.user_ns if shell is not None else {}

    def copy_selection(self):
        names = []
        namespace = self.get_embed_namespace()
        for mob in self.selection:
            name = str(id(mob))
            for key, value in namespace.items():
                if mob is value:
                    name = key
            names.append(name)
        pyperclip.copy(", ".join(names))

    def paste_selection(self):
        clipboard_str = pyperclip.paste()
        # Try pasting a mobject
        try:
            ids = map(int, clipboard_str.split(","))
            mobs = map(self.id_to_mobject, ids)
            mob_copies = [m.copy() for m in mobs if m is not None]
            self.clear_selection()
            self.play(*(
                FadeIn(mc, run_time=0.5, scale=1.5)
                for mc in mob_copies
            ))
            self.add_to_selection(*mob_copies)
            return
        except ValueError:
            pass
        # Otherwise, treat as tex or text
        if set("\\^=+").intersection(clipboard_str):  # Proxy to text for LaTeX
            try:
                new_mob = Tex(clipboard_str)
            except LatexError:
                return
        else:
            new_mob = Text(clipboard_str)
        self.clear_selection()
        self.add(new_mob)
        self.add_to_selection(new_mob)

    def delete_selection(self):
        self.remove(*self.selection)
        self.clear_selection()

    def enable_selection(self):
        self.is_selecting = True
        self.add(self.selection_rectangle)
        self.selection_rectangle.fixed_corner = self.frame.to_fixed_frame_point(
            self.mouse_point.get_center()
        )

    def gather_new_selection(self):
        self.is_selecting = False
        if self.selection_rectangle in self.mobjects:
            self.remove(self.selection_rectangle)
            additions = []
            rect_bb = self.selection_rectangle.get_bounding_box()
            buff = 1e-2
            for mob in reversed(self.get_selection_search_set()):
                mob_bb = mob.get_bounding_box()
                ff_min = self.frame.to_fixed_frame_point(mob_bb[0])
                ff_max = self.frame.to_fixed_frame_point(mob_bb[2])
                is_in_selection = not any((
                    (ff_max < rect_bb[0] - buff).any(),
                    (ff_min > rect_bb[2] + buff).any(),
                ))
                if is_in_selection:
                    additions.append(mob)
                    if self.selection_rectangle.get_arc_length() < 1e-2:
                        break
            self.toggle_from_selection(*additions)

    def prepare_grab(self):
        mp = self.mouse_point.get_center()
        self.mouse_to_selection = mp - self.selection.get_center()
        self.is_grabbing = True

    def prepare_resizing(self, about_corner=False):
        center = self.selection.get_center()
        mp = self.mouse_point.get_center()
        if about_corner:
            self.scale_about_point = self.selection.get_corner(center - mp)
        else:
            self.scale_about_point = center
        self.scale_ref_vect = mp - self.scale_about_point
        self.scale_ref_width = self.selection.get_width()
        self.scale_ref_height = self.selection.get_height()

    def toggle_color_palette(self):
        if len(self.selection) == 0:
            return
        if self.color_palette not in self.mobjects:
            self.save_state()
            self.add(self.color_palette)
        else:
            self.remove(self.color_palette)

    def display_information(self, show=True):
        if show:
            self.add(self.information_label)
        else:
            self.remove(self.information_label)

    def group_selection(self):
        group = self.get_group(*self.selection)
        self.add(group)
        self.clear_selection()
        self.add_to_selection(group)

    def ungroup_selection(self):
        pieces = []
        for mob in list(self.selection):
            self.remove(mob)
            pieces.extend(list(mob))
        self.clear_selection()
        self.add(*pieces)
        self.add_to_selection(*pieces)

    def nudge_selection(self, vect: np.ndarray, large: bool = False):
        nudge = self.selection_nudge_size
        if large:
            nudge *= 10
        self.selection.shift(nudge * vect)

    # Key actions
    def on_key_press(self, symbol: int, modifiers: int) -> None:
        super().on_key_press(symbol, modifiers)
        try:
            char = chr(symbol)
        except OverflowError:
            return
        if char == SELECT_KEY and (modifiers & ALL_MODIFIERS) == 0:
            self.enable_selection()
        if char == UNSELECT_KEY:
            self.clear_selection()
        elif char in GRAB_KEYS and (modifiers & ALL_MODIFIERS) == 0:
            self.prepare_grab()
        elif char == RESIZE_KEY and (modifiers & PygletWindowKeys.MOD_SHIFT):
            self.prepare_resizing(about_corner=((modifiers & PygletWindowKeys.MOD_SHIFT) > 0))
        elif symbol == PygletWindowKeys.LSHIFT:
            if self.window.is_key_pressed(ord("t")):
                self.prepare_resizing(about_corner=True)
        elif char == COLOR_KEY and (modifiers & ALL_MODIFIERS) == 0:
            self.toggle_color_palette()
        elif char == INFORMATION_KEY and (modifiers & ALL_MODIFIERS) == 0:
            self.display_information()
        elif char == "c" and (modifiers & (PygletWindowKeys.MOD_COMMAND | PygletWindowKeys.MOD_CTRL)):
            self.copy_selection()
        elif char == "v" and (modifiers & (PygletWindowKeys.MOD_COMMAND | PygletWindowKeys.MOD_CTRL)):
            self.paste_selection()
        elif char == "x" and (modifiers & (PygletWindowKeys.MOD_COMMAND | PygletWindowKeys.MOD_CTRL)):
            self.copy_selection()
            self.delete_selection()
        elif symbol == PygletWindowKeys.BACKSPACE:
            self.delete_selection()
        elif char == "a" and (modifiers & (PygletWindowKeys.MOD_COMMAND | PygletWindowKeys.MOD_CTRL)):
            self.clear_selection()
            self.add_to_selection(*self.mobjects)
        elif char == "g" and (modifiers & (PygletWindowKeys.MOD_COMMAND | PygletWindowKeys.MOD_CTRL)):
            self.group_selection()
        elif char == "g" and (modifiers & (PygletWindowKeys.MOD_COMMAND | PygletWindowKeys.MOD_CTRL | PygletWindowKeys.MOD_SHIFT)):
            self.ungroup_selection()
        elif char == "t" and (modifiers & (PygletWindowKeys.MOD_COMMAND | PygletWindowKeys.MOD_CTRL)):
            self.toggle_selection_mode()
        elif char == "d" and (modifiers & PygletWindowKeys.MOD_SHIFT):
            self.copy_frame_positioning()
        elif char == "f" and (modifiers & (PygletWindowKeys.MOD_COMMAND | PygletWindowKeys.MOD_CTRL)):
            self.toggle_work_plane()
        elif char == "c" and (modifiers & PygletWindowKeys.MOD_SHIFT):
            self.copy_cursor_position()
        elif symbol in ARROW_SYMBOLS:
            self.nudge_selection(
                vect=[LEFT, UP, RIGHT, DOWN][ARROW_SYMBOLS.index(symbol)],
                large=(modifiers & PygletWindowKeys.MOD_SHIFT),
            )
        # Adding crosshair
        if char == CURSOR_KEY:
            if self.crosshair in self.mobjects:
                self.remove(self.crosshair)
            else:
                self.add(self.crosshair)
        if char == SELECT_KEY:
            self.add(self.crosshair)

        # Conditions for saving state
        if char in [GRAB_KEY, X_GRAB_KEY, Y_GRAB_KEY, Z_GRAB_KEY, RESIZE_KEY]:
            self.save_state()

    def on_key_release(self, symbol: int, modifiers: int) -> None:
        super().on_key_release(symbol, modifiers)
        if chr(symbol) == SELECT_KEY:
            self.gather_new_selection()
        if chr(symbol) in GRAB_KEYS:
            self.is_grabbing = False
        elif chr(symbol) == INFORMATION_KEY:
            self.display_information(False)
        elif symbol == PygletWindowKeys.LSHIFT and self.window.is_key_pressed(ord(RESIZE_KEY)):
            self.prepare_resizing(about_corner=False)

    # Mouse actions
    def handle_grabbing(self, point: Vect3):
        diff = point - self.mouse_to_selection
        if self.window.is_key_pressed(ord(GRAB_KEY)):
            self.selection.move_to(diff)
        elif self.window.is_key_pressed(ord(X_GRAB_KEY)):
            self.selection.set_x(diff[0])
        elif self.window.is_key_pressed(ord(Y_GRAB_KEY)):
            self.selection.set_y(diff[1])
        elif self.window.is_key_pressed(ord(Z_GRAB_KEY)):
            self.selection.set_z(diff[2])

    def handle_resizing(self, point: Vect3):
        if not hasattr(self, "scale_about_point"):
            return
        vect = point - self.scale_about_point
        if self.window.is_key_pressed(PygletWindowKeys.LCTRL):
            for i in (0, 1):
                scalar = vect[i] / self.scale_ref_vect[i]
                self.selection.rescale_to_fit(
                    scalar * [self.scale_ref_width, self.scale_ref_height][i],
                    dim=i,
                    about_point=self.scale_about_point,
                    stretch=True,
                )
        else:
            scalar = get_norm(vect) / get_norm(self.scale_ref_vect)
            self.selection.set_width(
                scalar * self.scale_ref_width,
                about_point=self.scale_about_point
            )

    def handle_sweeping_selection(self, point: Vect3):
        mob = self.point_to_mobject(
            point,
            search_set=self.get_selection_search_set(),
            buff=SMALL_BUFF
        )
        if mob is not None:
            self.add_to_selection(mob)

    def choose_color(self, point: Vect3):
        # Search through all mobject on the screen, not just the palette
        to_search = [
            sm
            for mobject in self.mobjects
            for sm in mobject.family_members_with_points()
            if mobject not in self.unselectables
        ]
        mob = self.point_to_mobject(point, to_search)
        if mob is not None:
            self.selection.set_color(mob.get_color())
        self.remove(self.color_palette)

    def on_mouse_motion(self, point: Vect3, d_point: Vect3) -> None:
        super().on_mouse_motion(point, d_point)
        self.crosshair.move_to(self.frame.to_fixed_frame_point(point))
        if self.is_grabbing:
            self.handle_grabbing(point)
        elif self.window.is_key_pressed(ord(RESIZE_KEY)):
            self.handle_resizing(point)
        elif self.window.is_key_pressed(ord(SELECT_KEY)) and self.window.is_key_pressed(PygletWindowKeys.LSHIFT):
            self.handle_sweeping_selection(point)

    def on_mouse_drag(
        self,
        point: Vect3,
        d_point: Vect3,
        buttons: int,
        modifiers: int
    ) -> None:
        super().on_mouse_drag(point, d_point, buttons, modifiers)
        self.crosshair.move_to(self.frame.to_fixed_frame_point(point))

    def on_mouse_press(self, point: Vect3, button: int, mods: int) -> None:
        super().on_mouse_press(point, button, mods)
        if self.window is not None and self.window.is_key_pressed(ord(NAME_KEY)):
            self.print_mobject_names_at(point)

    # Looking up names
    def print_mobject_names_at(self, point: Vect3, namespace: dict | None = None, max_hits: int = 5) -> None:
        """
        终端打印鼠标下的物体叫什么，从上到下列出（重叠时被盖住的也列）。
        每个物体列出能在代码里拿到它的写法：变量名、属性路径（axes.x_axis.ticks[8]）、下标路径（dots_x[10][1]）。
        路径的前缀就是它所在的组，所以不另外列组。namespace 默认是交互界面（embed）的变量。
        """
        if namespace is None:
            namespace = self.get_embed_namespace()
        # 容差按窗口像素算：预览窗口大小不同、镜头远近不同，手感都一样
        window_height = self.window.size[1] if self.window is not None else 1080
        tol = 10 * self.frame.get_height() / window_height
        hits = self.find_mobjects_at(point, tol)
        bold, dim, green, reset = "\033[1m", "\033[2m", "\033[32m", "\033[0m"
        rule = dim + "─" * 48 + reset
        print(rule)
        if not hits:
            print(f" {dim}鼠标下没有物体{reset}")
            print(rule)
            return
        viewport_names = {}
        for n, (mob, index, viewport) in enumerate(hits[:max_hits], start=1):
            kind = type(mob).__name__ + ("" if index is None else f" 第 {index} 个点")
            where = ""
            if viewport is not None:
                if viewport not in viewport_names:
                    found = self.find_names(viewport, namespace) or self.find_names(viewport.get_source_viewport(), namespace)
                    viewport_names[viewport] = found[0] if found else "viewport"
                where = f"{dim} · {viewport_names[viewport]}{reset}"
            print(f" {bold}{n}{reset}  {bold}{kind}{reset}{where}")
            # 同一个变量出发的写法只留最好认的一个（axes.x_axis.ticks[8]，不要 axes[0][0][8]）
            best = {}
            for name in self.find_names(mob, namespace):
                best.setdefault(re.match(r"\w+", name).group(), name)
            names = list(best.values())
            if not names:
                print(f"    {dim}没有名字（没有变量指向它，也不在有名字的组里）{reset}")
            else:
                shown = [green + names[0] + reset, *names[1:5]]
                more = f"   {dim}+{len(names) - 5}{reset}" if len(names) > 5 else ""
                print("    " + "   ".join(shown) + more)
        if len(hits) > max_hits:
            print(f" {dim}下面还有 {len(hits) - max_hits} 个物体{reset}")
        print(rule)

    def find_mobjects_at(self, point: Vect3, tol: float) -> list[tuple[Mobject, int | None, Viewport | None]]:
        """
        盖住 point 的所有物体，从上到下，每个是 (物体, 点云里第几个点, 它所在的 viewport)。
        按绘制顺序从上往下找：主场景里画在 viewport 上面的（比如窗口角上的标签）排在前面；
        碰到点落在里面的 viewport，就换算到它的世界里接着找，找完就停（viewport 不透明，下面的东西看不到）。
        tol 以内都算点中；一个都没点中时，退一步取 3 倍 tol 以内最近的那个（细线不用点得很准）。
        """
        screen_point = self._project_point_to_screen(point)
        # 距离都在屏幕上量（按各自世界的镜头投影），斜着看的 3D 物体才点得准；
        # 投影后的单位是"默认大小的画面"，tol 要除以镜头的缩放
        screen_tol = tol / self.frame.get_scale()
        leaves = [
            sm
            for mob in self.mobjects if mob not in self.unselectables
            for sm in mob.family_members_with_points()
        ]
        candidates = []  # (距离, 物体, 第几个点, viewport, 这个世界里的屏幕 tol)
        for mob in reversed(leaves):
            if isinstance(mob, Viewport):
                corners = self._get_viewport_screen_points(mob)
                if not any(self._point_in_screen_triangle(screen_point, tri) for tri in (corners[:3], corners[3:6])):
                    continue
                world_frame = mob.get_source_viewport().frame
                world_point = self._point_to_viewport_frame(point, mob)
                world_tol = get_norm(self._point_to_viewport_frame(point + tol * RIGHT, mob) - world_point)
                world_screen_point = self.project_to_screen(world_point[None], world_frame)[0]
                world_screen_tol = world_tol / world_frame.get_scale()
                world_leaves = [sm for m in mob.get_source_viewport().mobjects for sm in m.family_members_with_points()]
                for leaf in reversed(world_leaves):
                    dist, index = self.leaf_distance(leaf, world_screen_point, world_frame)
                    candidates.append((dist, leaf, index, mob, world_screen_tol))
                break
            dist, index = self.leaf_distance(mob, screen_point[:2], self.frame)
            candidates.append((dist, mob, index, None, screen_tol))
        hits = [(mob, index, viewport) for dist, mob, index, viewport, t in candidates if dist <= t]
        if not hits:
            near = [c for c in candidates if c[0] <= 3 * c[4]]
            if near:
                _, mob, index, viewport, _ = min(near, key=lambda c: c[0] / c[4])
                hits = [(mob, index, viewport)]
        return hits

    @staticmethod
    def project_to_screen(points: np.ndarray, frame, fixed_in_frame: bool = False) -> np.ndarray:
        """
        一组点按 frame 的镜头投影到屏幕（单位是默认大小的画面），返回 (n, 2) 和 _project_point_to_screen 一致。
        和画面固定的物体（fix_in_frame）本来就是屏幕坐标，不投影。
        """
        if fixed_in_frame:
            return points[:, :2]
        view = frame.get_view_matrix()
        fixed = points @ view[:3, :3].T + view[:3, 3]
        perspective = 1 - frame.get_scale() / frame.get_focal_distance() * fixed[:, 2]
        perspective[np.isclose(perspective, 0)] = 1
        return fixed[:, :2] / perspective[:, None]

    @staticmethod
    def leaf_distance(mob: Mobject, screen_point: np.ndarray, frame) -> tuple[float, int | None]:
        """
        屏幕上 screen_point 到 mob 的距离（盖住就是 0），看不见的物体是无穷远；点云再给出最近的是第几个点。
        点云按每个点的圆算，只有线的 VMobject 按折线（贝塞尔控制点连成的）算，
        曲面按三角形算，其余（填充的形状、图片等）按投影后的外接矩形算。
        """
        p = screen_point[:2]
        points = mob.get_points()
        if len(points) == 0:
            return np.inf, None
        screen = InteractiveScene.project_to_screen(points, frame, mob.is_fixed_in_frame())

        def to_box(pts):
            low, high = pts.min(axis=0), pts.max(axis=0)
            return float(get_norm(np.maximum(np.maximum(low - p, p - high), 0)))

        if isinstance(mob, VMobject):
            filled = mob.get_fill_opacity() > 0
            if not filled and mob.get_stroke_opacity() == 0:
                return np.inf, None
            if filled:
                return to_box(screen), None
            if len(screen) < 2:
                return np.inf, None
            a, b = screen[:-1], screen[1:]
            ab = b - a
            t = np.clip(np.sum((p - a) * ab, axis=1) / np.maximum(np.sum(ab * ab, axis=1), 1e-12), 0, 1)
            return float(np.min(np.linalg.norm(a + t[:, None] * ab - p, axis=1))), None

        # 其余物体看 rgba 的透明度判断看不看得见（没有 rgba 的当作看得见）
        if "rgba" in mob.data.dtype.names:
            visible = mob.data["rgba"][:, 3] > 0
        else:
            visible = np.ones(len(points), dtype=bool)
        if not visible.any():
            return np.inf, None

        if isinstance(mob, DotCloud):
            # 透视下近大远小，半径跟着点一起缩放
            dists = np.linalg.norm(screen - p, axis=1) - mob.get_radii()[:, 0] / frame.get_scale()
            dists[~visible] = np.inf
            index = int(np.argmin(dists))
            return max(float(dists[index]), 0.0), index

        triangles = getattr(mob, "triangle_indices", None)
        if isinstance(mob, Surface) and triangles is not None and len(triangles) >= 3:
            # 只看至少有一个顶点看得见的三角形（span 扫描时没亮的部分点不中）
            tri = triangles[:len(triangles) // 3 * 3].reshape(-1, 3)
            tri = tri[visible[tri].any(axis=1)]
            a, b, c = screen[tri[:, 0]], screen[tri[:, 1]], screen[tri[:, 2]]
            v0, v1, v2 = b - a, c - a, p - a
            d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
            d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
            denom = d00 * d11 - d01 * d01
            ok = np.abs(denom) > 1e-12
            u = np.where(ok, (d11 * d20 - d01 * d21) / np.where(ok, denom, 1), -1)
            v = np.where(ok, (d00 * d21 - d01 * d20) / np.where(ok, denom, 1), -1)
            if (ok & (u >= 0) & (v >= 0) & (u + v <= 1)).any():
                return 0.0, None
            return float(np.min(np.linalg.norm(screen[visible] - p, axis=1))), None

        return to_box(screen[visible]), None

    @staticmethod
    def find_names(target: Mobject, namespace: dict, max_depth: int = 8) -> list[str]:
        """
        能拿到 target 的写法：变量名、属性路径（axes.x_axis）、下标路径（dots_x[10][1]），
        也查装着物体的 list、tuple。属性路径和短的排前面。
        """
        results = []

        def search(mob, path, depth):
            if mob is target:
                results.append(path)
                return
            if depth >= max_depth or target not in mob.get_family():
                return
            family = mob.get_family()
            # 只认指向自己家族成员的属性（axes.x_axis、number_line.ticks），存的副本、target 这些不算
            for attr, value in vars(mob).items():
                if attr.startswith("_") or attr in ("submobjects", "parents", "family") or value is mob:
                    continue
                if isinstance(value, Mobject) and value in family:
                    search(value, f"{path}.{attr}", depth + 1)
            for i, sub in enumerate(mob.submobjects):
                search(sub, f"{path}[{i}]", depth + 1)

        for name, value in namespace.items():
            if name.startswith("_") or name == "self":
                continue
            if isinstance(value, Mobject):
                search(value, name, 0)
            elif isinstance(value, (list, tuple)) and len(value) < 1000:
                for i, item in enumerate(value):
                    if isinstance(item, Mobject):
                        search(item, f"{name}[{i}]", 1)
        return sorted(dict.fromkeys(results), key=lambda path: (path.count("["), path.count("."), len(path)))

    def on_mouse_release(self, point: Vect3, button: int, mods: int) -> None:
        super().on_mouse_release(point, button, mods)
        if self.color_palette in self.mobjects:
            self.choose_color(point)
        else:
            self.clear_selection()

    def toggle_work_plane(self):
        """
        鼠标所在那个镜头（主场景或某个 Viewport）在世界 xy 和工作平面（frame.set_work_plane）之间切换：
        r 正对谁、按住 d 拖动以谁为地面。只改交互的手感，shift + d 复制的 reorient 照样是世界坐标
        """
        # 不用 get_frame_at_point：按着 command 时它一律返回主场景的镜头，而 command 正是这个快捷键的一部分
        viewport = self.get_viewport_at_point(self.mouse_point.get_center())
        frame = self.frame if viewport is None else viewport.get_source_viewport().frame
        if frame.work_basis is None:
            print("这个镜头没设工作平面：frame.set_work_plane(x, y, center=None)")
            return
        print("地面：工作平面" if frame.toggle_work_plane() else "地面：世界 xy")

    # Copying code to recreate state
    def copy_frame_positioning(self):
        frame, _ = self.get_frame_at_point(self.mouse_point.get_center())
        pyperclip.copy(get_reorient_call(frame))

    def copy_cursor_position(self):
        pyperclip.copy(str(tuple(self.mouse_point.get_center().round(2))))
