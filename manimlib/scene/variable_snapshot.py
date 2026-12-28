"""
checkpoint_paste 回溯时的变量快照。

SceneState 只记录场景里的物体；这里补上交互界面命名空间里的变量：
    变量名指向哪个对象（后面重新赋值了，回溯时指回原来的对象）
    不在场景里的 mobject 的状态（点、颜色、z_index、组成员是谁……）
    numpy 数组、list / dict / set 的内容（浅层）
回溯时，检查点之后才出现的变量会被删掉；函数、类、模块和以 _ 开头的名字不动。
"""
from __future__ import annotations

import types

import numpy as np

from manimlib.mobject.mobject import Mobject
from manimlib.utils.family_ops import extract_mobject_family_members

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from manimlib.scene.scene import Scene


IGNORED_NAMES = {"In", "Out", "exit", "quit", "get_ipython"}


def is_tracked(name: str, value) -> bool:
    """哪些变量参与快照：普通的数据和物体；函数、类、模块、IPython 自带的名字不管。"""
    if name.startswith("_") or name in IGNORED_NAMES:
        return False
    if isinstance(value, (types.ModuleType, type)) or callable(value):
        return False
    from manimlib.scene.scene import Scene
    return not isinstance(value, Scene)


def get_scene_member_ids(scene: Scene) -> set[int]:
    """SceneState 已经负责的物体：场景里的、各个 viewport 里的，以及它们的家族。"""
    roots = [scene.frame, *scene.mobjects]
    for viewport in scene.viewports:
        roots.extend([viewport.frame, *viewport.mobjects])
    return {id(mob) for mob in extract_mobject_family_members(roots)}


class MobjectMemberState:
    """一个 mobject 自身（不含子物体）的状态，子物体只记引用，保证回溯后还是原来那些对象。"""

    def __init__(self, mobject: Mobject):
        self.submobjects = list(mobject.submobjects)
        self.data = mobject.data.copy()
        self.uniforms = {
            key: value.copy() if isinstance(value, np.ndarray) else value
            for key, value in mobject.uniforms.items()
        }
        self.z_index = mobject.z_index
        self.stroke_behind = getattr(mobject, "stroke_behind", None)
        self.updaters = list(mobject.updaters)
        self.updating_suspended = mobject.updating_suspended
        self.render_owner = mobject.render_owner

    def restore_structure(self, mobject: Mobject) -> None:
        # 直接改 submobjects / parents，不走 Mobject.add，免得顺带改动场景里物体的 render owner
        for child in mobject.submobjects:
            if child not in self.submobjects and mobject in child.parents:
                child.parents.remove(mobject)
        for child in self.submobjects:
            if mobject not in child.parents:
                child.parents.append(mobject)
        mobject.submobjects = list(self.submobjects)
        mobject.note_changed_family()

    def restore_state(self, mobject: Mobject) -> None:
        mobject.set_data(self.data)
        mobject.set_uniforms(self.uniforms)
        mobject.z_index = self.z_index
        if self.stroke_behind is not None and mobject.stroke_behind != self.stroke_behind:
            mobject.stroke_behind = self.stroke_behind
            mobject.refresh_shader_wrapper_id()
        mobject.updaters = list(self.updaters)
        mobject.updating_suspended = self.updating_suspended
        mobject.refresh_has_updater_status()
        mobject.render_owner = self.render_owner
        mobject.note_changed_data()


class VariableSnapshot:
    def __init__(self, namespace: dict, scene: Scene):
        self.bindings = {
            name: value
            for name, value in namespace.items()
            if is_tracked(name, value)
        }
        values = list(self.bindings.values())

        # 容器只记一层：list / dict / set 里装的是哪些对象
        self.containers = {}
        for value in values:
            if isinstance(value, list):
                self.containers[id(value)] = (value, list(value))
            elif isinstance(value, dict):
                self.containers[id(value)] = (value, dict(value))
            elif isinstance(value, set):
                self.containers[id(value)] = (value, set(value))
        contained = []
        for container, saved in self.containers.values():
            contained.extend(saved.values() if isinstance(saved, dict) else saved)

        self.arrays = {
            id(value): (value, value.copy())
            for value in values
            if isinstance(value, np.ndarray)
        }

        # 不在场景里的 mobject，连同整个家族；场景里的交给 SceneState
        in_scene = get_scene_member_ids(scene)
        roots = [
            value for value in [*values, *contained]
            if isinstance(value, Mobject) and id(value) not in in_scene
        ]
        self.mobject_states = {}
        for mobject in extract_mobject_family_members(roots):
            if id(mobject) not in in_scene and id(mobject) not in self.mobject_states:
                self.mobject_states[id(mobject)] = (mobject, MobjectMemberState(mobject))

    def restore(self, namespace: dict) -> None:
        # 检查点之后才出现的变量删掉，免得误用"未来"的值
        for name in list(namespace):
            if name not in self.bindings and is_tracked(name, namespace[name]):
                del namespace[name]
        namespace.update(self.bindings)

        for container, saved in self.containers.values():
            if isinstance(container, list):
                container[:] = saved
            else:
                container.clear()
                container.update(saved)

        for array, saved in self.arrays.values():
            if array.shape == saved.shape and array.dtype == saved.dtype:
                array[...] = saved
            else:
                # 形状变了没法原地还原，就把指向它的变量换成快照里的副本
                for name, value in self.bindings.items():
                    if value is array:
                        namespace[name] = saved.copy()

        # 先还原所有组的成员，再还原各自的数据
        for mobject, state in self.mobject_states.values():
            state.restore_structure(mobject)
        for mobject, state in self.mobject_states.values():
            state.restore_state(mobject)
        for mobject, state in self.mobject_states.values():
            mobject.refresh_bounding_box()
