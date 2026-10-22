"""
render owner 规则的回归测试。

可以用 pytest 跑，也可以直接 `python tests/test_render_owner.py`。
"""
from manimlib import *
from manimlib.mobject.types.viewport import Viewport


def make_scene():
    return Scene(skip_animations=True, window=None)


def test_group_and_vmobject_follow_same_rule():
    viewport = Viewport(width=4)
    a, b = Dot(), Dot()
    viewport.own(a, b)

    group = VGroup(a)
    container = VMobject()
    container.add(b)

    assert group.get_render_owner() is viewport
    assert container.get_render_owner() is viewport


def test_parent_family_adopts_child_owner():
    viewport = Viewport(width=4)
    parent = VGroup(Dot(), Square())
    dot = Dot()
    viewport.own(dot)

    parent.add(dot)

    assert all(
        mob.get_render_owner() is viewport
        for mob in parent.get_family()
    )


def test_conflicting_owners_still_raise():
    viewport1 = Viewport(width=4)
    viewport2 = Viewport(width=4)
    a, b = Dot(), Dot()
    viewport1.own(a)
    viewport2.own(b)

    for parent_class in (VGroup, VMobject):
        parent = parent_class()
        parent.add(a)
        try:
            parent.add(b)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{parent_class.__name__} accepted two owners")
        assert b not in parent.submobjects


def test_removed_from_scene_can_join_new_container():
    scene = make_scene()
    label = Square()
    scene.add(label)
    assert label.get_render_owner() is scene

    scene.remove(label)
    assert label.get_render_owner() is None

    container = VMobject()
    container.add(label)
    assert label in container.submobjects


def test_partial_removal_keeps_displayed_members():
    scene = make_scene()
    a, b = Dot(), Dot()
    group = VGroup(a, b)
    scene.add(group)

    scene.remove(a)

    assert a.get_render_owner() is None
    assert b.get_render_owner() is scene
    assert b in scene.mobjects


def test_viewport_owner_survives_removal():
    scene = make_scene()
    viewport = Viewport(width=4)
    dot = Dot()
    viewport.own(dot)

    scene.add(dot)
    assert dot in viewport.mobjects
    assert dot not in scene.mobjects

    scene.remove(dot)
    assert dot not in viewport.mobjects
    assert dot.get_render_owner() is viewport

    scene.add(dot)
    assert dot in viewport.mobjects


def test_scene_mobject_cannot_join_viewport_tree():
    scene = make_scene()
    viewport = Viewport(width=4)
    axes = VGroup(Dot())
    viewport.own(axes)
    label = Square()
    scene.add(label)

    try:
        axes.add(label)
    except ValueError:
        pass
    else:
        raise AssertionError("scene mobject joined a viewport tree")


def test_viewport_default_size():
    viewport = Viewport()
    assert viewport.get_height() > 0


def test_animation_group_keeps_owners_apart():
    scene = make_scene()
    viewport = Viewport(width=4)
    inside, outside, fresh = Dot(), Square(), Circle()
    viewport.own(inside)
    scene.add(outside)

    group = AnimationGroup(FadeIn(inside), FadeIn(outside), FadeIn(fresh))

    assert inside.get_render_owner() is viewport
    assert outside.get_render_owner() is scene
    assert fresh.get_render_owner() is None

    scene.add(group.group)
    assert inside in viewport.mobjects
    assert outside in scene.mobjects and fresh in scene.mobjects
    assert inside not in scene.mobjects
    assert group.group not in scene.mobjects


def test_same_owner_animation_group_unchanged():
    a, b = Dot(), Square()
    group = AnimationGroup(FadeIn(a), FadeIn(b))
    assert type(group.group) is VGroup


if __name__ == "__main__":
    tests = [
        value for name, value in list(globals().items())
        if name.startswith("test_") and callable(value)
    ]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} passed")
