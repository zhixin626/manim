from __future__ import annotations

from manimlib.animation.animation import Animation
from manimlib.animation.animation import prepare_animation
from manimlib.mobject.mobject import _AnimationBuilder
from manimlib.mobject.mobject import Group
from manimlib.mobject.mobject import MixedOwnerGroup
from manimlib.mobject.types.vectorized_mobject import VGroup
from manimlib.mobject.types.vectorized_mobject import VMobject
from manimlib.utils.bezier import integer_interpolate
from manimlib.utils.bezier import interpolate
from manimlib.utils.iterables import remove_list_redundancies
from manimlib.utils.simple_functions import clip
from manimlib.utils.rate_functions import linear

from typing import TYPE_CHECKING, Union, Iterable
AnimationType = Union[Animation, _AnimationBuilder]

if TYPE_CHECKING:
    from typing import Callable, Optional

    from manimlib.mobject.mobject import Mobject
    from manimlib.scene.scene import Scene


DEFAULT_LAGGED_START_LAG_RATIO = 0.05


class AnimationGroup(Animation):
    def __init__(
        self,
        *args: AnimationType | Iterable[AnimationType],
        run_time: float = -1,  # If negative, default to sum of inputed animation runtimes
        lag_ratio: float = 0.0,
        group: Optional[Mobject] = None,
        group_type: Optional[type] = None,
        **kwargs
    ):
        animations = args[0] if isinstance(args[0], Iterable) else args
        self.animations = [prepare_animation(anim) for anim in animations]
        self.build_animations_with_timings(lag_ratio)
        self.max_end_time = max((awt[2] for awt in self.anims_with_timings), default=0)
        self.run_time = self.max_end_time if run_time < 0 else run_time
        self.lag_ratio = lag_ratio
        mobs = remove_list_redundancies([a.mobject for a in self.animations])
        owners = {mob.get_render_owner() for mob in mobs}
        # 没传 group 时，下面打包出的组只是为了一起处理，不是要显示的物体，见 Scene.get_mobjects_to_display
        self.packs_mobjects = group is None
        if group is not None:
            self.group = group
        elif len(owners) > 1 and owners != {None}:
            # 子动画分属不同的 Scene / Viewport（或有的还未分配），只打包、不统一 owner，
            # 否则未分配的物体会被别人的 viewport 收养
            self.group = MixedOwnerGroup(*mobs)
        elif any(sm.z_index != 0 for mob in mobs for sm in mob.get_family()):
            # 要看整个家族：嵌套的 AnimationGroup 里，内层组自己的 z_index 是 0，设了 z_index 的是更深的成员
            # Scene 只按顶层物体的 z_index 排序，打包成普通 Group 时组的 z_index 是 0，
            # 成员自己的 z_index 就失效了（比如本该在遮罩上面的被压到下面）；
            # MixedOwnerGroup 在加进场景时会拆开，每个成员按自己的 z_index 排
            self.group = MixedOwnerGroup(*mobs)
        elif group_type is not None:
            self.group = group_type(*mobs)
        elif all(isinstance(anim.mobject, VMobject) for anim in animations):
            self.group = VGroup(*mobs)
        else:
            self.group = Group(*mobs)

        super().__init__(
            self.group,
            run_time=self.run_time,
            lag_ratio=lag_ratio,
            **kwargs
        )

    def get_all_mobjects(self) -> Mobject:
        return self.group

    def begin(self) -> None:
        # 和 Animation.begin 一样：给了 time_span 时，整段至少要跑到它的结束时刻
        if self.time_span is not None:
            self.run_time = max(self.time_span[1], self.run_time)
        self.group.set_animating_status(True)
        for anim in self.animations:
            anim.begin()
        # self.init_run_time()

    def finish(self) -> None:
        self.group.set_animating_status(False)
        for anim in self.animations:
            anim.finish()

    def clean_up_from_scene(self, scene: Scene) -> None:
        for anim in self.animations:
            anim.clean_up_from_scene(scene)

    def update_mobjects(self, dt: float) -> None:
        for anim in self.animations:
            anim.update_mobjects(dt)

    def calculate_max_end_time(self) -> None:
        self.max_end_time = max(
            (awt[2] for awt in self.anims_with_timings),
            default=0,
        )
        if self.run_time < 0:
            self.run_time = self.max_end_time

    def build_animations_with_timings(self, lag_ratio: float) -> None:
        """
        Creates a list of triplets of the form
        (anim, start_time, end_time)
        """
        self.anims_with_timings = []
        curr_time = 0
        for anim in self.animations:
            start_time = curr_time
            end_time = start_time + anim.get_run_time()
            self.anims_with_timings.append(
                (anim, start_time, end_time)
            )
            # Start time of next animation is based on the lag_ratio
            curr_time = interpolate(
                start_time, end_time, lag_ratio
            )

    def interpolate(self, alpha: float) -> None:
        # Note, if the run_time of AnimationGroup has been
        # set to something other than its default, these
        # times might not correspond to actual times,
        # e.g. of the surrounding scene.  Instead they'd
        # be a rescaled version.  But that's okay!
        # 先按 time_span 换算：组里的动画只在 time_span 那一段里跑完
        time = self.time_spanned_alpha(alpha) * self.max_end_time
        for anim, start_time, end_time in self.anims_with_timings:
            anim_time = end_time - start_time
            if anim_time == 0:
                sub_alpha = 0
            else:
                sub_alpha = clip((time - start_time) / anim_time, 0, 1)
            anim.interpolate(sub_alpha)


class Succession(AnimationGroup):
    """
    子动画一个接一个播放。
    - 每个子动画占它自己的 run_time（原来是把总时长平均分给每个子动画，run_time 不起作用）
    - rate_func 作用在整个过程上，默认 linear；子动画都用 linear、Succession 用 smooth，
      就是只在开头和结尾减速，段和段之间不停顿
    - 还没轮到的子动画，它第一次出现的物体先藏起来，轮到它 begin 时恢复原样
      （Scene 一开始就把所有子动画的物体都加进画面，不藏的话会提前显示出来，比如闪光的线、要长出来的点）
    - 播完的 remover 子动画，它的物体马上藏起来（remover 要等整个 play 结束才移出场景，
      不藏的话会停在 finish 恢复出的样子，比如闪光结束后整根线又亮着）；移出场景时再恢复原样
    """

    def __init__(
        self,
        *animations: Animation,
        lag_ratio: float = 1.0,
        rate_func: Callable[[float], float] = linear,
        **kwargs
    ):
        super().__init__(*animations, lag_ratio=lag_ratio, rate_func=rate_func, **kwargs)

    @staticmethod
    def _top_mobjects(animation: Animation) -> list[Mobject]:
        if isinstance(animation, AnimationGroup):
            return [mob for anim in animation.animations for mob in Succession._top_mobjects(anim)]
        return [animation.mobject]

    def begin(self) -> None:
        assert len(self.animations) > 0
        # 每个子动画里第一次出现的物体：前面的子动画没用到过的才算
        seen = set()
        self.hidden_states = []
        for index, anim in enumerate(self.animations):
            states = []
            for mob in self._top_mobjects(anim):
                ids = {id(sm) for sm in mob.get_family()}
                if index > 0 and not (ids & seen):
                    states.append((mob, mob.copy()))
                seen |= ids
            self.hidden_states.append(states)
        for states in self.hidden_states[1:]:
            for mob, _ in states:
                mob.set_opacity(0)
        self.finished_removers = []
        self.active_index = 0
        self.active_animation = self.animations[0]
        self.active_animation.begin()

    @staticmethod
    def _remover_mobjects(animation: Animation) -> list[Mobject]:
        # 子动画本身是组时，里面的 remover 也要算（比如组里的闪光：组不是 remover，闪光是）
        if animation.is_remover():
            return [animation.mobject]
        if isinstance(animation, AnimationGroup):
            return [mob for anim in animation.animations for mob in Succession._remover_mobjects(anim)]
        return []

    def _finish_active(self) -> None:
        self.active_animation.finish()
        for mob in self._remover_mobjects(self.active_animation):
            self.finished_removers.append((mob, mob.copy()))
            mob.set_opacity(0)

    def _advance_to(self, index: int) -> None:
        # 一帧里可能跨过好几个子动画（很短的子动画、跳帧），中间的也要依次开始、结束，状态才对
        while self.active_index < index:
            self._finish_active()
            self.active_index += 1
            for mob, state in self.hidden_states[self.active_index]:
                mob.become(state)
            self.active_animation = self.animations[self.active_index]
            self.active_animation.begin()

    def finish(self) -> None:
        self._advance_to(len(self.animations) - 1)
        self.active_animation.finish()

    def clean_up_from_scene(self, scene: Scene) -> None:
        for mob, state in self.finished_removers:
            mob.become(state)  # 已经要移出场景了，恢复原样，以后再用这个物体时不是透明的
        super().clean_up_from_scene(scene)

    def update_mobjects(self, dt: float) -> None:
        self.active_animation.update_mobjects(dt)

    def interpolate(self, alpha: float) -> None:
        time = self.rate_func(alpha) * self.max_end_time
        index = len(self.anims_with_timings) - 1
        for i, (_, start_time, end_time) in enumerate(self.anims_with_timings):
            if time < end_time:
                index = i
                break
        self._advance_to(max(index, self.active_index))
        _, start_time, end_time = self.anims_with_timings[self.active_index]
        duration = end_time - start_time
        sub_alpha = 1 if duration == 0 else clip((time - start_time) / duration, 0, 1)
        self.active_animation.interpolate(sub_alpha)


class LaggedStart(AnimationGroup):
    def __init__(
        self,
        *animations,
        lag_ratio: float = DEFAULT_LAGGED_START_LAG_RATIO,
        **kwargs
    ):
        super().__init__(*animations, lag_ratio=lag_ratio, **kwargs)


class LaggedStartMap(LaggedStart):
    def __init__(
        self,
        anim_func: Callable[[Mobject], Animation],
        group: Mobject,
        run_time: float = 2.0,
        lag_ratio: float = DEFAULT_LAGGED_START_LAG_RATIO,
        **kwargs
    ):
        anim_kwargs = dict(kwargs)
        anim_kwargs.pop("lag_ratio", None)
        super().__init__(
            *(anim_func(submob, **anim_kwargs) for submob in group),
            run_time=run_time,
            lag_ratio=lag_ratio,
            group=group
        )
