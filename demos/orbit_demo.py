"""
CameraFrame 的 turntable 转镜头：orbit、set_drag_up、toggle_drag_floor_plane。

turntable 只认一根"朝上方向" up：横着转绕 up 转，竖着转抬高或压低视角，不会翻过头顶。
up 是 z 就是原来 xy 地面的转法，up 是 y 就是 xz 地面，up 也可以是任意一张斜平面的法向。

代码里：
    frame.orbit(dtheta, dphi)               绕 frame.drag_up 转（默认 z）
    frame.orbit(dtheta, dphi, up=n)         这一次绕 n 转，不改 drag_up
    frame.orbit(30, 10, units=DEG)          用角度
    frame.set_drag_up(n)                    以后的 orbit 和按 d 拖动都绕 n
    frame.toggle_drag_floor_plane()         drag_up 在 z、y 之间切换，返回 "xy" 或 "xz"
    Rotate(frame, angle, axis=n)            只绕 n 转一个角度时，用现成的 Rotate 就够了

交互界面里（manimgl demos/orbit_demo.py OrbitDemo -se <行号>）：
    按住 d 拖动          turntable 转镜头，绕鼠标所在那个世界（主场景或某个 Viewport）的 drag_up
    command + f          鼠标所在那个世界的地面在 xy、xz 之间切换
    frame.set_drag_up(n) 在终端里输入，之后拖动就绕 n；viewport 用 vp.frame.set_drag_up(n)
    shift + d            复制当前镜头的 reorient(...)，粘回代码就能复现
"""
from manimlib import *


class OrbitDemo(InteractiveScene):
    def construct(self):
        # init
        frame = self.frame
        frame.reorient(-30, 70, 0)

        # start
        axes = ThreeDAxes((-3, 3), (-3, 3), (-3, 3))
        v1 = np.array([1, 0, 1])
        v2 = np.array([0, 1, 1])
        n = normalize(np.cross(v1, v2))
        plane = ParametricSurface(
            lambda u, v: axes.c2p(*(u * v1 + v * v2)),
            u_range=(-2, 2), v_range=(-2, 2),
        )
        plane.set_color(GREEN).set_opacity(0.4)
        normal_arrow = Arrow(axes.c2p(0, 0, 0), axes.c2p(*(2 * n)), buff=0).set_color(YELLOW)
        normal_label = Tex("n").set_color(YELLOW).next_to(normal_arrow.get_end(), UP, buff=0.1)
        floor_text = Text("drag_up = z").to_corner(UL).fix_in_frame()
        self.add(axes, plane, normal_arrow, normal_label, floor_text)

        # orbit around z
        self.play(frame.animate.orbit(dtheta=-60 * DEG), run_time=2)
        self.play(frame.animate.orbit(dphi=-30 * DEG), run_time=2)
        self.play(frame.animate.orbit(dphi=200 * DEG), run_time=2)
        self.play(frame.animate.reorient(-30, 70, 0), run_time=2)

        # orbit around n
        self.play(frame.animate.orbit(dtheta=90 * DEG, up=n), run_time=2)
        self.play(frame.animate.orbit(dphi=-40 * DEG, up=n), run_time=2)
        self.play(frame.animate.orbit(-90, 40, up=n, units=DEG), run_time=2)

        # set_drag_up
        frame.set_drag_up(n)
        self.play(
            frame.animate.orbit(dtheta=-90 * DEG),
            Transform(floor_text, Text("drag_up = n").to_corner(UL).fix_in_frame()),
            run_time=2,
        )

        # Rotate
        self.play(Rotate(frame, 90 * DEG, axis=n), run_time=2)

        # ambient orbit
        frame.add_updater(lambda m, dt: m.orbit(dtheta=30 * DEG * dt, up=n))
        self.wait(4)
        frame.clear_updaters()

        # toggle floor
        plane_name = frame.toggle_drag_floor_plane()
        self.play(
            Transform(floor_text, Text(f"drag_up = z ({plane_name})").to_corner(UL).fix_in_frame()),
            frame.animate.orbit(dtheta=-60 * DEG),
            run_time=2,
        )
        plane_name = frame.toggle_drag_floor_plane()
        self.play(
            Transform(floor_text, Text(f"drag_up = y ({plane_name})").to_corner(UL).fix_in_frame()),
            frame.animate.orbit(dtheta=-60 * DEG),
            run_time=2,
        )
        frame.toggle_drag_floor_plane()
        self.play(frame.animate.reorient(-30, 70, 0), run_time=2)

        # viewport
        self.play(FadeOut(VGroup(axes, normal_arrow, normal_label, floor_text)), FadeOut(plane))
        frame.to_default_state()
        viewport = Viewport(width=6, height=4)
        viewport.to_edge(RIGHT)
        vp_axes = ThreeDAxes((-3, 3), (-3, 3), (-3, 3))
        vp_plane = plane.copy().set_opacity(0.4)
        vp_arrow = normal_arrow.copy()
        viewport.add(vp_axes, vp_plane, vp_arrow)
        viewport.frame.reorient(-30, 70, 0)
        viewport.frame.set_drag_up(n)
        vp_text = Text("viewport.frame.drag_up = n").scale(0.6).next_to(viewport, UP)
        self.play(FadeIn(viewport), FadeIn(vp_text))
        self.play(viewport.frame.animate.orbit(dtheta=120 * DEG), run_time=3)
        self.play(viewport.frame.animate.orbit(dphi=-40 * DEG), run_time=2)
        self.wait()
