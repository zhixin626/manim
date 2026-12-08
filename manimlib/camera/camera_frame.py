from __future__ import annotations

import math
import warnings

import numpy as np
from scipy.spatial.transform import Rotation

from manimlib.constants import DEG, RADIANS
from manimlib.constants import FRAME_SHAPE
from manimlib.constants import DOWN, LEFT, ORIGIN, OUT, RIGHT, UP
from manimlib.constants import PI
from manimlib.constants import GREY
from manimlib.mobject.frame import Rectangle
from manimlib.mobject.mobject import Mobject
from manimlib.utils.space_ops import get_norm
from manimlib.utils.space_ops import normalize
from manimlib.utils.simple_functions import clip

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Callable
    from manimlib.typing import Vect3


class CameraFrame(Mobject):
    def __init__(
        self,
        frame_shape: tuple[float, float] = FRAME_SHAPE,
        center_point: Vect3 = ORIGIN,
        # Field of view in the y direction
        fovy: float = 45 * DEG,
        euler_axes: str = "zxz",
        # This keeps it ordered first in a scene
        z_index=-1,
        **kwargs,
    ):
        super().__init__(z_index=z_index, **kwargs)

        self.uniforms["orientation"] = Rotation.identity().as_quat()
        self.uniforms["fovy"] = fovy

        self.default_orientation = Rotation.identity()
        self.default_shape = tuple(frame_shape)
        self.view_matrix = np.identity(4)
        self.id4x4 = np.identity(4)
        self.camera_location = OUT  # This will be updated by set_points
        self.euler_axes = euler_axes
        # 工作平面（set_work_plane）：交互时 r 正对它，按住 d 拖动以它的 xy 为地面。
        # 只管交互的手感，reorient 和 shift + d 复制出来的 reorient 都还是世界坐标
        self.work_basis = None  # 3x3，三列是工作平面的 x、y、z
        self.work_center = None
        self.use_work_plane = False

        self.set_points(np.array([ORIGIN, LEFT, RIGHT, DOWN, UP]))
        self.set_width(frame_shape[0], stretch=True)
        self.set_height(frame_shape[1], stretch=True)
        self.move_to(center_point)

    def set_orientation(self, rotation: Rotation):
        self.uniforms["orientation"][:] = rotation.as_quat()
        return self

    def get_orientation(self):
        return Rotation.from_quat(self.uniforms["orientation"])

    def make_orientation_default(self):
        self.default_orientation = self.get_orientation()
        return self

    def make_shape_default(self):
        self.default_shape = self.get_shape()
        return self

    def to_default_state(self):
        self.set_shape(*self.default_shape)
        self.center()
        self.set_orientation(self.default_orientation)
        return self

    def get_euler_angles(self, orientation: Rotation | None = None) -> np.ndarray:
        """(theta, phi, gamma)；orientation 不给就是这个镜头当前的朝向"""
        if orientation is None:
            orientation = self.get_orientation()
        if np.isclose(orientation.as_quat(), [0, 0, 0, 1]).all():
            return np.zeros(3)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)  # Ignore UserWarnings
            angles = orientation.as_euler(self.euler_axes)[::-1]
        # Handle Gimble lock case
        if self.euler_axes == "zxz":
            if np.isclose(angles[1], 0, atol=1e-2):
                angles[0] = angles[0] + angles[2]
                angles[2] = 0
            if np.isclose(angles[1], PI, atol=1e-2):
                angles[0] = angles[0] - angles[2]
                angles[2] = 0
        return angles

    def get_theta(self):
        return self.get_euler_angles()[0]

    def get_phi(self):
        return self.get_euler_angles()[1]

    def get_gamma(self):
        return self.get_euler_angles()[2]

    def fit_to(self, mobject: Mobject, fill: float = 0.9, align: Vect3 = ORIGIN) -> Self:
        """
        镜头框住 mobject，只描述结束时的画面：
            fill   物体在更紧的那个方向上占画面的比例，1 是贴边。用比例不用绝对距离（buff）：
                   物体大小、包围盒形状各不相同，同样的 buff 有时几乎看不出、有时一大片空白
            align  物体在画面里靠哪边，写法和 next_to 的 aligned_edge 一样：ORIGIN 居中，
                   DL 靠左下，LEFT 靠左、上下居中……靠边时离那条边的距离是 (1 - fill) / 2 个
                   更紧方向的画面长度，也就是居中时那个方向两边各剩的那一截；多出来的空间放在反方向
        可以和 .animate 一起用：frame.animate.fit_to(box, fill=0.9, align=DL)。
        动画时绕起止两个画面里相对位置相同的那一点推拉（见 interpolate），不用另外指定不动点。
        """
        aspect = self.get_width() / self.get_height()
        mob_width, mob_height = mobject.get_width(), mobject.get_height()
        height = max(mob_height, mob_width / aspect) / fill
        width = height * aspect
        if mob_height >= mob_width / aspect:  # 上下更紧
            margin = (height - mob_height) / 2
        else:
            margin = (width - mob_width) / 2
        self.set_height(height)

        center = mobject.get_center().copy()
        for dim, size in ((0, width), (1, height)):
            if align[dim] < 0:  # 物体靠这一维的负方向：物体的边离画面的边 margin
                center[dim] = mobject.get_bounding_box_point(-np.eye(3)[dim])[dim] - margin + size / 2
            elif align[dim] > 0:
                center[dim] = mobject.get_bounding_box_point(np.eye(3)[dim])[dim] + margin - size / 2
        self.move_to(center)
        return self

    def get_scale(self):
        return self.get_height() / FRAME_SHAPE[1]

    def get_inverse_camera_rotation_matrix(self):
        return self.get_orientation().as_matrix().T

    def get_view_matrix(self, refresh=False):
        """
        Returns a 4x4 for the affine transformation mapping a point
        into the camera's internal coordinate system
        """
        if self._data_has_changed:
            shift = self.id4x4.copy()
            rotation = self.id4x4.copy()

            scale = self.get_scale()
            shift[:3, 3] = -self.get_center()
            rotation[:3, :3] = self.get_inverse_camera_rotation_matrix()
            np.dot(rotation, shift, out=self.view_matrix)
            if scale > 0:
                self.view_matrix[:3, :4] /= scale

        return self.view_matrix

    def get_inv_view_matrix(self):
        return np.linalg.inv(self.get_view_matrix())

    @Mobject.affects_data
    def interpolate(self, mobject1, mobject2, alpha, *args, **kwargs):
        super().interpolate(mobject1, mobject2, alpha, *args, **kwargs)
        # 缩放按倍数插值：人看缩放看的是放大倍数，镜头高度线性变化时倍数越变越快，
        # 推近时像 rush_into、拉远时像 rush_from。改成高度按几何级数变化，
        # 中心绕起止两个画面里相对位置不变的那个点同步缩放，平移和缩放才匀称
        if not (isinstance(mobject1, CameraFrame) and isinstance(mobject2, CameraFrame)):
            return self
        h1, h2 = mobject1.get_height(), mobject2.get_height()
        w1, w2 = mobject1.get_width(), mobject2.get_width()
        if min(h1, h2, w1, w2) <= 0 or abs(math.log(h2 / h1)) < 1e-3:
            return self  # 基本没缩放：保持线性插值
        ratio = (h2 / h1)**alpha
        c1, c2 = mobject1.get_center(), mobject2.get_center()
        fixed_point = (c2 * h1 - c1 * h2) / (h1 - h2)
        center = fixed_point + (c1 - fixed_point) * ratio
        height = h1 * ratio
        width = w1 * (w2 / w1)**alpha
        self.set_points(np.array([
            center,
            center + 0.5 * width * LEFT,
            center + 0.5 * width * RIGHT,
            center + 0.5 * height * DOWN,
            center + 0.5 * height * UP,
        ]))
        return self

    @Mobject.affects_data
    def rotate(self, angle: float, axis: np.ndarray = OUT, **kwargs):
        rot = Rotation.from_rotvec(angle * normalize(axis))
        self.set_orientation(rot * self.get_orientation())
        return self

    def set_euler_angles(
        self,
        theta: float | None = None,
        phi: float | None = None,
        gamma: float | None = None,
        units: float = RADIANS
    ):
        eulers = self.get_euler_angles()  # theta, phi, gamma
        for i, var in enumerate([theta, phi, gamma]):
            if var is not None:
                eulers[i] = var * units
        if all(eulers == 0):
            rot = Rotation.identity()
        else:
            rot = Rotation.from_euler(self.euler_axes, eulers[::-1])
        self.set_orientation(rot)
        return self

    def increment_euler_angles(
        self,
        dtheta: float = 0,
        dphi: float = 0,
        dgamma: float = 0,
        units: float = RADIANS
    ):
        angles = self.get_euler_angles()
        new_angles = angles + np.array([dtheta, dphi, dgamma]) * units

        # Limit range for phi
        if self.euler_axes == "zxz":
            new_angles[1] = clip(new_angles[1], 0, PI)
        elif self.euler_axes == "zxy":
            new_angles[1] = clip(new_angles[1], -PI / 2, PI / 2)

        new_rot = Rotation.from_euler(self.euler_axes, new_angles[::-1])
        self.set_orientation(new_rot)
        return self

    def set_euler_axes(self, seq: str):
        self.euler_axes = seq

    # 工作平面
    def set_work_plane(
        self,
        x: Vect3,
        y: Vect3,
        center: Vect3 | None = None,
        activate: bool = False,
    ) -> Self:
        """
        设工作平面。设了不自动启用：交互时按 command / ctrl + f 切到它，之后 r 正对它、按住 d 拖动以它的 xy 为地面
        （再按一次切回世界的 xy）：
            frame.set_work_plane(v1, v2)                  v1、v2 是平面里任意两个不平行的向量，不用垂直
            frame.set_work_plane(v1, v2, center=p)        r 的时候画面中心移到 p；不给就保持当时的中心
            frame.set_work_plane(v1, v2, activate=True)   设完立即启用（代码里也可以之后调 toggle_work_plane()）
        activate 不给时，启用状态保持原样：已经启用着的，换一张平面还是启用着。
        x 方向严格保留，z 是 x × y 的方向，y 再取 z × x：所以 r 时 x 朝右，y 只决定从平面的哪一面看，
        想从另一面看就把两个参数对调。不改画面，也不影响渲染
        """
        x = normalize(np.array(x, dtype=float))
        z = np.cross(x, np.array(y, dtype=float))
        if get_norm(z) < 1e-8:
            raise ValueError("set_work_plane: x 和 y 不能平行")
        z = normalize(z)
        self.work_basis = np.column_stack([x, np.cross(z, x), z])
        self.work_center = None if center is None else np.array(center, dtype=float)
        if activate:
            self.use_work_plane = True
        return self

    def toggle_work_plane(self) -> bool:
        """交互时的地面在世界 xy 和工作平面之间切换，返回现在是否用工作平面；没设过工作平面就一直是世界 xy"""
        self.use_work_plane = self.work_basis is not None and not self.use_work_plane
        return self.use_work_plane

    def get_drag_basis(self) -> np.ndarray:
        """交互时用的坐标系（三列 x、y、z）：用工作平面时是它，否则是世界坐标"""
        if self.use_work_plane and self.work_basis is not None:
            return self.work_basis
        return np.identity(3)

    def drag_euler_angles(self, dtheta: float = 0, dphi: float = 0) -> Self:
        """
        按住 d 拖动时转镜头：和世界里的 increment_euler_angles(dtheta, dphi) 手感一样（zxz，phi 限制在 0 到 PI），
        只是 theta、phi 量在 get_drag_basis() 这套坐标里，所以地面是工作平面的 xy
        """
        basis = Rotation.from_matrix(self.get_drag_basis())
        local = basis.inv() * self.get_orientation()
        theta, phi, gamma = self.get_euler_angles(local)
        local = Rotation.from_euler("zxz", [gamma, clip(phi + dphi, 0, PI), theta + dtheta])
        self.set_orientation(basis * local)
        return self

    def get_reset_target(self) -> CameraFrame:
        """r 的目标画面：用工作平面时正对它（x 朝右，y 朝上，中心按 set_work_plane 的 center），否则回默认状态"""
        target = self.copy()
        if not (self.use_work_plane and self.work_basis is not None):
            return target.to_default_state()
        target.set_orientation(Rotation.from_matrix(self.work_basis))
        if self.work_center is not None:
            target.move_to(self.work_center)
        return target

    def reorient(
        self,
        theta_degrees: float | None = None,
        phi_degrees: float | None = None,
        gamma_degrees: float | None = None,
        center: Vect3 | tuple[float, float, float] | None = None,
        height: float | None = None
    ):
        """
        Shortcut for set_euler_angles, defaulting to taking
        in angles in degrees
        """
        self.set_euler_angles(theta_degrees, phi_degrees, gamma_degrees, units=DEG)
        if center is not None:
            self.move_to(np.array(center))
        if height is not None:
            self.set_height(height)
        return self

    def set_theta(self, theta: float):
        return self.set_euler_angles(theta=theta)

    def set_phi(self, phi: float):
        return self.set_euler_angles(phi=phi)

    def set_gamma(self, gamma: float):
        return self.set_euler_angles(gamma=gamma)

    def increment_theta(self, dtheta: float, units=RADIANS):
        self.increment_euler_angles(dtheta=dtheta, units=units)
        return self

    def increment_phi(self, dphi: float, units=RADIANS):
        self.increment_euler_angles(dphi=dphi, units=units)
        return self

    def increment_gamma(self, dgamma: float, units=RADIANS):
        self.increment_euler_angles(dgamma=dgamma, units=units)
        return self

    def add_ambient_rotation(self, angular_speed=1 * DEG):
        self.add_updater(lambda m, dt: m.increment_theta(angular_speed * dt))
        return self

    @Mobject.affects_data
    def set_focal_distance(self, focal_distance: float):
        self.uniforms["fovy"] = 2 * math.atan(0.5 * self.get_height() / focal_distance)
        return self

    @Mobject.affects_data
    def set_field_of_view(self, field_of_view: float):
        self.uniforms["fovy"] = field_of_view
        return self

    def get_shape(self):
        return (self.get_width(), self.get_height())

    def get_aspect_ratio(self):
        width, height = self.get_shape()
        return width / height

    def get_center(self) -> np.ndarray:
        # Assumes first point is at the center
        return self.get_points()[0]

    def get_width(self) -> float:
        points = self.get_points()
        return points[2, 0] - points[1, 0]

    def get_height(self) -> float:
        points = self.get_points()
        return points[4, 1] - points[3, 1]

    def get_focal_distance(self) -> float:
        return 0.5 * self.get_height() / math.tan(0.5 * self.uniforms["fovy"])

    def get_field_of_view(self) -> float:
        return self.uniforms["fovy"]

    def get_implied_camera_location(self) -> np.ndarray:
        if self._data_has_changed:
            to_camera = self.get_inverse_camera_rotation_matrix()[2]
            dist = self.get_focal_distance()
            self.camera_location = self.get_center() + dist * to_camera
        return self.camera_location

    def to_fixed_frame_point(self, point: Vect3, relative: bool = False):
        view = self.get_view_matrix()
        point4d = [*point, 0 if relative else 1]
        return np.dot(point4d, view.T)[:3]

    def from_fixed_frame_point(self, point: Vect3, relative: bool = False):
        inv_view = self.get_inv_view_matrix()
        point4d = [*point, 0 if relative else 1]
        return np.dot(point4d, inv_view.T)[:3]

    def get_pretend_mobject_fix_in_frame_func(
        self,
    ) -> Callable[[np.ndarray], np.ndarray]:
        inv_view = self.get_inv_view_matrix()
        rotation = inv_view[:3, :3]
        translation = inv_view[:3, 3]
        return lambda points: points @ rotation.T + translation

    def pretend_mobject_fix_in_frame(self, mob: Mobject) -> Mobject:
        """
        Convert a fixed-in-frame mobject to equivalent world coordinates.
        """
        func = self.get_pretend_mobject_fix_in_frame_func()
        if mob.is_fixed_in_frame():
            mob.unfix_from_frame()
        mob.apply_points_function(func, about_point=None, about_edge=None)
        return mob

    def get_frame_rectangle(self):
        width,height=self.get_width(),self.get_height()
        rec=Rectangle(width,height,fill_color=GREY,fill_opacity=0.5,stroke_opacity=0)
        func = self.get_pretend_mobject_fix_in_frame_func()
        rec.apply_points_function(func, about_point=None, about_edge=None)
        return rec
