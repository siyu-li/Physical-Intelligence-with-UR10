"""Randomized pick-and-place eval + demo recorder: UR10e + Robotiq 2F-85, mink IK.

Each episode:
  * the cube is dropped at a random (x, y) with a random yaw about z,
  * the tray (and its target point) is placed at a random (x, y),
  * the gripper yaw is aligned with the cube faces. The cube is 90-degree symmetric, so the 4
    equivalent yaws are tried and the one whose IK converges with the least joint motion wins
    (the comfortable wrist yaw rotates with the shoulder pan, so a fixed world-frame window fails),
  * a scripted plan does pre-grasp -> descend -> close -> lift -> carry -> lower -> open -> retreat.
Success = cube resting inside the tray, within --success-radius of the target point, gripper open.

Two 128x128 cameras are rendered with mujoco.Renderer at --fps:
  * "top"               fixed, looking straight down at the table
  * "gripper/wrist_cam" rigidly attached to the gripper base_mount
Every episode is written to <out>/episode_XXX.npz (images, proprio, actions, metadata), and
<out>/summary.json holds the success rate. If imageio is installed an mp4 per episode is written too.

Usage:
  python scripts/ur10e_pick_place.py --menagerie third_party/mujoco_menagerie                  # 50 eps, record
  python scripts/ur10e_pick_place.py --menagerie third_party/mujoco_menagerie --no-record      # eval only (fast)
  python scripts/ur10e_pick_place.py --menagerie third_party/mujoco_menagerie --episodes 3 --view
"""
import argparse, json, os, time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")  # headless offscreen rendering; must be set before importing mujoco
import numpy as np
import mujoco
import mink

ARM_JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
              "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
ARM_ACTS = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"]
HOME = np.array([-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0])

TABLE_TOP = 0.30
CUBE_HALF = 0.02
TRAY_HALF = 0.08          # outer half-size of the tray
TRAY_WALL_H = 0.025       # wall height above the tray floor
TRAY_FLOOR_T = 0.005      # floor half-thickness
CUBE_RANGE = dict(x=(0.55, 0.90), y=(-0.30, 0.05))
TRAY_RANGE = dict(x=(0.60, 0.90), y=(0.17, 0.28))
INSTRUCTION = "pick up the red cube and place it in the blue tray"

TOP_CAM = "top"
WRIST_CAM = "gripper/wrist_cam"


def _look_at_quat(cam_pos, target, up_hint):
    """Quaternion (w,x,y,z) of a MuJoCo camera at cam_pos looking at target (camera looks along -z)."""
    f = np.asarray(target, float) - np.asarray(cam_pos, float)
    f /= np.linalg.norm(f)
    z = -f
    y = np.asarray(up_hint, float) - np.dot(up_hint, z) * z
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.column_stack([x, y, z]).flatten())
    return q


def build_model(menagerie: Path):
    arm = mujoco.MjSpec.from_file(str(menagerie / "universal_robots_ur10e/scene.xml"))
    grip = mujoco.MjSpec.from_file(str(menagerie / "robotiq_2f85/2f85.xml"))
    for k in list(arm.keys):
        arm.delete(k)
    for k in list(grip.keys):
        grip.delete(k)
    arm.option.impratio = 10
    arm.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC

    # wrist camera on the gripper base_mount. Fingers close along base_mount x, so the camera sits
    # off to the side along y and looks at a point just beyond the fingertips (pinch is at z~0.149).
    wrist_pos = np.array([0.0, 0.10, 0.06])
    grip.body("base_mount").add_camera(
        name="wrist_cam", pos=wrist_pos, fovy=70,
        quat=_look_at_quat(wrist_pos, [0, 0, 0.24], up_hint=[0, 0, 1]))

    arm.site("attachment_site").attach_body(grip.body("base_mount"), "gripper/", "")
    for b in arm.bodies:
        if b.name not in ("world", ""):
            b.gravcomp = 1.0

    wb = arm.worldbody
    table = wb.add_body(name="table", pos=[0.75, 0, TABLE_TOP / 2])
    table.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.3, 0.4, TABLE_TOP / 2], rgba=[0.6, 0.5, 0.4, 1])

    # fixed top-down camera: image "up" = +x (away from the robot base)
    wb.add_camera(name=TOP_CAM, pos=[0.72, 0.0, 1.45], fovy=50,
                  quat=_look_at_quat([0.72, 0, 1.45], [0.72, 0, 0], up_hint=[1, 0, 0]))

    # tray: mocap body so it can be moved every episode without adding dofs
    tray = wb.add_body(name="tray", pos=[0.75, 0.22, TABLE_TOP], mocap=True)
    blue = [0.2, 0.35, 0.8, 1]
    tray.add_geom(name="tray_floor", type=mujoco.mjtGeom.mjGEOM_BOX,
                  size=[TRAY_HALF, TRAY_HALF, TRAY_FLOOR_T], pos=[0, 0, TRAY_FLOOR_T], rgba=blue)
    wz = 2 * TRAY_FLOOR_T + TRAY_WALL_H / 2
    t = 0.004
    for name, pos, size in [
        ("tray_wall_px", [TRAY_HALF - t, 0, wz], [t, TRAY_HALF, TRAY_WALL_H / 2]),
        ("tray_wall_nx", [-TRAY_HALF + t, 0, wz], [t, TRAY_HALF, TRAY_WALL_H / 2]),
        ("tray_wall_py", [0, TRAY_HALF - t, wz], [TRAY_HALF, t, TRAY_WALL_H / 2]),
        ("tray_wall_ny", [0, -TRAY_HALF + t, wz], [TRAY_HALF, t, TRAY_WALL_H / 2]),
    ]:
        tray.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=size, pos=pos, rgba=blue)
    # target point: visual-only green disc at the tray centre
    tray.add_geom(name="target_marker", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.015, 0.0005, 0],
                  pos=[0, 0, 2 * TRAY_FLOOR_T + 0.0005], rgba=[0.1, 0.9, 0.2, 1], contype=0, conaffinity=0)
    tray.add_site(name="target", pos=[0, 0, 2 * TRAY_FLOOR_T], size=[0.005] * 3, rgba=[0, 1, 0, 0])

    cube = wb.add_body(name="cube", pos=[0.7, 0, TABLE_TOP + CUBE_HALF])
    cube.add_freejoint(name="cube_free")
    cube.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[CUBE_HALF] * 3, rgba=[0.8, 0.2, 0.2, 1],
                  mass=0.05, friction=[1.5, 0.01, 0.001])
    return arm.compile()


def wrap_pi(theta):
    return (theta + np.pi) % (2 * np.pi) - np.pi


class PickPlace:
    def __init__(self, model, render=True, fps=10):
        self.m = model
        self.d = mujoco.MjData(model)
        self.arm_qadr = np.array([model.joint(j).qposadr[0] for j in ARM_JOINTS])
        self.arm_act = np.array([model.actuator(n).id for n in ARM_ACTS])
        self.grip_act = model.actuator("gripper/fingers_actuator").id
        self.grip_qadr = model.joint("gripper/right_driver_joint").qposadr[0]
        self.cube_qadr = model.joint("cube_free").qposadr[0]
        self.tray_mocap = model.body("tray").mocapid[0]

        self.cfg = mink.Configuration(model)
        self.ee = mink.FrameTask("gripper/pinch", "site", position_cost=1.0, orientation_cost=0.5,
                                 lm_damping=1e-3)
        self.posture = mink.PostureTask(model, cost=1e-3)
        self.tasks = [self.ee, self.posture]

        self.render = render
        self.renderer = mujoco.Renderer(model, 128, 128) if render else None
        self.substeps = max(1, int(round(1.0 / (fps * model.opt.timestep))))

    # ---------------------------------------------------------------- setup
    def reset(self, rng):
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        d.qpos[self.arm_qadr] = HOME
        d.ctrl[self.arm_act] = HOME
        d.ctrl[self.grip_act] = 0

        tray_xy = np.array([rng.uniform(*TRAY_RANGE["x"]), rng.uniform(*TRAY_RANGE["y"])])
        d.mocap_pos[self.tray_mocap] = [tray_xy[0], tray_xy[1], TABLE_TOP]

        cube_xy = np.array([rng.uniform(*CUBE_RANGE["x"]), rng.uniform(*CUBE_RANGE["y"])])
        cube_yaw = rng.uniform(-np.pi, np.pi)
        d.qpos[self.cube_qadr:self.cube_qadr + 3] = [cube_xy[0], cube_xy[1], TABLE_TOP + CUBE_HALF + 0.002]
        d.qpos[self.cube_qadr + 3:self.cube_qadr + 7] = [np.cos(cube_yaw / 2), 0, 0, np.sin(cube_yaw / 2)]
        mujoco.mj_forward(m, d)
        for _ in range(200):  # let the cube settle (0.4 s)
            mujoco.mj_step(m, d)
        return dict(cube_xy=cube_xy, cube_yaw=cube_yaw, tray_xy=tray_xy,
                    target=d.site("target").xpos.copy())

    # ---------------------------------------------------------------- IK
    def ik_to(self, pos, yaw, q_seed, iters=300):
        self.cfg.update(q_seed)
        self.posture.set_target_from_configuration(self.cfg)
        rot = mink.SO3.from_z_radians(yaw) @ mink.SO3.from_x_radians(np.pi)  # pinch z pointing down
        self.ee.set_target(mink.SE3.from_rotation_and_translation(rot, np.asarray(pos)))
        for _ in range(iters):
            v = mink.solve_ik(self.cfg, self.tasks, 0.01, solver="daqp", damping=1e-3)
            self.cfg.integrate_inplace(v, 0.01)
            err = self.ee.compute_error(self.cfg)
            if np.linalg.norm(err[:3]) < 1e-3 and np.linalg.norm(err[3:]) < 1e-2:
                break
        return self.cfg.q[self.arm_qadr].copy(), float(np.linalg.norm(err[:3]))

    def choose_grasp_yaw(self, pos, cube_yaw, q_seed):
        """Of the 4 gripper yaws aligned with the cube faces, the reachable one closest in joint space."""
        best = None
        for k in range(4):
            yaw = wrap_pi(cube_yaw + k * np.pi / 2)
            q, err = self.ik_to(pos, yaw, q_seed)
            cost = np.abs(q - q_seed[self.arm_qadr]).sum() + (1e3 if err > 5e-3 else 0.0)
            if best is None or cost < best[0]:
                best = (cost, yaw)
        return best[1]

    # ---------------------------------------------------------------- obs
    def observe(self):
        d = self.d
        obs = dict(
            qpos_arm=d.qpos[self.arm_qadr].copy(),
            gripper=np.array([d.qpos[self.grip_qadr] / 0.8]),            # 0 open .. ~1 closed
            ee_pos=d.site("gripper/pinch").xpos.copy(),
            ee_quat=self._site_quat("gripper/pinch"),
            cube_pos=d.body("cube").xpos.copy(),
            cube_quat=d.body("cube").xquat.copy(),
        )
        if self.render:
            for cam in (TOP_CAM, WRIST_CAM):
                self.renderer.update_scene(d, camera=cam)
                obs["img_" + cam.split("/")[-1]] = self.renderer.render().copy()
        return obs

    def _site_quat(self, name):
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, self.d.site(name).xmat)
        return q

    # ---------------------------------------------------------------- episode
    def run_episode(self, rng, viewer=None, record=True):
        m, d = self.m, self.d
        info = self.reset(rng)
        cube0 = d.body("cube").xpos.copy()
        yaw = self.choose_grasp_yaw(cube0 + [0, 0, 0.15], info["cube_yaw"], d.qpos.copy())
        target = info["target"]
        place_z = target[2] + CUBE_HALF + 0.012           # release the cube ~1 cm above the tray floor

        G_OPEN, G_CLOSE = 0, 255
        # (name, pinch target position, gripper cmd, duration [s])
        plan = [
            ("pregrasp", cube0 + [0, 0, 0.15], G_OPEN, 2.0),
            ("descend", cube0 + [0, 0, 0.0], G_OPEN, 1.5),
            ("grasp", cube0 + [0, 0, 0.0], G_CLOSE, 1.0),
            ("lift", cube0 + [0, 0, 0.20], G_CLOSE, 1.5),
            ("carry", np.r_[target[:2], cube0[2] + 0.20], G_CLOSE, 2.0),
            ("lower", np.r_[target[:2], place_z], G_CLOSE, 1.5),
            ("release", np.r_[target[:2], place_z], G_OPEN, 0.8),
            ("retreat", np.r_[target[:2], place_z + 0.15], G_OPEN, 1.2),
        ]

        frames = {} if record else None
        q_seed = d.qpos.copy()
        max_ik_err, lifted, step = 0.0, False, 0
        for phase_id, (name, pos, g, dur) in enumerate(plan):
            q_goal, ik_err = self.ik_to(pos, yaw, q_seed)
            max_ik_err = max(max_ik_err, ik_err)
            q_seed = q_seed.copy(); q_seed[self.arm_qadr] = q_goal
            q_start = d.ctrl[self.arm_act].copy()
            n = int(dur / m.opt.timestep)
            for i in range(n):
                a = min(1.0, (i + 1) / (0.7 * n))         # linear interpolation, then hold
                d.ctrl[self.arm_act] = (1 - a) * q_start + a * q_goal
                d.ctrl[self.grip_act] = g
                if record and step % self.substeps == 0:
                    obs = self.observe()
                    obs["action"] = np.r_[d.ctrl[self.arm_act], g / 255.0]   # abs joint targets + grip
                    obs["phase"] = np.array(phase_id)
                    for k, v in obs.items():
                        frames.setdefault(k, []).append(v)
                mujoco.mj_step(m, d)
                step += 1
                if viewer is not None and i % 10 == 0:
                    viewer.sync(); time.sleep(10 * m.opt.timestep)
            if name == "carry":
                lifted = d.body("cube").xpos[2] > cube0[2] + 0.12
        for _ in range(250):                                 # let the cube settle after release
            mujoco.mj_step(m, d)

        cube = d.body("cube").xpos
        dist = float(np.linalg.norm(cube[:2] - target[:2]))
        in_tray = bool(np.all(np.abs(cube[:2] - info["tray_xy"]) < TRAY_HALF - 0.004 - CUBE_HALF * 0.9)
                       and cube[2] < target[2] + 2 * CUBE_HALF)
        result = dict(cube_init=cube0.tolist(), cube_yaw=float(info["cube_yaw"]), grip_yaw=float(yaw),
                      target=target.tolist(), cube_final=cube.tolist(), dist_to_target=dist,
                      lifted=bool(lifted), in_tray=in_tray, max_ik_err=max_ik_err)
        return result, frames


def save_episode(path: Path, frames, result, success, fps):
    arrays = {k: np.stack(v) for k, v in frames.items()}
    np.savez_compressed(path, **arrays, success=success, fps=fps, instruction=INSTRUCTION,
                        phase_names=np.array(["pregrasp", "descend", "grasp", "lift", "carry",
                                              "lower", "release", "retreat"]),
                        meta=json.dumps(result))
    try:
        import imageio.v2 as imageio
        video = np.concatenate([arrays["img_top"], arrays["img_wrist_cam"]], axis=2)  # side by side
        imageio.mimwrite(path.with_suffix(".mp4"), video, fps=fps)
    except ImportError:
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--menagerie", type=Path, required=True)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fps", type=int, default=10, help="camera / action recording rate")
    ap.add_argument("--success-radius", type=float, default=0.05,
                    help="max xy distance of the cube from the target point [m]")
    ap.add_argument("--out", type=Path, default=Path("data/pick_place"))
    ap.add_argument("--no-record", action="store_true", help="skip rendering/saving (eval only)")
    ap.add_argument("--view", action="store_true", help="open the passive viewer")
    args = ap.parse_args()

    model = build_model(args.menagerie)
    record = not args.no_record
    env = PickPlace(model, render=record, fps=args.fps)
    rng = np.random.default_rng(args.seed)
    if record:
        args.out.mkdir(parents=True, exist_ok=True)

    viewer = None
    if args.view:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(model, env.d)

    results, t0 = [], time.time()
    for ep in range(args.episodes):
        res, frames = env.run_episode(rng, viewer=viewer, record=record)
        res["success"] = bool(res["in_tray"] and res["dist_to_target"] < args.success_radius)
        res["episode"] = ep
        results.append(res)
        if record:
            save_episode(args.out / f"episode_{ep:03d}.npz", frames, res, res["success"], args.fps)
        print(f"[{ep + 1:3d}/{args.episodes}] cube=({res['cube_init'][0]:.2f},{res['cube_init'][1]:+.2f}) "
              f"yaw={np.degrees(res['cube_yaw']):+6.1f}  grip_yaw={np.degrees(res['grip_yaw']):+6.1f}  "
              f"lifted={res['lifted']!s:5}  d_target={res['dist_to_target'] * 100:5.1f}cm  "
              f"{'SUCCESS' if res['success'] else 'FAIL'}"
              + (f"  (ik_err={res['max_ik_err'] * 1000:.1f}mm)" if res["max_ik_err"] > 5e-3 else ""))

    n_ok = sum(r["success"] for r in results)
    n_lift = sum(r["lifted"] for r in results)
    summary = dict(episodes=args.episodes, successes=n_ok, success_rate=n_ok / args.episodes,
                   grasp_rate=n_lift / args.episodes, seed=args.seed, fps=args.fps,
                   success_radius=args.success_radius, wall_time_s=time.time() - t0, results=results)
    print(f"\nSuccess rate: {n_ok}/{args.episodes} = {100 * n_ok / args.episodes:.1f}%   "
          f"(grasp/lift rate {100 * n_lift / args.episodes:.1f}%)   {summary['wall_time_s']:.0f}s")
    if record:
        with open(args.out / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        print(f"Saved {args.episodes} episodes + summary.json to {args.out}/")
    if viewer is not None:
        while viewer.is_running():
            time.sleep(0.1)


if __name__ == "__main__":
    main()
