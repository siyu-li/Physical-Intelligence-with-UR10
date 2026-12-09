"""Day-1 starter: UR10e + Robotiq 2F-85 in MuJoCo, mink IK, scripted pick of a cube.

Usage:
  python ur10e_pick.py --menagerie /path/to/mujoco_menagerie          # headless, prints result
  python ur10e_pick.py --menagerie /path/to/mujoco_menagerie --view   # opens the viewer
Tested with mujoco 4.1.0, mink 1.4.0 (Dec 2026).
"""
import argparse, time
from pathlib import Path
import numpy as np
import mujoco
import mink

ARM_JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
              "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
HOME = np.array([-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0])


def build_model(menagerie: Path, cube_xy=(0.7, 0.0)):
    arm = mujoco.MjSpec.from_file(str(menagerie / "universal_robots_ur10e/scene.xml"))
    grip = mujoco.MjSpec.from_file(str(menagerie / "robotiq_2f85/2f85.xml"))
    # keyframes would no longer match the bigger qpos; we set the state by hand instead
    for k in list(arm.keys):
        arm.delete(k)
    for k in list(grip.keys):
        grip.delete(k)
    # match the gripper's physics options before attaching (avoids an attach-conflict warning)
    arm.option.impratio = 10                          # better grasp friction (menagerie issue #40)
    arm.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    # 1) attach gripper at the arm's flange site
    arm.site("attachment_site").attach_body(grip.body("base_mount"), "gripper/", "")
    # gravity compensation on every robot body: without it the position servos sag ~1 cm
    for b in arm.bodies:
        if b.name not in ("world", ""):
            b.gravcomp = 1.0
    # 2) table + cube
    wb = arm.worldbody
    table = wb.add_body(name="table", pos=[0.75, 0, 0.15])
    table.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.3, 0.4, 0.15], rgba=[0.6, 0.5, 0.4, 1])
    cube = wb.add_body(name="cube", pos=[cube_xy[0], cube_xy[1], 0.33])
    cube.add_freejoint(name="cube_free")
    cube.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.02] * 3, rgba=[0.8, 0.2, 0.2, 1],
                  mass=0.05, friction=[1.5, 0.01, 0.001])
    return arm.compile()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--menagerie", type=Path, required=True)
    ap.add_argument("--view", action="store_true")
    args = ap.parse_args()

    model = build_model(args.menagerie)
    data = mujoco.MjData(model)
    arm_qadr = [model.joint(j).qposadr[0] for j in ARM_JOINTS]
    arm_act = [model.actuator(n).id for n in
               ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"]]
    grip_act = model.actuator("gripper/fingers_actuator").id
    data.qpos[arm_qadr] = HOME
    data.ctrl[arm_act] = HOME
    mujoco.mj_forward(model, data)

    # mink IK on the same model; we only read back the 6 arm joints
    cfg = mink.Configuration(model)
    ee = mink.FrameTask("gripper/pinch", "site", position_cost=1.0, orientation_cost=0.5, lm_damping=1e-3)
    posture = mink.PostureTask(model, cost=1e-3)
    tasks = [ee, posture]
    down = mink.SO3.from_x_radians(np.pi)          # pinch z-axis pointing at the floor

    def ik_to(pos, iters=200):
        cfg.update(data.qpos.copy())
        posture.set_target_from_configuration(cfg)
        ee.set_target(mink.SE3.from_rotation_and_translation(down, np.asarray(pos)))
        for _ in range(iters):
            v = mink.solve_ik(cfg, tasks, 0.01, solver="daqp", damping=1e-3)
            cfg.integrate_inplace(v, 0.01)
            err = ee.compute_error(cfg)
            if np.linalg.norm(err[:3]) < 1e-3 and np.linalg.norm(err[3:]) < 1e-2:
                break
        return cfg.q[arm_qadr].copy()

    cube_pos = data.body("cube").xpos.copy()
    plan = [  # (target pinch position, gripper ctrl 0=open 255=closed, seconds)
        (cube_pos + [0, 0, 0.15], 0, 2.0),
        (cube_pos + [0, 0, 0.0], 0, 1.5),
        (cube_pos + [0, 0, 0.0], 255, 1.0),
        (cube_pos + [0, 0, 0.25], 255, 2.0),
    ]

    viewer = mujoco.viewer.launch_passive(model, data) if args.view else None
    for target, g, dur in plan:
        q_goal = ik_to(target)
        q_start = data.ctrl[arm_act].copy()
        steps = int(dur / model.opt.timestep)
        for i in range(steps):
            a = min(1.0, (i + 1) / (0.7 * steps))  # linear interpolation, then hold
            data.ctrl[arm_act] = (1 - a) * q_start + a * q_goal
            data.ctrl[grip_act] = g
            mujoco.mj_step(model, data)
            if viewer is not None and i % 10 == 0:
                viewer.sync(); time.sleep(10 * model.opt.timestep)
        print(f"target={np.round(target,3)}  pinch={np.round(data.site('gripper/pinch').xpos,3)}  "
              f"cube_z={data.body('cube').xpos[2]:.3f}")
    lifted = data.body("cube").xpos[2] > cube_pos[2] + 0.15
    print("SUCCESS: cube lifted" if lifted else "FAIL: cube not lifted")
    if viewer is not None:
        while viewer.is_running():
            time.sleep(0.1)


if __name__ == "__main__":
    import mujoco.viewer  # noqa: F401  (only needed with --view)
    main()
