"""Team practice-key asset, simulated placement, and complete kinematic rehearsals."""
from __future__ import annotations

import copy
import getpass
import html
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

from .astra import AstraAgent, AstraClient, MODEL
from .audio import read_wav, wav_bytes
from .contracts import Action, CartesianTarget, Decision, Mode, Observation, Phase
from .full_setup import ambient_enhancement, ambient_window
from .hybrid import ROOT, SimArm, mix_recording, png_bytes


ASSETS = ROOT.parent / "qian_ying/simulator"
SLOT_HALF = (.011, .003)
BLADE_CENTER_OFFSET = .00375  # from the team's lock/key geometry check
CLEAR_DEPTH = .055


@dataclass(frozen=True)
class Setup:
    name: str
    platform_xy: tuple[float, float]
    slot_xy: tuple[float, float]
    snr: float
    key_yaw: float = 0.0
    offset: float = 0.0
    expected: str = "virtual_seating_verified"
    lock_yaw_deg: float | None = None
    lock_drop_m: float = 0.0
    expected_pickup: bool = True

    @property
    def slot_yaw(self):
        if self.lock_yaw_deg is not None:
            return math.radians(self.lock_yaw_deg)
        # Align the supplied slot's long X dimension with the gripper jaw axis.
        return math.atan2(self.slot_xy[1], self.slot_xy[0] - .0388353) - math.pi/2


SETUPS = {
    "baseline": Setup("baseline", (.275, 0.), (.20, .20), 6., expected="held_before_handoff"),
    "left": Setup("left", (.275, -.045), (.23, .19), 0., 7., expected="held_before_handoff"),
    "right": Setup("right", (.275, .045), (.23, -.19), -6., -7., expected="held_before_handoff", expected_pickup=False),
    "lowered": Setup("lowered", (.275, 0.), (.13, .19), 6., lock_yaw_deg=51.7243, lock_drop_m=.18),
    "lowered_left": Setup("lowered_left", (.275, 0.), (.16, .19), 0., lock_yaw_deg=44.7300, lock_drop_m=.18),
    "lowered_right": Setup("lowered_right", (.275, 0.), (.17, -.19), -6., lock_yaw_deg=-68.1328, lock_drop_m=.18),
    "misaligned": Setup("misaligned", (.275, 0.), (.13, .19), 6., offset=.008, expected="held_without_seating", lock_yaw_deg=51.7243, lock_drop_m=.18),
    "as_supplied": Setup("as_supplied", (.275, 0.), (.165, .137), 6., expected="held_before_handoff", lock_yaw_deg=0.),
}


def numbers(values):
    return " ".join(str(float(v)) for v in values)


def box(parent, name, pos, size, rgba):
    ET.SubElement(parent, "geom", name=name, type="box", pos=numbers(pos), size=numbers(size),
                  rgba=rgba, contype="0", conaffinity="0")


def load_scene(root, world, setup: Setup, *, legacy_geometry=False):
    """Reuse the teammate's MJCF bodies and checked-in mesh includes."""
    source = ET.parse(ASSETS / "key_platform.xml").getroot()
    defaults = root.find("default")
    if defaults is None:
        root.append(copy.deepcopy(source.find("default")))
    else:
        for node in source.find("default"):
            defaults.append(copy.deepcopy(node))
    assets = root.find("asset")
    for node in source.find("asset"):
        if node.tag == "include":
            for asset in ET.parse(ASSETS / node.get("file")).getroot():
                assets.append(copy.deepcopy(asset))
        else:
            assets.append(copy.deepcopy(node))
    source_world = source.find("worldbody")
    floor = copy.deepcopy(source_world.find("geom[@name='floor']"))
    floor.set("pos", numbers((0, 0, -setup.lock_drop_m)))
    world.append(floor)
    if not legacy_geometry:
        world.remove(world.find("geom[@name='table_proxy']"))
    platform = copy.deepcopy(source_world.find("body[@name='key_platform']"))
    platform.set("pos", numbers((*setup.platform_xy, .0175)))
    if legacy_geometry:
        platform.find("geom[@name='platform_top']").set("size", ".055 .042 .0175")
        platform.find("site[@name='platform_edge']").set("pos", "-.055 0 .0175")
    world.append(platform)
    key = copy.deepcopy(source_world.find("body[@name='practice_key']"))
    key.set("pos", numbers((setup.platform_xy[0]-(.020 if legacy_geometry else .010), setup.platform_xy[1], .0376)))
    key.set("quat", numbers((math.cos(math.radians(setup.key_yaw)/2), 0, 0, math.sin(math.radians(setup.key_yaw)/2))))
    for include in key.findall("include"):
        key.remove(include)
        for geom in ET.parse(ASSETS / include.get("file")).getroot():
            key.append(copy.deepcopy(geom))
    world.append(key)

    # Import the teammate's fixed lock with its collidable channel and named sites.
    fixture = copy.deepcopy(ET.parse(ASSETS / "assets/lock_fixture.xml").getroot().find("body"))
    fixture_height = float(fixture.get("pos").split()[2])
    fixture.set("pos", numbers((*setup.slot_xy, fixture_height-setup.lock_drop_m)))
    fixture.set("quat", numbers((math.cos(setup.slot_yaw/2), 0, 0, math.sin(setup.slot_yaw/2))))
    world.append(fixture)
    if setup.lock_drop_m:
        # Two separate raised supports keep the base and pickup surface at the
        # original heights while the fixed padlock sits on the lower table.
        height = setup.lock_drop_m/2
        ET.SubElement(world, "geom", name="robot_riser", type="box", pos=numbers((0., 0., -height)),
                      size=numbers((.060, .055, height)), rgba=".24 .29 .34 1")
        ET.SubElement(world, "geom", name="platform_support", type="box", pos=numbers((*setup.platform_xy, -height)),
                      size=numbers((.085, .070, height)), rgba=".24 .29 .34 1")
    gripper = root.find(".//body[@name='gripper_link']")
    ET.SubElement(gripper, "geom", name="earbud", type="ellipsoid", pos=".027 .016 -.058", size=".008 .006 .009", rgba=".95 .97 1 1", contype="0", conaffinity="0")
    box(gripper, "earbud_stem", (.027, .016, -.047), (.003, .003, .007), ".95 .97 1 1")
    ET.SubElement(world, "camera", name="overhead_observation", pos=".25 0 .65", quat="1 0 0 0", fovy="55")
    ET.SubElement(world, "camera", name="pickup_observation", pos=numbers((*setup.platform_xy, .345)), quat="1 0 0 0", fovy="35")


class TeamKeyArm(SimArm):
    def __init__(self, path, setup, *, render=True, legacy_geometry=False):
        self.setup = setup
        super().__init__(path, render=render, scene_builder=lambda r, w: load_scene(r, w, setup, legacy_geometry=legacy_geometry))
        import numpy as np
        from scipy.spatial.transform import Rotation
        self.Rotation = Rotation
        self.key_body = self.model.body("practice_key").id
        self.base_body = self.model.body("base_link").id
        self.arm_bodies = set()
        for body in range(self.model.nbody):
            ancestor = body
            while ancestor:
                if ancestor == self.base_body:
                    self.arm_bodies.add(body)
                    break
                ancestor = self.model.body_parentid[ancestor]
        self.key_addr = self.model.joint("key_free").qposadr[0]
        self.grip_addr = self.model.joint("gripper").qposadr[0]
        self.site = self.model.site("key_head_grasp").id
        self.tip = self.model.site("key_tip").id
        self.entry = self.model.site("lock_keyway_entry").id
        self.depth = self.model.site("lock_keyway_depth").id
        self.site_local = self.model.site_pos[self.site].copy()
        mesh = ET.parse(ASSETS / "assets/key_meshes.xml").getroot().find("mesh[@name='practice_key_visual']")
        self.vertices = np.fromstring(mesh.get("vertex"), sep=" ").reshape(-1, 3)
        faces = np.fromstring(mesh.get("face"), sep=" ", dtype=int).reshape(-1, 3)
        self.edges = np.unique(np.sort(np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]])), axis=1), axis=0)
        self.key_samples = np.vstack((self.vertices, self.vertices[self.edges].mean(axis=1)))
        self.held = False
        self.relative_pos = self.relative_rot = None
        self.camera.lookat[:] = [.20, 0, .15]
        self.camera.distance = .84
        self.camera.azimuth = 125
        self.camera.elevation = -33
        # Start on the side opposite the tall lock, clear of its clamp.
        self.data.qpos[self.qidx] = [1.25, -.65, .48, .68, 0.]
        self.data.qpos[self.grip_addr] = .8
        self.data.ctrl[:] = self.data.qpos[self.control_qidx]
        self.model.opt.timestep = .001
        self.mj.mj_forward(self.model, self.data)

    def settle(self):
        np, mj = self.np, self.mj
        initial = self.data.xpos[self.key_body].copy()
        self.model.opt.timestep = .001
        for _ in range(2000):
            mj.mj_step(self.model, self.data)
        mj.mj_forward(self.model, self.data)
        pos = self.data.xpos[self.key_body].copy()
        velocity = self.data.joint("key_free").qvel.copy()
        contacts = set()
        for c in self.data.contact:
            a, b = (self.model.geom(i).name for i in (c.geom1, c.geom2))
            if a.startswith("key_collision_"):
                contacts.add(b)
            elif b.startswith("key_collision_"):
                contacts.add(a)
        arm_contacts = self.arm_scene_contacts()
        ok = bool(abs(pos[2]-.037)<.0008 and np.linalg.norm(pos[:2]-initial[:2])<.002 and
                  np.linalg.norm(velocity[:3])<.002 and np.linalg.norm(velocity[3:])<.05 and contacts=={"platform_top"} and
                  not arm_contacts and not any(w.number for w in self.data.warning))
        result = {"settled": ok, "key_position_m": pos.tolist(), "head_grasp_site_m": self.data.site_xpos[self.site].tolist(),
                  "tip_site_m": self.data.site_xpos[self.tip].tolist(), "mass_kg": float(self.model.body_mass[self.key_body]), "contact_geoms": sorted(contacts),
                  "arm_fixture_penetrations": arm_contacts}
        if not ok:
            raise ValueError(f"Practice key did not settle on teammate platform: {result}")
        self.data.qvel[:] = 0
        result["keyway"] = self.keyway_check()
        return result

    def keyway_frame(self):
        return self.data.site_xpos[self.entry].copy(), self.data.site_xmat[self.entry].reshape(3,3).copy()

    def keyway_pose(self, depth, offset=0.):
        np = self.np
        entry, frame = self.keyway_frame()
        # Same blade centering and orientation as the team's fixture check.
        rotation = frame @ np.array([[0., 1., 0.], [0., 0., -1.], [-1., 0., 0.]])
        return entry + frame @ np.array([offset-BLADE_CENTER_OFFSET, 0., self.model.site_pos[self.tip][0]-depth]), rotation

    def key_lock_contacts(self, data):
        hits = set()
        for contact in data.contact:
            names = (self.model.geom(contact.geom1).name, self.model.geom(contact.geom2).name)
            if any(name.startswith("key_collision_") for name in names):
                hits.update(name for name in names if name.startswith("lock_"))
        return sorted(hits)

    def arm_scene_contacts(self):
        """Report sampled penetrations against the lock, platform and floor."""
        hits = set()
        for contact in self.data.contact:
            if contact.dist >= -.0005:
                continue
            for a, b in ((contact.geom1, contact.geom2), (contact.geom2, contact.geom1)):
                body = self.model.geom_bodyid[a]
                other = self.model.geom(b).name
                if body in self.arm_bodies and (other.startswith("lock_") or other in ("platform_top", "platform_support", "robot_riser", "floor")):
                    if body == self.base_body and other in ("floor", "robot_riser"):
                        continue
                    hits.add(f"{self.model.body(body).name}/{other}")
        return sorted(hits)

    def keyway_check(self):
        """Reproduce the team's assigned-key-pose channel checks in this scene."""
        np, mj = self.np, self.mj
        probe = mj.MjData(self.model)
        probe.qpos[:] = self.data.qpos

        def contacts(depth, offset=0.):
            pos, rotation = self.keyway_pose(depth, offset)
            q = self.Rotation.from_matrix(rotation).as_quat()
            probe.qpos[self.key_addr:self.key_addr+3] = pos
            probe.qpos[self.key_addr+3:self.key_addr+7] = q[[3,0,1,2]]
            mj.mj_forward(self.model,probe)
            return self.key_lock_contacts(probe)

        for depth in np.linspace(-.005, CLEAR_DEPTH, 61):
            if contacts(depth):
                raise ValueError(f"Team keyway check failed at {depth*1000:.1f} mm")
        misaligned, bottomed = contacts(.025,.008), contacts(.058)
        if not misaligned or "lock_keyway_stop" not in bottomed:
            raise ValueError("Team keyway did not block misalignment and overtravel")
        return {"clear_depth_mm": CLEAR_DEPTH*1000, "misaligned_contact_geoms": misaligned, "depth_stop_contact_geoms": bottomed,
                "entry_m": self.data.site_xpos[self.entry].tolist(), "depth_site_m": self.data.site_xpos[self.depth].tolist()}

    def observation_image(self):
        self.renderer.update_scene(self.data, camera="overhead_observation")
        return png_bytes(self.renderer.render())

    def calibrated_key_pose(self, python, out):
        """Use Amit's image detector and independent plane-reference check."""
        np = self.np
        camera = self.data.cam("pickup_observation")
        self.renderer.update_scene(self.data, camera="pickup_observation")
        rgb = self.renderer.render()
        height, width = rgb.shape[:2]
        path = out / "key_observation.png"
        path.write_bytes(png_bytes(rgb))
        top = float(self.data.site("platform_edge").xpos[2]) + .004
        focal = height / (2 * math.tan(math.radians(35) / 2))

        def mark(x, y):
            u, v, depth = (np.array([x, y, top])-camera.xpos) @ camera.xmat.reshape(3, 3)
            return [(width-1)/2-focal*u/depth, (height-1)/2+focal*v/depth, x*1000, y*1000]

        cx, cy = self.setup.platform_xy
        points = [mark(cx+x, cy+y) for x in (-.080, .080) for y in (-.065, .065)]
        plane = out / "key_plane.json"
        plane.write_text(json.dumps({"image_size": [width, height], "key_top_z_mm": top*1000,
                                     "points": points, "check": mark(cx+.015, cy+.015)}), encoding="utf-8")
        pixels = np.asarray(points)[:, :2]
        lower = np.floor(pixels.min(axis=0)).astype(int)
        upper = np.ceil(pixels.max(axis=0)).astype(int)
        detector = ROOT.parent / "amit_kumar/Hebbian_Hackathon/key_pose.py"
        command = [str(python), str(detector), str(path), "--plane", str(plane), "--overlay", str(out / "key_overlay.png"),
                   "--roi", *map(str, [*lower, *(upper-lower)])]
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
        if result.returncode:
            lines = result.stderr.strip().splitlines()
            raise ValueError("Calibrated image key detection failed: " + (lines[-1] if lines else f"exit {result.returncode}"))
        pose = json.loads(result.stdout)["base_mm"]
        heading = math.radians(pose["head_to_tip_deg"])
        direction = np.array([math.cos(heading), math.sin(heading)])
        # The detector estimates the head centre from width strips. The blade
        # extremum is a direct silhouette measurement, so register the known
        # practice-key length using its measured tip rather than that centre.
        origin = np.asarray(pose["blade_tip_estimate"])/1000 - self.model.site_pos[self.tip][0]*direction
        actual, actual_r = self.key_transform()
        error = float(np.linalg.norm(origin-actual[:2]))
        yaw_error = math.degrees(math.acos(float(np.clip(direction @ actual_r[:2, 0], -1, 1))))
        if error > .006 or yaw_error > 12:
            raise ValueError(f"Image key pose failed simulated accuracy check ({error*1000:.1f} mm, {yaw_error:.1f} degrees)")
        return {"pose": pose, "image_origin_m": origin.tolist(), "simulation_origin_error_mm": error*1000,
                "simulation_heading_error_deg": yaw_error, "image": path.name, "overlay": "key_overlay.png"}

    def key_transform(self):
        return self.data.xpos[self.key_body].copy(), self.data.xmat[self.key_body].reshape(3, 3).copy()

    def update(self):
        self.mj.mj_forward(self.model, self.data)
        if self.held:
            r = self.data.xmat[self.tool].reshape(3, 3)
            self.data.qpos[self.key_addr:self.key_addr+3] = self.position() + r@self.relative_pos
            xyzw = self.Rotation.from_matrix(r@self.relative_rot).as_quat()
            self.data.qpos[self.key_addr+3:self.key_addr+7] = xyzw[[3, 0, 1, 2]]
            self.mj.mj_forward(self.model, self.data)

    def pickup_rotation(self):
        _, key_rotation = self.key_transform()
        yaw = math.atan2(key_rotation[1, 0], key_rotation[0, 0])
        return self.Rotation.from_euler("z", yaw).as_matrix() @ self.np.array([[0., -1., 0.], [-1., 0., 0.], [0., 0., -1.]])

    def insertion_pose(self, depth):
        """Derive the tool pose from the imported key's local grasp and blade axis."""
        origin, desired_key_r = self.keyway_pose(depth, self.setup.offset if depth>0 else 0.)
        tool_r = desired_key_r @ self.relative_rot.T
        return origin - tool_r @ self.relative_pos, tool_r

    def solve(self, target, rotation, seed):
        from scipy.optimize import least_squares
        np, mj = self.np, self.mj
        candidate = mj.MjData(self.model)
        candidate.qpos[:] = self.data.qpos
        lo, hi = self.limits[:, 0], self.limits[:, 1]

        def residual(q):
            candidate.qpos[self.qidx] = q
            mj.mj_forward(self.model, candidate)
            return np.r_[20*(candidate.xpos[self.tool]-target), .25*(candidate.xmat[self.tool].reshape(3, 3)-rotation).ravel()]

        for initial in (seed, [0, -.3, .2, 1.5, 1.5], [0, -1., 1.1, -.1, -1.5], [0, -.5, 1.3, -1., -1.5]):
            sol = least_squares(residual, np.clip(initial, lo, hi), bounds=(lo, hi), max_nfev=160)
            residual(sol.x)
            angle = self.Rotation.from_matrix(rotation.T @ candidate.xmat[self.tool].reshape(3, 3)).magnitude()
            if np.linalg.norm(candidate.xpos[self.tool]-target)<.0008 and angle < math.radians(1.5):
                return sol.x
        raise ValueError("Virtual Cartesian pose is outside the simulated IK tolerance")

    def slot_coordinates(self, points):
        entry, frame = self.keyway_frame()
        return (points-entry) @ frame

    def clearance(self, inserting):
        """Check imported key samples against platform, floor and schematic channel."""
        np = self.np
        pos, rotation = self.key_transform()
        samples = self.key_samples @ rotation.T + pos
        half_size = self.model.geom("platform_top").size[:2]
        on_platform = np.all(np.abs(samples[:, :2]-self.setup.platform_xy) <= half_size, axis=1)
        if np.any(samples[on_platform, 2] < .0345) or samples[:, 2].min() < -self.setup.lock_drop_m-.0005:
            raise ValueError("Virtual key would penetrate the platform or floor")
        hits = self.key_lock_contacts(self.data)
        if hits:
            raise ValueError(f"Imported key contacts the team's lock geometry: {', '.join(hits)}")
        points = self.slot_coordinates(self.vertices @ rotation.T + pos)
        if not inserting:
            return
        below = points[points[:, 2] <= 0]
        a, b = points[self.edges[:, 0]], points[self.edges[:, 1]]
        cross = a[:, 2]*b[:, 2]<0
        a, b = a[cross], b[cross]
        intersections = a + (-a[:, 2]/(b[:, 2]-a[:, 2]))[:, None]*(b-a)
        immersed = np.vstack((below, intersections))
        if len(immersed) and (np.any(np.abs(immersed[:, :2]) > SLOT_HALF) or immersed[:, 2].min() < -.057):
            raise ValueError("Imported key mesh does not clear the simulated receiving slot")

    def snapshot(self):
        return {"qpos": self.data.qpos.tolist()}

    def contact_pickup(self, out, ident, pickup_origin_xy=None):
        """Execute Qian Ying's free-key slide, opposing-face pinch and lift."""
        if str(ROOT.parent) not in sys.path:
            sys.path.insert(0, str(ROOT.parent))
        from qian_ying.simulator.pickup_key import PickupTrial

        class Recorder:
            def __init__(self):
                self.samples = []

            def frame(self, model, data, phase, checkpoint=None):
                self.samples.append({"qpos": data.qpos.tolist(), "sim_time_s": float(data.time), "phase": phase})

        recorder = Recorder()
        recorder.frame(self.model, self.data, "Initial placement")
        trial = PickupTrial(self.model, self.data, recorder, arm_prefix="", stop_on_fixture_contact=True,
                            pickup_origin_xy=pickup_origin_xy)
        try:
            evidence = trial.run()
        except RuntimeError as error:
            evidence = {"success": False, "reason": str(error), "checkpoints": trial.checkpoints}
        recorder.frame(self.model, self.data, trial.phase)
        final = self.data.qpos.copy()
        # Retain the real dynamics trace. Render a subset for fast browser replay.
        trajectory = [sample for index, sample in enumerate(recorder.samples)
                      if index % 4 == 0 or index == len(recorder.samples)-1
                      or recorder.samples[index-1]["phase"] != sample["phase"]]
        frames = []
        for i, sample in enumerate(trajectory):
            self.data.qpos[:] = sample["qpos"]
            self.mj.mj_forward(self.model, self.data)
            filename = f"{ident}_{i:03d}.png"
            (out / filename).write_bytes(self.image())
            frames.append(filename)
        self.data.qpos[:] = final
        self.mj.mj_forward(self.model, self.data)
        (out / "pickup_telemetry.jsonl").write_text("".join(json.dumps(row)+"\n" for row in trial.telemetry), encoding="utf-8")
        if evidence["success"]:
            key_pos, key_r = self.key_transform()
            tool_r = self.data.xmat[self.tool].reshape(3, 3)
            self.relative_pos = tool_r.T @ (key_pos-self.position())
            self.relative_rot = tool_r.T @ key_r
            self.held = True
            self.data.qvel[:] = 0
            evidence["measured_grasp_translation_m"] = self.relative_pos.tolist()
            evidence["measured_grasp_rotation"] = self.relative_rot.tolist()
        (out / "pickup_summary.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
        return {"status": "contact_pickup_verified" if self.held else "held", "reason": "Free-key slide, opposing-face pinch and two-second contact hold verified in MuJoCo" if self.held else evidence["reason"],
                "frames": frames, "trajectory": trajectory, "pickup": evidence, "key_held": self.held,
                "actual_xyz_m": self.position().tolist()}

    def animate(self, path, jaw, out, ident, *, inserting=False):
        # Validate every sampled held-key pose before committing or rendering the move.
        start = self.data.qpos.copy()
        trajectory = []
        try:
            for q, gripper in zip(path, jaw):
                self.data.qpos[self.qidx] = q
                self.data.qpos[self.grip_addr] = gripper
                self.update()
                collisions = self.arm_scene_contacts()
                if collisions:
                    raise ValueError(f"Sampled arm penetration: {', '.join(collisions)}")
                if self.held:
                    self.clearance(inserting)
                trajectory.append(self.snapshot())
        except ValueError:
            self.data.qpos[:] = start
            self.update()
            raise
        frames = []
        for i, frame in enumerate(trajectory):
            self.data.qpos[:] = frame["qpos"]
            self.mj.mj_forward(self.model, self.data)
            filename = f"{ident}_{i:02d}.png"
            (out / filename).write_bytes(self.image())
            frames.append(filename)
        return {"frames": frames, "trajectory": trajectory, "joint_radians": self.data.qpos[self.qidx].tolist(), "key_held": self.held}

    def move(self, xyz, rotation, out, ident, *, transition=False, inserting=False):
        np = self.np
        if inserting and self.held:
            # Reject a proposed endpoint that already intersects the imported
            # keyway, even when the arm cannot solve that pose exactly.
            probe = self.mj.MjData(self.model)
            probe.qpos[:] = self.data.qpos
            probe.qpos[self.key_addr:self.key_addr+3] = xyz + rotation @ self.relative_pos
            quat = self.Rotation.from_matrix(rotation @ self.relative_rot).as_quat()
            probe.qpos[self.key_addr+3:self.key_addr+7] = quat[[3, 0, 1, 2]]
            self.mj.mj_forward(self.model, probe)
            hits = self.key_lock_contacts(probe)
            if hits:
                raise ValueError(f"Proposed key pose contacts the team's lock geometry: {', '.join(hits)}")
        q = self.data.qpos[self.qidx].copy()
        goal = self.solve(xyz, rotation, q)
        if transition:
            path = [q+(goal-q)*(t*t*(3-2*t)) for t in np.linspace(0, 1, 30)]
        else:
            begin = self.position()
            path = [q]
            for point in np.linspace(begin, xyz, max(6,int(np.ceil(np.linalg.norm(xyz-begin)/.004)))+1)[1:]:
                path.append(self.solve(point, rotation, path[-1]))
        jaw = float(self.data.qpos[self.grip_addr])
        try:
            result = self.animate(path, [jaw]*len(path), out, ident, inserting=inserting)
        except ValueError:
            if not transition or not self.held or inserting:
                raise
            # The direct interpolation may sweep the long key through the fixture.
            # Try an elevated posture from the team's standalone key scene, then
            # independently check the entire two-segment sampled key path.
            away = -1.0 if self.setup.slot_xy[1] >= 0 else 1.0
            alternatives = []
            for point in ((.25, away*.10, .28), (.24, away*.05, .30), (.30, away*.16, .28), (.20, away*.15, .25)):
                yaw = math.atan2(point[1], point[0]-.0388353)
                via_r = self.Rotation.from_euler("z",yaw).as_matrix() @ np.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]])
                try:
                    alternatives.append(self.solve(np.asarray(point), via_r, q))
                except ValueError:
                    continue
            alternatives.extend(([-.65, -.65, .48, .68, 0.], [0., -.65, .48, .68, 0.], [0., -1.1, .8, .5, -1.5], [.6, -1.1, .8, .5, -1.5]))
            for via in alternatives:
                via = np.asarray(via)
                compound = [a+(b-a)*(t*t*(3-2*t)) for a,b in ((q,via),(via,goal)) for t in np.linspace(0,1,30)]
                try:
                    result = self.animate(compound, [jaw]*len(compound), out, ident)
                    result["via_elevated_pose"] = via.tolist()
                    break
                except ValueError:
                    continue
            else:
                raise ValueError("No tested virtual transport path cleared the platform and fixture")
        result.update(status="kinematic_preview", actual_xyz_m=self.position().tolist(), position_error_mm=float(np.linalg.norm(self.position()-xyz)*1000))
        return result

    def gripper(self, close, out, ident):
        np = self.np
        if close and np.linalg.norm(self.position()-self.data.site_xpos[self.site])>.001:
            raise ValueError("Gripper has not reached the imported bow grasp site")
        q = self.data.qpos[self.qidx].copy()
        result = self.animate([q]*14, np.linspace(self.data.qpos[self.grip_addr], .04 if close else 1.25, 14), out, ident)
        if close:
            key_pos, key_r = self.key_transform()
            tool_r = self.data.xmat[self.tool].reshape(3,3)
            self.relative_pos = tool_r.T @ (key_pos-self.position())
            self.relative_rot = tool_r.T @ key_r
            self.held = True
            self.update()
            result["trajectory"][-1] = self.snapshot()
        result.update(status="gripper_preview", reason="Virtual attachment at named bow grasp site" if close else "Gripper open", key_held=self.held)
        return result

    def verify(self):
        pos, rotation = self.key_transform()
        tip = self.data.site_xpos[self.tip]
        depth = max(0., -float(self.slot_coordinates(tip)[2]))
        try:
            self.clearance(True)
            clear = True
        except ValueError:
            clear = False
        return {"key_held": self.held, "slot_clear": clear, "virtual_depth_mm": depth*1000,
                "depth_stop_clearance_mm": (0.057-depth)*1000,
                "seated": bool(self.held and clear and .054 <= depth <= .056)}


def save_report(report, out):
    (out / "trial.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    template = (ROOT / "web/hybrid_report.html").read_text(encoding="utf-8")
    (out / "index.html").write_text(template.replace("/*TRIAL_DATA*/", json.dumps(report).replace("<", "\\u003c")), encoding="utf-8")


def run_setup(args, setup, out, client=None):
    import numpy as np
    import warnings
    out.mkdir(parents=True, exist_ok=False)
    ambient = read_wav(args.ambient)
    baseline = ambient_window(ambient)
    snr = setup.snr if args.snr is None else args.snr
    mixed = [mix_recording(read_wav(p), ambient, snr, offset=i*ambient.sample_rate*5) for i,p in enumerate(args.interaction[:2])]
    if len(mixed)<2:
        raise ValueError("Provide two interaction excerpts")
    arm = TeamKeyArm(args.model_xml, setup)
    report = {"simulation": True, "full_setup": True, "integrated_setup": asdict(setup), "model": MODEL if client else "scripted team-key simulation",
              "nominal_snr_db": snr, "steps": [], "result": "in_progress",
                  "notes": "Qian Ying's actuator-driven key slide, opposing-face pinch and two-second lift hold; the measured grasp transform is preserved for the subsequent kinematic transport and insertion preview. Actual keyway collision meshes, replay audio, simulated geometry verification; no physical outcome."}
    agent = AstraAgent(client) if client else None
    previous = None
    try:
        report["placement"] = arm.settle()
        print(f"{setup.name}: key settled on platform, mass {report['placement']['mass_kg']*1000:.2f} g", flush=True)

        def stage(label, phase, action, xyz=None, rotation=None, *, transition=False, inserting=False, clip=None, manual=False):
            nonlocal previous
            ident = f"step_{len(report['steps'])+1:02d}"
            mode = Mode.AUDIO if phase in (Phase.HANDOFF,Phase.LISTEN,Phase.REASSESS) else Mode.AV
            audio, mix = mixed[clip] if clip is not None else (baseline, None)
            (out/f"{ident}.png").write_bytes(arm.image()); (out/f"{ident}.wav").write_bytes(wav_bytes(audio))
            row = {"label": label, "mode": mode.value, "image": f"{ident}.png", "audio": f"{ident}.wav", "mix": mix,
                   "audio_duration_s": audio.duration_s, "model_image_count": 0, "decision_source": "controller" if manual else ("astra" if agent else "scripted")}
            images = ()
            if mode is Mode.AV:
                key_image = out / "key_observation.png"
                images = (key_image.read_bytes() if action is Action.PICKUP and key_image.exists() else arm.observation_image(),)
            if images:
                (out/f"{ident}_camera.png").write_bytes(images[0]); row["camera_image"] = f"{ident}_camera.png"
            target = None
            if xyz is not None:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", UserWarning)
                    rpy = tuple(arm.Rotation.from_matrix(rotation).as_euler("xyz", degrees=True))
                target = CartesianTarget("base_link", tuple(float(v) for v in xyz), tuple(float(v) for v in rpy))
            decision = Decision(action, "Scripted virtual workcell action", "high", target=target)
            before = time.monotonic()
            if agent and not manual:
                if images:
                    agent.visual_context = f"Virtual practice-key workcell, calibrated simulation. Current stage {label}. Proposed waypoint/action: {action.value}" + (f", {target.describe()}" if target else "") + ". Choose an appropriate action or abort. Only the simulator may execute a matching proposal."
                    if action is Action.PICKUP and report.get("vision", {}).get("pose"):
                        agent.visual_context += f" Calibrated image estimate of the key (mm and degrees): {report['vision']['pose']}."
                agent.reset(mode)
                row["model_image_count"] = len(images)
                decision = agent.decide(Observation(phase, mode, audio, images, previous))
            row.update(decision=asdict(decision), latency_ms=round((time.monotonic()-before)*1000))
            if mix:
                filtered = f"{ident}_filtered.wav"; row["enhancement"] = ambient_enhancement(ambient, audio, out/filtered); row["filtered_audio"] = filtered
            ok = decision.action is action and decision.confidence != "low"
            if ok and target:
                ok = (decision.target is not None and math.dist(decision.target.xyz_m, target.xyz_m)<.001 and decision.target.rpy_deg is not None and
                      arm.Rotation.from_matrix(rotation.T @ arm.Rotation.from_euler("xyz", decision.target.rpy_deg, degrees=True).as_matrix()).magnitude()<math.radians(2))
            try:
                if not ok:
                    raise ValueError("Astra withheld or changed the planned virtual motion")
                if xyz is not None:
                    proposed_xyz = np.asarray(decision.target.xyz_m)
                    proposed_rotation = arm.Rotation.from_euler("xyz", decision.target.rpy_deg, degrees=True).as_matrix()
                    execution = arm.move(proposed_xyz, proposed_rotation, out, ident, transition=transition, inserting=inserting)
                elif action is Action.PICKUP:
                    vision = report.get("vision", {})
                    if vision.get("error"):
                        raise ValueError(vision["error"])
                    execution = arm.contact_pickup(out, ident, vision.get("image_origin_m"))
                    report["pickup"] = execution["pickup"]
                    ok = execution["status"] == "contact_pickup_verified"
                elif action in (Action.OPEN_GRIPPER, Action.CLOSE_GRIPPER):
                    execution = arm.gripper(action is Action.CLOSE_GRIPPER, out, ident)
                else:
                    execution = {"status": "camera_off", "reason": "Fresh audio-only session", "frames": []}
            except ValueError as error:
                ok = False
                execution = {"status": "held", "reason": str(error), "frames": []}
            row["execution"] = execution; previous = decision.action
            if arm.held:
                row["key_held"] = True
                if inserting:
                    row["geometry"] = arm.verify()
            report["steps"].append(row); save_report(report,out)
            print(f"{setup.name} | {label}: {decision.action.value} / {execution['status']}", flush=True)
            return ok, decision.action

        if getattr(args, "vision_python", None):
            try:
                report["vision"] = arm.calibrated_key_pose(args.vision_python, out)
            except (ValueError, OSError, subprocess.TimeoutExpired) as error:
                report["vision"] = {"error": str(error)}
        if not stage("Slide, pinch and lift designated key", Phase.READY, Action.PICKUP)[0]:
            report["result"] = "held_before_handoff"
            save_report(report, out)
            return report
        hover, insert_r = arm.insertion_pose(-.012)
        if not stage("Reorient and approach slot",Phase.PICKUP,Action.MOVE,hover,insert_r,transition=True)[0]:
            report["result"]="held_before_handoff"; save_report(report,out); return report
        stage("Camera off",Phase.HANDOFF,Action.HANDOFF,manual=True)
        partial=False
        for index in range(2):
            depth = CLEAR_DEPTH if partial else .025
            xyz, rotation = arm.insertion_pose(depth)
            ok, act = stage("Seat key" if partial else "Partial insertion",Phase.LISTEN,Action.MOVE,xyz,rotation,inserting=True,clip=index)
            if ok:
                partial=True
            elif act not in (Action.LISTEN, Action.REASSESS):
                break
        verified=arm.verify(); report["verification"]=verified
        report["result"]="virtual_seating_verified" if verified["seated"] else "held_without_seating"
        ident=f"step_{len(report['steps'])+1:02d}"; (out/f"{ident}.png").write_bytes(arm.image()); (out/f"{ident}.wav").write_bytes(wav_bytes(baseline))
        report["steps"].append({"label":"Independent geometry check","mode":"audio_only","image":f"{ident}.png","audio":f"{ident}.wav","audio_duration_s":baseline.duration_s,
            "model_image_count":0,"mix":None,"decision_source":"controller","latency_ms":0,"geometry":verified,
            "decision":asdict(Decision(Action.VERIFY,"Check imported key geometry independently", "high")),
            "execution":{"status":report["result"],"frames":[],"reason":f"Virtual insertion depth {verified['virtual_depth_mm']:.1f} mm; slot clearance: {verified['slot_clear']}"}})
        save_report(report,out)
        print(f"{setup.name}: {report['result']}",flush=True)
        return report
    finally:
        arm.close()


def run_integrated(args):
    if args.suite and args.live:
        raise ValueError("Run the local scripted suite independently from live Astra trials")
    client=None
    if args.live:
        client=AstraClient(os.environ.get("OPENAI_API_KEY") or getpass.getpass("OpenAI API key: "),timeout=args.timeout)
        print(f"Model access: {client.verify_model()}",flush=True)
    if not args.suite:
        run_setup(args,SETUPS[args.setup],args.out,client)
        return
    args.out.mkdir(parents=True,exist_ok=False)
    summary=[]
    for setup in SETUPS.values():
        try:
            report=run_setup(args,setup,args.out/setup.name)
        except (ValueError, RuntimeError) as error:
            report={"result": "simulation_error", "nominal_snr_db":setup.snr,"placement":{"settled":False},"error":str(error)}
        summary.append(summarize_case(setup,report))
    write_suite_report(args.out, summary)
    print(json.dumps(summary,indent=2),flush=True)
    if not all(s["passed"] for s in summary):
        raise RuntimeError("One or more simulation cases did not match expected outcomes")


def summarize_case(setup, report):
    decisions=report.get("steps",[])
    held=next((s["execution"].get("reason") for s in reversed(decisions) if s["execution"]["status"]=="held"),None)
    placement=report["placement"]
    pickup = report.get("pickup", {})
    return {"setup":setup.name,"configuration":asdict(setup),"snr_db":report["nominal_snr_db"],"placement_settled":placement["settled"],
            "keyway_check":bool(placement.get("keyway")),"expected":setup.expected,"actual":report["result"],
            "pickup_verified":pickup.get("success"), "expected_pickup":setup.expected_pickup,
            "dual_contact_fraction":pickup.get("dual_finger_contact_fraction"),
            "passed":report["result"]==setup.expected and placement["settled"] and bool(placement.get("keyway")) and pickup.get("success") == setup.expected_pickup,
            "depth_mm":report.get("verification",{}).get("virtual_depth_mm"),"hold_reason":held,"error":report.get("error")}


def write_suite_report(out, summary):
    (out/"suite.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    rows=""
    for s in summary:
        depth = "—" if s["depth_mm"] is None else f'{s["depth_mm"]:.1f} mm'
        reason = html.escape(s["hold_reason"] or s["error"] or "Clear virtual insertion")
        pickup = "Verified" if s["pickup_verified"] else "Held"
        rows += f'<tr><td><a href="{s["setup"]}/index.html">{s["setup"]}</a></td><td>{s["snr_db"]:g} dB</td><td>{pickup}</td><td>{html.escape(s["actual"].replace("_"," "))}<br><small>{reason}</small></td><td>{depth}</td><td>{"PASS" if s["passed"] else "FAIL"}</td></tr>'
    (out/"index.html").write_text('<!doctype html><html><meta charset="utf-8"><title>SO-101 simulation suite</title><style>body{font:16px system-ui;background:#10181e;color:#e7edf0;max-width:1100px;margin:40px auto;padding:16px}a{color:#82e2d4}table{border-collapse:collapse;width:100%}th,td{border-bottom:1px solid #42535d;padding:14px;text-align:left}small{color:#a7b6be}</style><h1>SO-101 simulation suite</h1><p>Free-key actuator-driven pickup and contact verification, measured grasp transform, followed by kinematic transport and geometric seating checks with replayed audio. Lowered layouts have a separate 180 mm lower lock level in the virtual workcell.</p><table><tr><th>Setup</th><th>SNR</th><th>Contact pickup</th><th>Outcome</th><th>Depth</th><th>Test</th></tr>'+rows+'</table></html>',encoding="utf-8")


def play_integrated_viewer(model_xml, report):
    import mujoco.viewer
    setup = Setup(**report["integrated_setup"])
    arm = TeamKeyArm(model_xml, setup, render=False, legacy_geometry="lock_drop_m" not in report["integrated_setup"])
    trajectory=[frame for step in report["steps"] for frame in step["execution"].get("trajectory",[])]
    state={"frame":0,"paused":False}
    def key(keycode):
        if keycode==ord(" "):
            state["paused"]=not state["paused"]
        elif keycode in (ord("R"),ord("r")):
            state.update(frame=0,paused=False)
    print("Team-key rehearsal: R replays, Space pauses, mouse orbits, close to exit.",flush=True)
    with mujoco.viewer.launch_passive(arm.model,arm.data,key_callback=key) as viewer:
        viewer.cam.lookat[:]=arm.camera.lookat;viewer.cam.distance=arm.camera.distance;viewer.cam.azimuth=arm.camera.azimuth;viewer.cam.elevation=arm.camera.elevation
        while viewer.is_running():
            if trajectory and not state["paused"]:
                index=min(state["frame"],len(trajectory)-1)
                with viewer.lock():
                    arm.data.qpos[:]=trajectory[index]["qpos"]
                    arm.mj.mj_forward(arm.model,arm.data)
                state["frame"]=index+1
            viewer.sync();time.sleep(.065)
