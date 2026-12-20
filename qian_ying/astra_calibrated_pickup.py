"""Supervised Astra pickup with calibrated RUA pose candidates and wrist feedback."""
from __future__ import annotations

import argparse
import asyncio
from io import BytesIO
import json
import math
import os
from pathlib import Path
import sys
import time
from uuid import uuid4

import numpy as np
from PIL import Image
from hebbian_rua.client.contract.server_api import JobGripper
from hebbian_rua.client.environment import load_environment

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'amit_kumar/Hebbian_Hackathon'))
from key_pick_hw import (Pickup, ARM, CAMERA, REST, APPROACH, RISE, SIDE, PINCH, stable,
                         fresh_frame, stamp, open_jaw, contact, retained, xyz, require, hw, vision, registered)
from audio_sync import auth_token
from simulator.model_pickup import MODEL, configured_client
from acoustic_robotics.astra import image_input

SCHEMA = {'type': 'object', 'additionalProperties': False, 'properties': {
    'action': {'type': 'string', 'enum': ['align', 'adapt', 'move_batch', 'trim', 'close', 'verify', 'abort', 'reassess']},
    'poses': {'type': 'array', 'items': {'type': 'string'}, 'maxItems': 10},
    'rationale': {'type': 'string'}}, 'required': ['action', 'poses', 'rationale']}


class AstraPickup(Pickup):
    def __init__(self, client, astra, output):
        super().__init__(client)
        self.astra, self.output = astra, output
        self.history = []
        self.grasp_gap = None
        self.grasp_height = None
        self.aligned = False
        self.placement = None
        self.visual_offset = None
        self.visual_score = None
        self.trim_total = np.zeros(3)
        self.grasp_offset_px = 8.0
        self.order = ['observe', 'bridge', *APPROACH, *RISE]

    def check_start_sweep(self, start, goal, jaw):
        # Verify the measured disabled pose to the calibrated observation pose
        # against the local SO-101 mesh before enabling the physical arm.
        from simulator.key_sim import RUA, mujoco as mj
        sys.path.insert(0, str(RUA / 'examples/mujoco_sim'))
        from so101_model import So101MujocoModelPin
        model = mj.MjModel.from_xml_path(str(So101MujocoModelPin.load().model_path))
        data = mj.MjData(model)
        minimum = math.inf
        for q in np.linspace(start, goal, 80):
            data.qpos[:] = [*q, jaw * 1.5]
            mj.mj_forward(model, data)
            for i in range(model.ngeom):
                mesh = model.geom_dataid[i]
                body = model.body(model.geom_bodyid[i]).name
                if mesh < 0 or body in ('world', 'base_link', 'shoulder_link'):
                    continue
                vertices = model.mesh_vert[model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
                world = vertices @ data.geom_xmat[i].reshape(3, 3).T + data.geom_xpos[i]
                minimum = min(minimum, float(world[:, 2].min()))
        require(minimum > .055, 'Observed starting pose lacks the verified elevated sweep clearance.')
        print('Starting sweep clearance mm', round(minimum * 1000, 1), flush=True)

    async def prepare(self, resume=False, resume_start=None, resume_pose='start', recover_empty=False, resume_rest=False):
        robot = await self.client.state()
        hw.check_arm_joints(robot.joint_names, robot.arms[0])
        require(len(robot.arms) == 1 and robot.arms[0].arm == ARM and robot.surface_guard
                and robot.surface_guard.surface_height_meters == 0 and await self.client.camera_names() == [CAMERA], 'Unexpected robot configuration.')
        prev = await self.client.get_session()
        require(not prev or prev.phase.state == 'ended', 'Another session is active.')
        self.s = await stable(self.arm)
        if resume_rest:
            require(self.s.mode == hw.ArmMode.holding and self.s.rest_pose and open_jaw(self.s)
                    and math.dist(self.s.measured_joints, REST) < .15,
                    'Resume requires the elevated rest neighborhood.')
        elif resume_start is not None:
            jaw_ok = self.s.gripper_opening < .025 if recover_empty else open_jaw(self.s)
            require(self.s.mode == hw.ArmMode.holding and self.s.rest_pose and jaw_ok,
                    'Resume requires a stationary open-gripper hold.')
        elif resume:
            require(self.s.mode == hw.ArmMode.holding and self.s.rest_pose and open_jaw(self.s)
                    and math.dist(self.s.measured_joints, self.path['observe']['q']) < .04,
                    'Resume requires a verified elevated observation hold with open jaws.')
        else:
            require(self.s.mode == hw.ArmMode.disabled and math.dist(self.s.measured_joints, REST) < .10
                    and .35 < self.s.gripper_opening < .45, 'Starting pose or jaw differs from the calibrated neighborhood.')
        if resume_start is not None:
            # The prior taught placements supply only relative geometric
            # references. Re-preview the adapted positions directly on resume.
            self.goals = {n: self.path[n].get('preview',self.path[n]['q']) for n in self.order}
            placement = json.loads(resume_start.read_text())
            await self.retarget_placement(placement)
            self.trim_total = np.asarray(placement.get('trim_total_mm', [0., 0., 0.])) / 1000
            require(math.dist(self.s.measured_joints, self.goals[resume_pose]) < .056,
                    'Current arm position is outside the adapted approach checkpoint.')
        else:
            reqs = [hw.PosePreviewCandidate(id=str(uuid4()), pose=hw.PreviewPose(position=self.path[n]['position'],
                    orientation=hw.QuaternionOrientation(quaternion=self.path[n]['orientation']), max_joint_speed=.3 if n in ('observe','bridge') else .10)) for n in self.order]
            batch = await self.arm.preview_poses(reqs)
            for n, req, response in zip(self.order, reqs, batch.results, strict=True):
                outcome = getattr(getattr(response.answer, 'projection', None), 'outcome', None)
                require(req.id == response.id and isinstance(outcome, hw.ProjectedPoseOutcome) and outcome.within_tolerance, 'Pose preview refused: ' + n)
                q = outcome.pose.joints
                require(math.dist(q, self.path[n]['q']) < .009, 'Pose preview differs from calibration: ' + n)
                self.goals[n] = q
            self.check_start_sweep(self.s.measured_joints, self.goals['observe'], self.s.gripper_opening)
        print('All calibrated RUA previews accepted;', self.s.mode, flush=True)

    async def observe_model(self):
        await self.recheck()
        frame = await fresh_frame(self.client, stamp(self.s))
        await self.recheck(frame.captured_at_unix_ns)
        image = frame.jpeg
        (self.output / f'wrist-{len(self.history)+1:02d}.jpg').write_bytes(image)
        feature = None
        try:
            feature = vision.detect(image)
        except (ValueError, RuntimeError):
            pass
        return image, feature

    async def move(self, name):
        """Execute a model-selected target with shorter clear-space move durations."""
        if name in ('observe', 'bridge'):
            speed = .3 if self.at in ('observe', 'bridge') else .15
        elif name == 'start' and self.at != 'lower':
            speed = .10
        elif {self.at, name} == {'start', 'lower'}:
            speed = .055
        elif open_jaw(self.s) and self.at != PINCH and name != PINCH:
            speed = .04
        else:
            speed = .032
        origin = self.rest if self.at == 'rest' else self.goals[self.at]
        distance = max(abs(a-b) for a,b in zip(self.goals[name],origin))
        duration = max(2.0, 1.35 * distance / speed)
        command = hw.JobMove(goal=hw.JobJointsGoal(joints=self.goals[name]),
                             max_joint_speed=speed, at_seconds=duration)
        await self.issue(name, command, 'Astra calibrated ' + name)

    async def adapt_pickup_geometry(self, sample):
        """Localise the current bow with the measured wrist calibration and re-preview the grasp."""
        from simulator.key_sim import RUA, mujoco as mj
        sys.path.insert(0, str(RUA / 'examples/mujoco_sim'))
        from so101_model import So101MujocoModelPin
        model = mj.MjModel.from_xml_path(str(So101MujocoModelPin.load().model_path))
        data = mj.MjData(model)
        reference = self.views[0]
        pinch = np.asarray(self.path[PINCH]['measured']['xyz']) / 1000
        # The calibration reference head is approximately 13 mm behind the
        # measured TCP at pinch, on the 40 mm stand plus the 4 mm key thickness.
        head_reference = np.array([pinch[0] - .013, pinch[1], .044])
        nominal = np.diag([1., -1., -1.])

        def camera_pose(q):
            data.qpos[:5] = q
            data.qpos[5] = reference['jaw'] * 1.5
            mj.mj_forward(model, data)
            board = data.body('wrist_camera_board_link')
            rotate = board.xmat.reshape(3, 3).copy()
            return board.xpos.copy() + rotate @ np.array([0., 0., .016]), rotate

        def rotation(vector):
            length = np.linalg.norm(vector)
            if length < 1e-9:
                return np.eye(3)
            quat = np.zeros(4); matrix = np.zeros(9)
            mj.mju_axisAngle2Quat(quat, vector / length, length)
            mj.mju_quat2Mat(matrix, quat)
            return matrix.reshape(3, 3)

        local, observed = [], []
        for view in self.views:
            pos, rotate = camera_pose(view['q'])
            local.append(rotate.T @ (head_reference - pos)); observed.append(view['head'])
        local, observed = np.asarray(local), np.asarray(observed)

        def projected(params):
            camera = local @ (nominal @ rotation(params[:3])); focal = np.exp(params[3])
            return np.column_stack((159.5 - focal * camera[:, 0] / camera[:, 2],
                                    119.5 + focal * camera[:, 1] / camera[:, 2]))

        params = np.array([0., 0., 0., math.log(400.)])
        for _ in range(30):
            residual = (projected(params) - observed).ravel()
            jacobian = np.column_stack([((projected(params + step) - projected(params)) / 1e-5).ravel()
                                        for step in np.eye(4) * 1e-5])
            change = np.linalg.lstsq(jacobian, -residual, rcond=None)[0]
            params += change
            if np.linalg.norm(change) < 1e-7:
                break
        fit_error = float(np.max(np.linalg.norm(projected(params) - observed, axis=1)))
        require(fit_error < 1., 'Local wrist projection could not reproduce the calibration.')
        focal = np.exp(params[3]); camera_rotation = nominal @ rotation(params[:3])

        def locate(view, pixel):
            pos, rotate = camera_pose(view['q'])
            u, v = pixel
            ray = rotate @ camera_rotation @ np.array([(u - 159.5)/focal, -(v - 119.5)/focal, -1.])
            require(ray[2] < -.05, 'Image ray does not intersect the key plane.')
            return pos + ray * ((.044 - pos[2]) / ray[2])

        head = locate(sample, sample['head']); old_head = locate(reference, reference['head'])
        angle = math.radians(sample['angle'])
        tip = locate(sample, np.asarray(sample['head']) + np.array([math.cos(angle), math.sin(angle)]) * sample['length'] * .8)
        delta = head - old_head; delta[2] = 0.
        new_pinch = np.asarray(self.path[PINCH]['position']) + delta
        blade = tip[:2] - head[:2]; blade /= np.linalg.norm(blade)
        radial = new_pinch[:2] - np.array([.0388353, 0.]); radial /= np.linalg.norm(radial)
        angular_error = math.degrees(math.acos(np.clip(radial @ blade, -1, 1)))
        # The SO-101 approach is radial. The physical grip remains the broad-face pinch.
        require(angular_error < 13., 'The newly observed blade needs a different approach orientation.')
        self.placement = {'observed_head_xyz_mm': (head*1000).round(2).tolist(),
                          'pickup_shift_mm': (delta*1000).round(2).tolist(),
                          'blade_approach_error_deg': round(angular_error, 2),
                          'local_calibration_fit_error_px': round(fit_error, 3),
                          'camera_rotation_in_board': camera_rotation.tolist(), 'camera_focal_px': float(focal)}
        print('Adaptive wrist placement', self.placement, flush=True)
        await self.retarget_placement(self.placement)

    async def retarget_placement(self, placement):
        self.placement = placement
        delta = np.asarray(placement['pickup_shift_mm']) / 1000
        # Retarget the calibrated relationship between bow and fingers while
        # re-solving every motion endpoint against the new observed position.
        request_names = list(APPROACH + RISE)
        old_positions = {n: np.asarray(self.path[n]['position']).copy() for n in request_names}
        for name in request_names:
            p = self.path[name]; target = old_positions[name] + delta
            a = old_positions[name][:2] - [.0388353, 0.]
            b = target[:2] - [.0388353, 0.]
            yaw = math.atan2(b[1], b[0]) - math.atan2(a[1], a[0])
            p['position'] = target.tolist(); p['orientation'] = hw.rotate_orientation(p['orientation'], yaw)
            p['measured']['xyz'] = (np.asarray(p['measured']['xyz']) + delta * 1000).tolist()
        reqs = [hw.PosePreviewCandidate(id=str(uuid4()), pose=hw.PreviewPose(position=self.path[n]['position'],
                    orientation=hw.QuaternionOrientation(quaternion=self.path[n]['orientation']), max_joint_speed=.055)) for n in request_names]
        result = await self.arm.preview_poses(reqs)
        for name, req, answer in zip(request_names, reqs, result.results, strict=True):
            outcome = getattr(getattr(answer.answer, 'projection', None), 'outcome', None)
            require(req.id == answer.id and isinstance(outcome, hw.ProjectedPoseOutcome) and outcome.within_tolerance, 'Adaptive pose unreachable: ' + name)
            previous = np.asarray(self.goals[name]); new = np.asarray(outcome.pose.joints)
            self.path[name]['measured']['q'] = (np.asarray(self.path[name]['measured']['q']) + new - previous).tolist()
            self.goals[name] = new.tolist()
        (self.output/'adaptive-placement.json').write_text(json.dumps(self.placement,indent=2)+'\n')

    def update_tracking_bias(self, name):
        """Update expected encoder tracking using a visually matched checkpoint."""
        expected = self.path[name]['measured']
        position_bias = np.asarray(xyz(self.s)) - expected['xyz']
        joint_bias = np.asarray(self.s.measured_joints) - expected['q']
        require(np.linalg.norm(position_bias) < (10.5 if self.grasp_offset_px > 8 and self.visual_score >= .85 else 9) and np.linalg.norm(joint_bias) < .06,
                'The observed arm tracking deviation exceeds the adaptive corridor.')
        pending = self.order[self.order.index(name):]
        for key in pending:
            measured = self.path[key].get('measured')
            if measured:
                measured['xyz'] = (np.asarray(measured['xyz']) + position_bias).tolist()
                measured['q'] = (np.asarray(measured['q']) + joint_bias).tolist()
        print('Tracking bias updated from live visual checkpoint', name, position_bias.round(2).tolist(), flush=True)

    async def side_check(self):
        # With a relocated key, compare the reference crop over a larger
        # search area. A stable translated silhouette is accepted without
        # requiring the old absolute pixel position.
        offsets = []
        template = self.templates[self.at].astype(np.float32)[::3, ::3]
        template -= template.mean()
        template_norm = np.linalg.norm(template)
        x, y = SIDE[self.at]; h, w = self.templates[self.at].shape
        for _ in range(3):
            await self.recheck()
            frame = await fresh_frame(self.client, stamp(self.s))
            with Image.open(BytesIO(frame.jpeg)) as im:
                gray = np.asarray(im.convert('L'))
            x0, y0 = max(0, x-40), max(0, y-40)
            x1, y1 = min(gray.shape[1], x+w+40), min(gray.shape[0], y+h+40)
            patches = np.lib.stride_tricks.sliding_window_view(gray[y0:y1, x0:x1], (h,w))[:, :, ::3, ::3].astype(np.float32)
            patches -= patches.mean(axis=(-2,-1),keepdims=True)
            scores = (patches*template).sum(axis=(-2,-1))/np.maximum(1.,np.linalg.norm(patches,axis=(-2,-1))*template_norm)
            v,u=np.unravel_index(np.argmax(scores), scores.shape)
            score=float(scores[v,u]); offset=(int(x0+u-x),int(y0+v-y))
            await self.recheck(frame.captured_at_unix_ns)
            print('Adaptive wrist',self.at,'correlation',round(score,3),'offset',offset,flush=True)
            self.visual_score = score
            if score < .62 or not 0 <= time.time_ns()-frame.captured_at_unix_ns <= 500_000_000:
                return False
            offsets.append(offset)
            if any(math.dist(offset, previous) <= 3.5 for previous in offsets[:-1]):
                self.visual_offset = np.mean(offsets,axis=0)
                return True
        return False

    async def trim_pinch(self):
        """Correct the open-gripper contact pose from the live wrist-image displacement."""
        from simulator.key_sim import RUA, mujoco as mj
        sys.path.insert(0, str(RUA/'examples/mujoco_sim'))
        from so101_model import So101MujocoModelPin
        require(self.at==PINCH and open_jaw(self.s), 'Trim requires the open pinch pose.')
        require(await self.side_check(), 'The current key must remain visible for trim.')
        model=mj.MjModel.from_xml_path(str(So101MujocoModelPin.load().model_path)); data=mj.MjData(model)
        data.qpos[:5]=self.s.measured_joints; data.qpos[5]=self.s.gripper_opening*1.5; mj.mj_forward(model,data)
        board=data.body('wrist_camera_board_link'); br=board.xmat.reshape(3,3); R=br@np.asarray(self.placement['camera_rotation_in_board'])
        origin=board.xpos+br@np.array([0,0,.016]); head=np.asarray(self.placement['observed_head_xyz_mm'])/1000
        depth=-(R.T@(head-origin))[2]; require(.03<depth<.25,'Current feature depth is outside the calibrated approach.')
        u,v=self.visual_offset; f=self.placement['camera_focal_px']; delta=R@np.array([u*depth/f,-v*depth/f,0.])
        delta[2]=np.clip(delta[2],-.001,.001); magnitude=np.linalg.norm(delta)
        if magnitude>.003: delta*=.003/magnitude
        # At the bow, compensate the actual TCP height before adjusting the
        # image-plane offset; commanded and measured height can differ.
        reference_height = 47.96
        height_error = reference_height - xyz(self.s)[2]
        if abs(height_error) > 2.:
            delta = np.array([0., 0., np.clip(height_error/1000, -.002, .002)])
        old_target=np.asarray(self.path[PINCH]['position']); orientation=self.path[PINCH]['orientation']
        requested=delta.copy()
        # The SO-101 has no independent yaw axis. Rotate the requested
        # orientation with its radial reach direction during lateral trims.
        for scale in (1., .5, .25, .125):
            delta=requested*scale
            if np.linalg.norm(self.trim_total+delta) >= .009:
                continue
            target=old_target+delta
            a=old_target[:2]-[.0388353,0.]; b=target[:2]-[.0388353,0.]
            yaw=math.atan2(b[1],b[0])-math.atan2(a[1],a[0])
            target_orientation=hw.rotate_orientation(orientation,yaw)
            req=hw.PosePreviewCandidate(id=str(uuid4()),pose=hw.PreviewPose(position=target.tolist(),orientation=hw.QuaternionOrientation(quaternion=target_orientation),max_joint_speed=.04))
            batch=await self.arm.preview_poses([req]); answer=batch.results[0]; outcome=getattr(getattr(answer.answer,'projection',None),'outcome',None)
            if answer.id==req.id and isinstance(outcome,hw.ProjectedPoseOutcome) and outcome.within_tolerance:
                break
        else:
            raise RuntimeError('Adaptive trim is not reachable.')
        goal=outcome.pose.joints; require(math.dist(goal,self.goals[PINCH])<.065,'Adaptive trim exceeds the local joint range.')
        await self.recheck(); cmd=hw.JobMove(goal=hw.JobJointsGoal(joints=goal),max_joint_speed=.04,at_seconds=2.)
        finish=await hw.execute_move(self.arm,self.s,cmd,purpose='Astra live wrist pinch trim')
        await hw.wait_for_holding(self.client,ARM,finish+hw.SETTLE_NS)
        self.s=await stable(self.arm,finish+hw.SETTLE_NS)
        self.goals[PINCH]=goal; self.path[PINCH]['position']=target.tolist(); self.path[PINCH]['orientation']=target_orientation; self.path[PINCH]['measured']['xyz']=xyz(self.s); self.path[PINCH]['measured']['q']=self.s.measured_joints
        self.trim_total+=delta; self.verify(self.s)
        self.placement['pickup_shift_mm']=(np.asarray(self.placement['pickup_shift_mm'])+delta*1000).tolist()
        self.placement['trim_total_mm']=(self.trim_total*1000).tolist()
        (self.output/'adaptive-placement.json').write_text(json.dumps(self.placement,indent=2)+'\n')
        # The subsequent lift follows the corrected pinch position.
        for name in RISE:
            p=self.path[name]; old=np.asarray(p['position']); pos=old+delta
            a=old[:2]-[.0388353,0.]; b=pos[:2]-[.0388353,0.]; yaw=math.atan2(b[1],b[0])-math.atan2(a[1],a[0]); new_orientation=hw.rotate_orientation(p['orientation'],yaw)
            req=hw.PosePreviewCandidate(id=str(uuid4()),pose=hw.PreviewPose(position=pos.tolist(),orientation=hw.QuaternionOrientation(quaternion=new_orientation),max_joint_speed=.04))
            answer=(await self.arm.preview_poses([req])).results[0]; out=getattr(getattr(answer.answer,'projection',None),'outcome',None)
            require(answer.id==req.id and isinstance(out,hw.ProjectedPoseOutcome) and out.within_tolerance,'Corrected lift target unreachable.')
            p['measured']['q']=(np.asarray(p['measured']['q'])+np.asarray(out.pose.joints)-np.asarray(self.goals[name])).tolist()
            p['measured']['xyz']=(np.asarray(p['measured']['xyz'])+delta*1000).tolist();p['position']=pos.tolist();p['orientation']=new_orientation;self.goals[name]=out.pose.joints
        print('Live pinch trim mm', (delta*1000).round(2).tolist(), 'total', (self.trim_total*1000).round(2).tolist(),flush=True)

    async def reason(self, phase, allowed):
        image, feature = await self.observe_model()
        observation = {'phase': phase, 'current_calibrated_pose': self.at, 'measured_tool_xyz_mm': xyz(self.s),
                       'measured_joints_rad': self.s.measured_joints, 'gripper_opening': self.s.gripper_opening,
                       'wrist_features': feature, 'reference_head_px': self.views[0]['head'],
                       'current_adaptive_placement': self.placement,
                       'wrist_template_offset_px': self.visual_offset.tolist() if self.visual_offset is not None else None,
                       'wrist_template_similarity': self.visual_score,
                       'allowed_next_poses_in_safe_order': allowed, 'calibrated_pose_xyz_mm': {n: [round(x*1000,2) for x in self.path[n]['position']] for n in allowed},
                       'alignment_verified': self.aligned, 'retention_opening': self.grasp_gap, 'previous': [entry['decision'] for entry in self.history[-2:]]}
        instructions = ('You control one supervised real SO-101 key pickup. Use the provided live wrist image and encoder feedback. '
            'The key is already overhanging its calibrated 40 mm stand. The open lower fixed finger approaches underneath the bow; '
            'the moving upper finger closes on the broad faces. Align the gripper with the visible key so its approach is perpendicular to the selected bow edge '
            'and the jaws have a broad, centred contact area. Aim toward the solid middle of the exposed key, nearer the neck of the bow when the lower finger has clearance. '
            'Avoid the hole, the outer rim and the blade region that must enter the lock. Use the estimated blade approach angle and current wrist image to assess alignment. '
            'Select one action. For move_batch choose an ordered prefix of the allowed next poses, '
            'one to ten movements, based on the current feedback. Copy the exact first pose names in order, without omitting any intermediate name. These are measured and previewed safe pose candidates. '
            'The executor checks feedback between every movement and at stored visual checkpoints. At the initial elevated view, select adapt when the '
            'detected key is in a new placement; its current image coordinates will be projected to the stand plane and the approach replanned. '
            'Select align for a small correction within 14 pixels of the reference. At the 329_53 pinch checkpoint, choose trim when the current wrist '
            f'template offset exceeds {self.grasp_offset_px:g} pixels; the local image projection supplies a small bounded tool correction. Choose close when the bow and jaws appear aligned and the current match is strong. '
            'After real gripper contact, choose a lift batch using the allowed raised poses. Verify only at the top if key retention appears plausible. '
            'Abort or reassess whenever uncertain. Return strict JSON. Empty poses for actions other than move_batch.')
        payload = {'model': MODEL, 'instructions': instructions, 'input': [{'role':'user','content':[
            {'type':'input_text','text':json.dumps(observation,allow_nan=False)},image_input(image)]}],
            'reasoning':{'effort':'low'},'text':{'format':{'type':'json_schema','name':'calibrated_pickup','strict':True,'schema':SCHEMA}},
            'max_output_tokens':650,'store':False}
        decision = await asyncio.to_thread(self.astra.respond_json,payload)
        await self.recheck()
        print('Astra:', phase, decision, flush=True)
        self.history.append({'observation':observation,'decision':decision})
        (self.output/'decisions.json').write_text(json.dumps(self.history,indent=2)+'\n')
        return decision

    async def model_pickup(self, resume=False, resume_approach=False):
        if not resume:
            await self.move('observe')
        for _ in range(0 if resume_approach else 3):
            decision = await self.reason('wrist alignment', [])
            if decision['action'] == 'abort': return False
            if decision['action'] not in ('align', 'adapt'): continue
            _, feature = await self.observe_model()
            require(feature is not None, 'The complete key is not visible in the current wrist image.')
            reference = self.views[0]
            sample = dict(feature, arm=ARM, camera=CAMERA, q=self.s.measured_joints,
                          jaw=self.s.gripper_opening)
            # Local servoing is useful only in its calibrated tracking window.
            # For a moved object, localise directly from its current pixel pose.
            if decision['action']=='align' and math.dist(feature['head'], reference['head']) <= 14:
                try:
                    vision.check_view(reference, sample)
                except ValueError:
                    print('Using current image geometry for the relocated key.', flush=True)
                else:
                    self.s, sample = await vision.align(self.client, self.arm, CAMERA, self.views, True, False)
            await self.adapt_pickup_geometry(sample)
            self.aligned = True
            break
        require(self.aligned, 'Astra did not authorize alignment.')
        for _ in range(12):
            if self.at == PINCH and self.grasp_gap is None:
                phase, allowed = 'grasp checkpoint', []
            elif self.at == RISE[-1] and self.grasp_gap is not None:
                phase, allowed = 'lift verification', []
            else:
                phase = 'lift' if self.grasp_gap is not None else 'approach'
                segment = RISE if self.grasp_gap is not None else ('bridge', *APPROACH)
                if self.at in segment: allowed = list(segment[segment.index(self.at)+1:])
                else: allowed = list(segment)
                # Checkpoint images are evaluated locally between movements;
                # only the batch boundary requires another model request.
                allowed = allowed[:10]
            decision = await self.reason(phase, allowed)
            action = decision['action']; moves = decision['poses']
            if action == 'abort': return False
            if action == 'reassess': continue
            if action == 'trim' and phase == 'grasp checkpoint':
                await self.trim_pinch(); continue
            if action == 'close' and phase == 'grasp checkpoint':
                require(self.near() and open_jaw(self.s) and await self.side_check() and self.near(), 'Grasp visual checkpoint failed.')
                if np.linalg.norm(self.visual_offset) > self.grasp_offset_px or (self.grasp_offset_px > 8 and self.visual_score < .85):
                    print('Refining pinch using the current image offset before closure.',flush=True)
                    await self.trim_pinch(); continue
                require(math.dist(xyz(self.s), self.path[PINCH]['measured']['xyz']) < 4.6, 'Measured pinch outside the newly observed grasp region.')
                before_close = np.array(xyz(self.s))
                await self.jaw(0.); gap = self.s.gripper_opening
                await asyncio.sleep(.7); await self.recheck()
                expected_contact = before_close + np.array([1.45, .12, 4.91])
                completion = self.s.last_command.phase.completion.gripper
                require(getattr(completion, 'kind', None) == 'stopped_short' and .038 < gap < .077
                        and abs(self.s.gripper_opening-gap) < .012 and math.dist(xyz(self.s), expected_contact) < 4.5,
                        'Gripper feedback did not confirm contact at the adaptive grasp.')
                self.grasp_gap, self.grasp_height = gap, xyz(self.s)[2]
                continue
            if action == 'verify' and phase == 'lift verification':
                await asyncio.sleep(2); await self.recheck()
                rise = xyz(self.s)[2]-self.grasp_height
                result = retained(self.s,self.grasp_gap) and self.near() and rise >= 25 and await self.side_check()
                print('PICKUP_VERIFIED',result,'lift_mm',round(rise,2),flush=True);return bool(result)
            if action == 'move_batch' and moves:
                # Execute only the contiguous authorized prefix; ask again at a skipped checkpoint.
                prefix = []
                for proposed, expected in zip(moves, allowed):
                    if proposed != expected:
                        break
                    prefix.append(proposed)
                moves = prefix
            if action != 'move_batch' or not moves:
                print('Rejected action outside calibrated movement corridor.',flush=True);continue
            for name in moves:
                if self.grasp_gap is not None: require(retained(self.s,self.grasp_gap), 'Grip retention changed.')
                await self.move(name)
                if self.grasp_gap is not None: require(retained(self.s,self.grasp_gap), 'Key retention changed during lift.')
                else: require(open_jaw(self.s), 'Jaw opening changed during approach.')
                if name in APPROACH or name in RISE:
                    if not self.near():
                        if name in SIDE and await self.side_check():
                            self.update_tracking_bias(name)
                        else:
                            require(False, 'Measured tracking needs a fresh adaptive observation.')
                if name in SIDE and not await self.side_check():
                    print('Requesting fresh Astra assessment of changed wrist appearance.',flush=True)
                    break
        return False

    async def execute(self, resume=False, resume_start=None, resume_pose='start', recover_empty=False, resume_rest=False):
        caps=await self.client.get_server_capabilities()
        async with self.client.session(record=True):
            if resume_rest:
                self.s=await stable(self.arm); self.rest=self.s.rest_pose; self.at='rest'
                require(open_jaw(self.s) and math.dist(self.s.measured_joints,self.rest)<.075,'Arm moved outside its restart neighborhood.')
                return await self.model_pickup()
            if resume_start is not None:
                self.s=await stable(self.arm); self.rest=self.s.rest_pose; self.at=resume_pose; self.aligned=True
                self.verify(self.s)
                if recover_empty:
                    require(self.at == PINCH and self.s.gripper_opening < .025, 'Expected an empty closed grasp at the pinch pose.')
                    await self.jaw(.36)
                    require(open_jaw(self.s), 'The gripper did not reopen.')
                    for name in reversed(APPROACH[:-1]):
                        if name == 'near' and self.at == '300_40':
                            continue
                        await self.move(name)
                        require(open_jaw(self.s), 'Jaw changed during withdrawal.')
                    await self.move('bridge')
                    await self.move('observe')
                    print('Recovered to elevated observation; capture a fresh scene.', flush=True)
                    return False
                require(await self.side_check(), 'Current approach wrist checkpoint does not match.')
                self.update_tracking_bias(resume_pose)
                return await self.model_pickup(resume=True,resume_approach=True)
            if resume:
                self.s=await stable(self.arm); self.rest=self.s.rest_pose; self.at='observe'
                require(math.dist(self.s.measured_joints,self.goals['observe']) < .04 and open_jaw(self.s),
                        'The arm has moved outside the observation region.')
                await fresh_frame(self.client,stamp(self.s))
                try:
                    vision.check_hold(self.s,self.arm)
                except RuntimeError:
                    pass
                else:
                    return await self.model_pickup(resume=True)
                # A stopped server job cannot establish a completed hold.
                # Re-certify the same high observation pose with one small move.
                command=hw.JobMove(goal=hw.JobJointsGoal(joints=self.goals['observe']),
                                   max_joint_speed=.03,at_seconds=2.5)
                finish=await hw.execute_move(self.arm,self.s,command,purpose='Resume calibrated observation')
                self.s=await stable(self.arm,finish+hw.SETTLE_NS); self.verify(self.s)
                return await self.model_pickup(resume=True)
            print('Checking eight seconds of fresh disabled feedback.',flush=True)
            v=await stable(self.arm); begin=time.monotonic();deadline=begin+60
            while time.monotonic()-begin < 8:
                require(time.monotonic()<deadline,'No continuous fresh telemetry at rest.')
                require(v.mode==hw.ArmMode.disabled and v.revision==self.s.revision and math.dist(v.measured_joints,self.s.measured_joints)<.007,'Rest pose changed.')
                await asyncio.sleep(.07)
                try:
                    nxt=await stable(self.arm,stamp(v))
                except (RuntimeError, TimeoutError) as error:
                    if not isinstance(error, TimeoutError) and 'No feedback' not in str(error):
                        raise
                    print('Controller feedback interrupted; waiting at disabled rest.',flush=True)
                    begin=time.monotonic()
                    continue
                if stamp(nxt)-stamp(v)>=500_000_000: begin=time.monotonic()
                v=nxt
            self.rest=v.measured_joints; self.s=v
            print('Enabling supervised arm.',flush=True)
            reply=await self.arm.enable(expected_revision=v.revision); require(reply.completed,'Enable failed.')
            await hw.wait_for_holding(self.client,ARM); self.s=await stable(self.arm)
            if not open_jaw(self.s):
                finish=await hw.execute_move(self.arm,self.s,JobGripper(gripper_opening=self.views[0]['jaw'],max_joint_speed=.08),purpose='Astra initial calibrated jaw opening')
                self.s=await stable(self.arm,finish+hw.SETTLE_NS)
            self.verify(self.s); require(open_jaw(self.s),'Initial jaw is outside calibration.')
            passed=await self.model_pickup()
            return passed


async def run(args):
    load_environment(HERE/'.env'); output=args.output; output.mkdir(parents=True,exist_ok=False); vision.start_detector()
    api=os.environ['RUA_API_URL']; robot=os.environ['RUA_ROBOT']; astra=configured_client(25)
    async with hw.RuaClient(api,robot=robot,bearer_token=auth_token(api)) as client:
        test=AstraPickup(client,astra,output); test.grasp_offset_px=args.grasp_offset_px; require(8 <= test.grasp_offset_px <= 15, "Invalid grasp tolerance."); await test.prepare(resume=args.resume_observation,resume_start=args.resume_start,resume_pose=args.resume_pose,recover_empty=args.recover_empty,resume_rest=args.resume_rest)
        if args.execute:
            status=await test.execute(resume=args.resume_observation,resume_start=args.resume_start,resume_pose=args.resume_pose,recover_empty=args.recover_empty,resume_rest=args.resume_rest); (output/'result.json').write_text(json.dumps({'success':status,'final_calibrated_pose':test.at},indent=2)+'\n');print('RESULT',status,test.at,flush=True)
        else: print('READ_ONLY_PREVIEW_PASSED',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--execute',action='store_true');parser.add_argument('--resume-observation',action='store_true');parser.add_argument('--resume-start',type=Path);parser.add_argument('--resume-pose',choices=SIDE,default='start');parser.add_argument('--recover-empty',action='store_true');parser.add_argument('--resume-rest',action='store_true');parser.add_argument('--grasp-offset-px',type=float,default=8.,help='Supervised grasp image tolerance, 8–15 pixels');asyncio.run(run(parser.parse_args()))
