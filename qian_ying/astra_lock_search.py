"""Locate a physical padlock from wrist RGB while retaining a verified key."""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
from pathlib import Path
import time
from uuid import uuid4

import numpy as np
from hebbian_rua.client.environment import load_environment
from astra_free_space import FreeSpace, fresh_hold, fresh_frame, stamp, xyz, hw, require, ARM, CAMERA
from audio_sync import auth_token
from simulator.model_pickup import MODEL, configured_client
from simulator.key_sim import mujoco as mj
from astra_downward_test import orientation
from acoustic_robotics.astra import image_input

HERE = Path(__file__).resolve().parent
SCHEMA = {
    'type': 'object', 'additionalProperties': False,
    'properties': {
        'lock_visible': {'type': 'boolean'},
        'slot_visible': {'type': 'boolean'},
        'slot_center_px': {'type': ['array', 'null'], 'items': {'type': 'number'}, 'minItems': 2, 'maxItems': 2},
        'slot_axis_endpoints_px': {'type': ['array', 'null'], 'items': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 2, 'maxItems': 2}, 'minItems': 2, 'maxItems': 2},
        'visual_evidence': {'type': 'string'},
        'next_action': {'type': 'string', 'enum': ['raise_for_view', 'hold', 'approach']},
        'lift_mm': {'type': 'integer', 'minimum': 0, 'maximum': 40},
        'rationale': {'type': 'string'},
    },
    'required': ['lock_visible', 'slot_visible', 'slot_center_px', 'slot_axis_endpoints_px', 'visual_evidence', 'next_action', 'lift_mm', 'rationale'],
}


async def observe(client, arm, output, index):
    state = await fresh_hold(arm)
    frame = await fresh_frame(client, stamp(state))
    current = await fresh_hold(arm, frame.captured_at_unix_ns)
    hw.check_same_hold(state, current)
    require(math.dist(state.measured_joints, current.measured_joints) < .008, 'Pose changed during exposure.')
    observation = {'tool_xyz_mm': xyz(current), 'measured_joints_rad': current.measured_joints,
                   'gripper_opening_percent': current.gripper_opening * 100,
                   'approach_vector': current.tool.orientation.approach}
    (output / f'wrist-{index:02}.jpg').write_bytes(frame.jpeg)
    (output / f'observation-{index:02}.json').write_text(json.dumps(observation, indent=2) + '\n')
    print('Wrist observation', index, observation, flush=True)
    return current, frame.jpeg, observation


async def reason(astra, image, obs, maximum_lift):
    instructions = (
        'Locate the physical 4M giant visible padlock in this sole wrist RGB image. It has a translucent red '
        'housing, silver U shackle, white/black holder, red face upward. It is placed near the left side of the robot base. The key is firmly held downward. '
        'Identify lock and slot only where clearly visible. For a visible slot report the actual dark narrow slot center and its two long-axis endpoints in the 320x240 image. Use null if hidden. Do not confuse the oval cylinder surround with the dark slot. Do not assume their former placement. If the lock '
        'is outside the view, select a vertical upward lift to widen the view, or hold if no further lift is '
        'available. If identifiable, report its position in the image and choose approach for subsequent '
        'localization. No lateral movement or insertion is authorized by this discovery decision. '
        f'Maximum permitted lift in this batch is {maximum_lift} mm. Return concise JSON.'
    )
    start = time.monotonic()
    decision = await asyncio.to_thread(astra.respond_json, {
        'model': MODEL, 'instructions': instructions,
        'input': [{'role': 'user', 'content': [{'type': 'input_text', 'text': json.dumps(obs)}, image_input(image)]}],
        'reasoning': {'effort': 'low'}, 'max_output_tokens': 850, 'store': False,
        'text': {'format': {'type': 'json_schema', 'name': 'lock_search', 'strict': True, 'schema': SCHEMA}},
    })
    decision['model_latency_s'] = round(time.monotonic() - start, 2)
    print('Astra lock discovery', decision, flush=True)
    return decision


def sweep_clearance(controller, state, goal):
    """Check the nominal swept gripper position during an upward-only move."""
    points = []
    for q in np.linspace(state.measured_joints, goal, 21):
        controller.data.qpos[:5] = q
        controller.data.qpos[5] = state.gripper_opening * 1.5
        mj.mj_forward(controller.model, controller.data)
        points.append(controller.data.site('gripper_frame').xpos.copy())
    points = np.asarray(points)
    require(np.max(np.linalg.norm(points[:, :2] - points[0, :2], axis=1)) < .007,
            'Previewed rise deviates horizontally by more than 7 mm.')
    require(points[:, 2].min() >= points[0, 2] - .002 and points[-1, 2] > points[0, 2],
            'Previewed rise is not monotonically above the initial clearance.')


async def lift(controller, state, lift_mm):
    """Raise to an observation height using reachable local IK candidates."""
    target_height = min(.175, controller.nominal_pose(state)[0][2] + lift_mm / 1000)
    for _ in range(3):
        nominal, _ = controller.nominal_pose(state)
        remaining = target_height - nominal[2]
        if remaining < .004:
            return state
        requests = []
        for rise in sorted({min(remaining, step) for step in (.010, .020, .030)}, reverse=True):
            point = nominal + [0., 0., rise]
            for pitch in (75, 65, 55, 45):
                request = hw.PosePreviewCandidate(id=str(uuid4()), pose=hw.PreviewPose(
                    position=point.tolist(), orientation=hw.QuaternionOrientation(quaternion=orientation(point, pitch)),
                    max_joint_speed=controller.speed))
                requests.append((rise, pitch, request))
        answers = (await controller.arm.preview_poses([r[2] for r in requests])).results
        candidates = []
        for (rise, pitch, request), answer in zip(requests, answers, strict=True):
            outcome = getattr(getattr(answer.answer, 'projection', None), 'outcome', None)
            if answer.id != request.id or not isinstance(outcome, hw.ProjectedPoseOutcome) or not outcome.within_tolerance:
                continue
            goal = outcome.pose.joints
            distance = max(abs(a-b) for a, b in zip(goal, state.commanded_joints))
            if distance >= .30:
                continue
            try:
                sweep_clearance(controller, state, goal)
            except RuntimeError:
                continue
            candidates.append((rise, pitch, distance, goal))
        if not candidates:
            print('No further upward pose within the previewed local envelope.', flush=True)
            return state
        rise, pitch, distance, goal = max(candidates, key=lambda c: (c[0], c[1], -c[2]))
        print('Selected reachable observation rise', round(rise*1000,1), 'mm, pitch', pitch, flush=True)
        fresh = await fresh_hold(controller.arm, stamp(state))
        hw.check_same_hold(state, fresh)
        command = hw.JobMove(goal=hw.JobJointsGoal(joints=goal), max_joint_speed=controller.speed,
                             at_seconds=max(2., 1.6 * distance / controller.speed))
        end = await hw.execute_move(controller.arm, fresh, command, purpose='Post-grasp elevated wrist observation')
        await hw.wait_for_holding(controller.client, ARM, end + hw.SETTLE_NS)
        state = await fresh_hold(controller.arm, end + hw.SETTLE_NS)
        print('Lift measured', xyz(state), 'opening percent', state.gripper_opening * 100, flush=True)
    return state


async def scan_left(controller, state, degrees):
    """Turn the elevated view towards the user's identified search sector."""
    require(xyz(state)[2] >= 160, 'Raise the retained key before scanning sideways.')
    require(0 < abs(degrees) <= 30, 'The scan batch is limited to 30 degrees.')
    count = math.ceil(abs(degrees) / 10)
    increment = math.radians(degrees / count)
    for _ in range(count):
        expected = np.asarray(state.commanded_joints).copy()
        expected[0] -= increment  # SO-101 negative pan faces robot-base left (+Y).
        controller.data.qpos[:5] = expected
        controller.data.qpos[5] = state.gripper_opening * 1.5
        mj.mj_forward(controller.model, controller.data)
        site = controller.data.site('gripper_frame')
        quat = np.zeros(4)
        mj.mju_mat2Quat(quat, site.xmat)
        require(site.xpos[2] >= .165, 'Previewed workspace scan drops below elevated clearance.')
        request = hw.PosePreviewCandidate(id=str(uuid4()), pose=hw.PreviewPose(
            position=site.xpos.tolist(), orientation=hw.QuaternionOrientation(quaternion=[*quat[1:], quat[0]]),
            max_joint_speed=controller.speed))
        answer = (await controller.arm.preview_poses([request])).results[0]
        outcome = getattr(getattr(answer.answer, 'projection', None), 'outcome', None)
        require(answer.id == request.id and isinstance(outcome, hw.ProjectedPoseOutcome) and outcome.within_tolerance,
                'RUA refused the elevated left scan.')
        goal = np.asarray(outcome.pose.joints)
        require(np.max(np.abs(goal-expected)) <= .015, 'Preview substantially changes the raised arm shape.')
        for q in np.linspace(state.measured_joints, goal, 21):
            controller.data.qpos[:5] = q
            mj.mj_forward(controller.model, controller.data)
            require(controller.data.site('gripper_frame').xpos[2] >= .165,
                    'Previewed sweep lowers the held key.')
        distance = max(abs(a-b) for a,b in zip(goal,state.commanded_joints))
        fresh = await fresh_hold(controller.arm, stamp(state))
        hw.check_same_hold(state, fresh)
        command = hw.JobMove(goal=hw.JobJointsGoal(joints=goal.tolist()), max_joint_speed=controller.speed,
                             at_seconds=max(2., 1.6*distance/controller.speed))
        end = await hw.execute_move(controller.arm, fresh, command, purpose='Elevated wrist-camera left workspace scan')
        await hw.wait_for_holding(controller.client, ARM, end+hw.SETTLE_NS)
        state = await fresh_hold(controller.arm, end+hw.SETTLE_NS)
        print('Left scan measured',xyz(state),'opening percent',state.gripper_opening*100,flush=True)
    return state


async def main(args):
    load_environment(HERE / '.env')
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    api = os.environ['RUA_API_URL']
    astra = configured_client(20)
    async with hw.RuaClient(api, robot=os.environ['RUA_ROBOT'], bearer_token=auth_token(api)) as client:
        arm = client.arm(ARM, required_cameras=(CAMERA,))
        previous = await client.get_session()
        require(not previous or previous.phase.state == 'ended', 'Another session is active.')
        controller = FreeSpace(client, arm, astra, output, .15)
        state, image, obs = await observe(client, arm, output, 1)
        nominal, _ = controller.nominal_pose(state)
        max_lift = max(0, min(40, math.floor((.175 - nominal[2]) * 1000)))
        if args.execute and max_lift > 3 and xyz(state)[2] < 165:
            async with client.session(record=True):
                await lift(controller, state, max_lift)
            state, image, obs = await observe(client, arm, output, 2)
        if args.execute and args.scan_left != 0:
            async with client.session(record=True):
                await scan_left(controller, state, args.scan_left)
            state, image, obs = await observe(client, arm, output, 3)
        decision = await reason(astra, image, obs, 0)
        (output / 'decision.json').write_text(json.dumps(decision, indent=2) + '\n')
        (output / 'result.json').write_text(json.dumps({'lock_visible': decision['lock_visible'],
            'slot_visible': decision['slot_visible'], 'tool_xyz_mm': xyz(state),
            'gripper_opening_percent': state.gripper_opening * 100}, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--scan-left', type=float, default=0, help='Degrees of elevated view sweep toward robot-base left')
    asyncio.run(main(parser.parse_args()))
