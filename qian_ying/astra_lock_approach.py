"""Astra-guided, wrist-only physical lock pre-approach with retained-key checks."""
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
from astra_free_space import FreeSpace, fresh_hold, stamp, xyz, hw, require, ARM, CAMERA
from astra_downward_test import orientation
from astra_lock_search import observe
from audio_sync import auth_token
from simulator.model_pickup import MODEL, configured_client
from simulator.key_sim import mujoco as mj
from acoustic_robotics.astra import image_input

HERE = Path(__file__).resolve().parent


def camera_ray(controller, observation, pixel, calibration):
    data = controller.data
    data.qpos[:5] = observation['measured_joints_rad']
    data.qpos[5] = observation['gripper_opening_percent'] / 100 * 1.5
    mj.mj_forward(controller.model, data)
    board = data.body('wrist_camera_board_link')
    rotation = board.xmat.reshape(3, 3)
    origin = board.xpos + rotation @ np.array([0., 0., .016])
    axes = rotation @ np.asarray(calibration['camera_rotation_in_board'])
    focal = calibration['camera_focal_px']
    direction = axes @ np.array([(pixel[0]-159.5)/focal, -(pixel[1]-119.5)/focal, -1.])
    return origin, direction / np.linalg.norm(direction)


def view(directory, observation, override=None):
    obs = json.loads((directory / observation).read_text())
    decision = json.loads((directory / 'decision.json').read_text())
    pixel = override or decision.get('slot_center_px')
    require(decision['slot_visible'] and pixel is not None, 'Both wrist views must identify the slot.')
    return obs, pixel


def triangulate(controller, first, second, calibration):
    a, v = camera_ray(controller, *first, calibration)
    b, w = camera_ray(controller, *second, calibration)
    require(np.linalg.norm(a-b) > .015, 'Wrist views have insufficient triangulation baseline.')
    depths = np.linalg.lstsq(np.column_stack((v, -w)), b-a, rcond=None)[0]
    x, y = a+depths[0]*v, b+depths[1]*w
    residual = float(np.linalg.norm(x-y))
    require(np.all(depths > 0) and residual < .012, 'Wrist slot rays do not agree sufficiently.')
    return (x+y)/2, residual


def key_samples(controller, state, pixel, calibration):
    """Bound the visible tip along its calibrated camera ray for plausible key lengths."""
    o, ray = camera_ray(controller, state, pixel, calibration)
    site = controller.data.site('gripper_frame')
    tool, axes = site.xpos.copy(), site.xmat.reshape(3,3).copy()
    relative = o-tool
    projection = relative @ ray
    offsets = []
    for radius in np.linspace(.050,.090,5):
        discriminant = projection**2-(relative@relative-radius**2)
        if discriminant >= 0:
            point = o+(-projection+math.sqrt(discriminant))*ray
            offsets.append(axes.T@(point-tool))
    require(len(offsets) == 5, 'Key-tip ray is inconsistent with the measured key length.')
    return np.asarray(offsets)


def tips_at(controller, q, opening, offsets):
    controller.data.qpos[:5] = q
    controller.data.qpos[5] = opening*1.5
    mj.mj_forward(controller.model, controller.data)
    site = controller.data.site('gripper_frame')
    return site.xpos.copy(), site.xpos + offsets @ site.xmat.reshape(3,3).T


def safe_sweep(controller, state, goal, offsets, slot, normal):
    # Keep the complete key length on the camera-facing side of the lock,
    # retain clearance from the slot, and never lower the key in this stage.
    start, start_tips = tips_at(controller, state.measured_joints, state.gripper_opening, offsets)
    minimum_z = start_tips[:,2].min() - .005
    for q in np.linspace(state.measured_joints, goal, 25):
        tool, tips = tips_at(controller, q, state.gripper_opening, offsets)
        if tool[2] < .158 or tips[:,2].min() < minimum_z:
            return False
        # The outer face is the side facing the current camera; stay at a
        # conservative standoff from its slot, including the long key limit.
        for point in np.vstack((tool, tips)):
            if np.dot(point-slot,normal) < .025 or np.linalg.norm(point-slot) < .040:
                return False
    return True


async def preview(controller, state, slot, offsets, normal):
    origin, _ = controller.nominal_pose(state)
    requests = []
    # Sample bounded, current-pose-relative choices; no saved task trajectory.
    for dx in (0., .010, .020):
        for dy in (-.010, -.020, -.030):
            for pitch in (55, 45, 35):
                point = origin + [dx, dy, 0.]
                request = hw.PosePreviewCandidate(id=str(uuid4()), pose=hw.PreviewPose(
                    position=point.tolist(), orientation=hw.QuaternionOrientation(quaternion=orientation(point,pitch)),
                    max_joint_speed=controller.speed))
                requests.append((point,pitch,request))
    answers = (await controller.arm.preview_poses([entry[2] for entry in requests])).results
    options = []
    for (point,pitch,request),answer in zip(requests,answers,strict=True):
        outcome = getattr(getattr(answer.answer,'projection',None),'outcome',None)
        if answer.id != request.id or not isinstance(outcome,hw.ProjectedPoseOutcome) or not outcome.within_tolerance:
            continue
        goal = outcome.pose.joints
        change = max(abs(a-b) for a,b in zip(goal,state.commanded_joints))
        if change > .25 or not safe_sweep(controller,state,goal,offsets,slot,normal):
            continue
        tool,tips = tips_at(controller,goal,state.gripper_opening,offsets)
        options.append({'id':f'candidate-{len(options)+1}', 'tool_xyz_mm':(tool*1000).round(1).tolist(),
            'pitch_down_deg':pitch,'estimated_key_tip_xyz_mm':(tips[2]*1000).round(1).tolist(),
            'estimated_tip_slot_distance_mm':round(float(np.linalg.norm(tips[2]-slot)*1000),1),
            'conservative_minimum_tip_slot_distance_mm':round(float(np.min(np.linalg.norm(tips-slot,axis=1))*1000),1),
            'goal':goal,'distance':change})
    return options


async def main(args):
    load_environment(HERE/'.env')
    output=args.output;output.mkdir(parents=True,exist_ok=False)
    calibration=json.loads(args.pickup_profile.read_text())['placement']
    astra=configured_client(20)
    api=os.environ['RUA_API_URL']
    async with hw.RuaClient(api,robot=os.environ['RUA_ROBOT'],bearer_token=auth_token(api)) as client:
        arm=client.arm(ARM,required_cameras=(CAMERA,))
        previous=await client.get_session()
        require(not previous or previous.phase.state=='ended','Another session is active.')
        controller=FreeSpace(client,arm,astra,output,.15)
        first=view(args.first_view,'observation-03.json',args.first_pixel)
        second=view(args.second_view,'observation-03.json')
        slot,error=triangulate(controller,first,second,calibration)
        print('Wrist triangulated slot mm', (slot*1000).round(1).tolist(), 'ray residual mm',error*1000,flush=True)
        # Use the side of the slot facing the wrist camera. The horizontal
        # normal is a conservative pre-approach direction, not an insertion axis.
        camera,_=camera_ray(controller,*second,calibration)
        normal=camera-slot;normal[2]=0;normal/=np.linalg.norm(normal)
        state,image,obs=await observe(client,arm,output,1)
        offsets=key_samples(controller,obs,args.tip_pixel,calibration)
        _,current_tips=tips_at(controller,state.measured_joints,state.gripper_opening,offsets)
        candidates=await preview(controller,state,slot,offsets,normal)
        summary={'slot_xyz_estimate_mm':(slot*1000).round(1).tolist(),'ray_disagreement_mm':round(error*1000,1),
                 'actual_tool_xyz_mm':xyz(state),'current_estimated_key_tip_mm':(current_tips[2]*1000).round(1).tolist(),
                 'candidate_moves':[ {k:v for k,v in c.items() if k not in ('goal','distance')} for c in candidates]}
        (output/'candidates.json').write_text(json.dumps(summary,indent=2)+'\n');print('Safe candidate count',len(candidates),flush=True)
        require(candidates,'No clearance-checked pre-approach pose is reachable.')
        schema={'type':'object','additionalProperties':False,'properties':{'action':{'type':'string','enum':['approach','hold']},'candidate':{'type':'string','enum':['none',*[c['id'] for c in candidates]]},'rationale':{'type':'string'}},'required':['action','candidate','rationale']}
        start=time.monotonic()
        decision=await asyncio.to_thread(astra.respond_json,{'model':MODEL,'instructions':
            'Use the current wrist image and measured/triangulated geometry to select one reachable pre-approach move toward the physical lock slot. The key is retained and its grip is checked locally. Keep clear of the holder and lock; no insertion, contact, release, or downward push. Choose a candidate that improves tip proximity and alignment while maintaining the stated conservative standoff. If no candidate is clearly appropriate, hold. Return concise JSON.',
            'input':[{'role':'user','content':[{'type':'input_text','text':json.dumps(summary)},image_input(image)]}],
            'reasoning':{'effort':'low'},'max_output_tokens':280,'store':False,'text':{'format':{'type':'json_schema','name':'lock_preapproach','strict':True,'schema':schema}}})
        decision['model_latency_s']=round(time.monotonic()-start,2);(output/'decision.json').write_text(json.dumps(decision,indent=2)+'\n');print('Astra lock pre-approach',decision,flush=True)
        if args.execute and decision['action']=='approach':
            selected=next(c for c in candidates if c['id']==decision['candidate'])
            current=await fresh_hold(arm);hw.check_same_hold(state,current)
            require(math.dist(state.measured_joints,current.measured_joints)<.008,'Held pose changed during reasoning.')
            command=hw.JobMove(goal=hw.JobJointsGoal(joints=selected['goal']),max_joint_speed=controller.speed,
                               at_seconds=max(2.,1.6*selected['distance']/controller.speed))
            async with client.session(record=True):
                finish=await hw.execute_move(arm,current,command,purpose='Astra wrist-localized lock pre-approach')
                await hw.wait_for_holding(client,ARM,finish+hw.SETTLE_NS)
                state=await fresh_hold(arm,finish+hw.SETTLE_NS)
            state,image,obs=await observe(client,arm,output,2)
        _,tips=tips_at(controller,state.measured_joints,state.gripper_opening,offsets)
        result={'movement_executed':bool(args.execute and decision['action']=='approach'),'tool_xyz_mm':xyz(state),'slot_estimate_mm':(slot*1000).tolist(),'estimated_tip_xyz_mm':(tips[2]*1000).tolist(),'estimated_tip_slot_distance_mm':float(np.linalg.norm(tips[2]-slot)*1000),'gripper_opening_percent':state.gripper_opening*100}
        (output/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(result,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--pickup-profile',type=Path,required=True)
    parser.add_argument('--first-view',type=Path,required=True)
    parser.add_argument('--second-view',type=Path,required=True)
    parser.add_argument('--first-pixel',type=float,nargs=2)
    parser.add_argument('--tip-pixel',type=float,nargs=2,required=True)
    parser.add_argument('--execute',action='store_true')
    asyncio.run(main(parser.parse_args()))
