"""Astra selects a reachable retained-key pre-insertion orientation from wrist geometry."""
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
from astra_lock_approach import camera_ray, key_samples, tips_at
from audio_sync import auth_token
from simulator.model_pickup import MODEL, configured_client
from simulator.key_sim import mujoco as mj
from acoustic_robotics.astra import image_input

HERE=Path(__file__).resolve().parent


def unit(v):
    return v/np.linalg.norm(v)


def matrix(point,pitch,roll):
    q=orientation(point,pitch)
    m=np.zeros(9);mj.mju_quat2Mat(m,np.array([q[3],*q[:3]]))
    a=math.radians(roll)
    return m.reshape(3,3)@np.array([[math.cos(a),-math.sin(a),0.],[math.sin(a),math.cos(a),0.],[0.,0.,1.]])


def estimate_track(controller, observations, pixels, calibration):
    rays=[camera_ray(controller,obs,px,calibration) for obs,px in zip(observations,pixels,strict=True)]
    projectors=[np.eye(3)-np.outer(v,v) for o,v in rays]
    point=np.linalg.solve(sum(projectors),sum(A@o for A,(o,v) in zip(projectors,rays)))
    errors=[np.linalg.norm(A@(point-o)) for A,(o,v) in zip(projectors,rays)]
    require(max(errors)<.008,'Inconsistent wrist landmark observations.')
    return point,max(errors)


def clear_sweep(controller,state,goal,offsets,slot,outward):
    start, initial_tips = tips_at(controller,state.measured_joints,state.gripper_opening,offsets)
    initial_pts=np.vstack((start,initial_tips))
    min_plane=min(.025, float(np.min((initial_pts-slot)@outward))-.002)
    min_dist=min(.040, float(np.min(np.linalg.norm(initial_pts-slot,axis=1)))-.002)
    for q in np.linspace(state.measured_joints,goal,60):
        tool,tips=tips_at(controller,q,state.gripper_opening,offsets)
        if tool[2]<.095 or tips[:,2].min()<.060:
            return False
        pts=np.vstack((tool,tips))
        if np.min((pts-slot)@outward)<min_plane or np.min(np.linalg.norm(pts-slot,axis=1))<min_dist:
            return False
    return True


async def plan(controller,state,slot,outward,slot_axis,offsets):
    axis_tool=unit(offsets[2]);width_tool=unit(np.cross([1.,0.,0.],axis_tool));desired=-outward
    ranked=[]
    for standoff in (.065,.055,.045):
        for height in (.030,.020,.010):
            tip=slot+outward*standoff+np.array([0.,0.,height])
            for pitch in range(-10,41,10):
                for roll in range(-110,111,20):
                    point=tip.copy()
                    for _ in range(8):
                        R=matrix(point,pitch,roll);point=tip-R@offsets[2]
                    if point[2]<.095 or point[2]>.200 or point[0]<.10 or point[0]>.30 or abs(point[1])>.20:
                        continue
                    blade=R@axis_tool;width=R@width_tool
                    axis_error=math.degrees(math.acos(np.clip(blade@desired,-1,1)))
                    width_error=math.degrees(math.acos(np.clip(abs(width@slot_axis),0,1)))
                    if axis_error>40 or width_error>40:continue
                    score=axis_error+width_error+200*np.linalg.norm(point-np.array(xyz(state))/1000)
                    quat=np.zeros(4);mj.mju_mat2Quat(quat,R.ravel())
                    ranked.append((score,point,pitch,roll,axis_error,width_error,[*quat[1:].tolist(),float(quat[0])]))
    # Near-pose recovery candidates let Astra make progress when a fully
    # aligned goal is outside the SO-101's joint-limited workspace.
    origin,_=controller.nominal_pose(state)
    local=[]
    for dx,dy,dz in [(0,0,0),(-.010,0,.010),(.010,0,.015),(0,-.015,.010),(-.015,-.010,.020),(0,0,.025)]:
        point=origin+np.array([dx,dy,dz])
        for pitch in (45,55,35):
            for roll in (-30,-50,-70):
                R=matrix(point,pitch,roll);blade=R@axis_tool;width=R@width_tool
                ae=math.degrees(math.acos(np.clip(blade@desired,-1,1)))
                we=math.degrees(math.acos(np.clip(abs(width@slot_axis),0,1)))
                quat=np.zeros(4);mj.mju_mat2Quat(quat,R.ravel())
                local.append((ae+we,point,pitch,roll,ae,we,[*quat[1:].tolist(),float(quat[0])]))
    retreat=[]
    for dx,dy,dz in [(-.020,-.010,0),(-.020,-.020,.010),(-.010,-.010,.015),(-.030,-.015,.010),(-.015,-.010,0),(-.010,0,.020)]:
        point=origin+np.array([dx,dy,dz])
        R=matrix(point,55,0);quat=np.zeros(4);mj.mju_mat2Quat(quat,R.ravel())
        retreat.append((100.,point,55,0,0.,0.,[*quat[1:].tolist(),float(quat[0])]))
    options=sorted(ranked,key=lambda x:x[0])[:6]+sorted(local,key=lambda x:x[0])[:18]+retreat
    reqs=[hw.PosePreviewCandidate(id=str(uuid4()),pose=hw.PreviewPose(position=o[1].tolist(),orientation=hw.QuaternionOrientation(quaternion=o[6]),max_joint_speed=controller.speed)) for o in options]
    print("Geometric candidates",len(ranked),"RUA preview count",len(reqs),flush=True)
    if not reqs:return []
    answers=(await controller.arm.preview_poses(reqs)).results
    accepted=[]
    reachable=0
    for index,(info,req,ans) in enumerate(zip(options,reqs,answers,strict=True)):
        res=getattr(getattr(ans.answer,'projection',None),'outcome',None)
        if ans.id!=req.id or not isinstance(res,hw.ProjectedPoseOutcome) or not res.within_tolerance:
            if index<6: print('Preview unreachable', info[1].round(3), 'pitch',info[2],'roll',info[3],getattr(res,'reason',getattr(ans.answer,'detail','')),flush=True)
            continue
        reachable+=1
        goal=np.asarray(res.pose.joints)
        start=np.asarray(state.commanded_joints)
        # Select a safe partial alignment on the way to the reachable intended pose.
        # This preserves clearance throughout the wrist rotation and repositioning.
        for portion in (1.,.75,.5,.25):
            step=start+(goal-start)*portion
            if not clear_sweep(controller,state,step,offsets,slot,outward):continue
            tool,tips=tips_at(controller,step,state.gripper_opening,offsets)
            R=controller.data.site('gripper_frame').xmat.reshape(3,3)
            axis_error=math.degrees(math.acos(np.clip((R@axis_tool)@desired,-1,1)))
            width_error=math.degrees(math.acos(np.clip(abs((R@width_tool)@slot_axis),0,1)))
            distance=float(np.linalg.norm(tips[2]-slot)*1000)
            distinct=not any(np.max(np.abs(np.asarray(c['goal'])-step))<.05 for c in accepted)
            if distinct:
                accepted.append({'id':f'align-{len(accepted)+1}','goal':step.tolist(),
                'tool_xyz_mm':(tool*1000).round(1).tolist(),'tip_xyz_mm':(tips[2]*1000).round(1).tolist(),
                'axis_error_deg':round(axis_error,1),'width_error_deg':round(width_error,1),
                'tip_slot_distance_mm':round(distance,1),'fraction_of_alignment':portion})
            break
        if len(accepted)>=10:break
    print("Reachable alignment endpoints",reachable,flush=True)
    return accepted


async def execute(controller,state,goal):
    initial=np.asarray(state.commanded_joints);goal=np.asarray(goal)
    count=max(1,math.ceil(float(np.max(np.abs(goal-initial)))/.22))
    require(count<=10,'Alignment requires another model batch.')
    for fraction in np.linspace(0,1,count+1)[1:]:
        q=(initial+(goal-initial)*fraction).tolist()
        current=await fresh_hold(controller.arm,stamp(state));hw.check_same_hold(state,current)
        distance=max(abs(a-b) for a,b in zip(q,current.commanded_joints))
        command=hw.JobMove(goal=hw.JobJointsGoal(joints=q),max_joint_speed=controller.speed,at_seconds=max(1.8,1.5*distance/controller.speed))
        finish=await hw.execute_move(controller.arm,current,command,purpose='Astra retained-key pre-insertion orientation')
        await hw.wait_for_holding(controller.client,ARM,finish+hw.SETTLE_NS)
        state=await fresh_hold(controller.arm,finish+hw.SETTLE_NS)
        print('Alignment step',xyz(state),'grip',state.gripper_opening*100,flush=True)
    return state


async def main(args):
    load_environment(HERE/'.env');output=args.output;output.mkdir(parents=True,exist_ok=False)
    profile=json.loads(args.pickup_profile.read_text());cal=profile['placement'];data=json.loads(args.landmarks.read_text())
    observations=[json.loads(Path(v['observation']).read_text()) for v in data['views']]
    astra=configured_client(20);api=os.environ['RUA_API_URL']
    async with hw.RuaClient(api,robot=os.environ['RUA_ROBOT'],bearer_token=auth_token(api)) as client:
        arm=client.arm(ARM,required_cameras=(CAMERA,));previous=await client.get_session();require(not previous or previous.phase.state=='ended','Another session is active.')
        controller=FreeSpace(client,arm,astra,output,.15)
        slot,error=estimate_track(controller,observations,[v['center'] for v in data['views']],cal)
        p1,_=estimate_track(controller,observations,[v['endpoints'][0] for v in data['views']],cal)
        p2,_=estimate_track(controller,observations,[v['endpoints'][1] for v in data['views']],cal)
        slot_axis=unit(p2-p1);outward=unit(np.cross(slot_axis,[0.,0.,1.]));camera,_=camera_ray(controller,observations[-1],data['views'][-1]['center'],cal)
        if outward@(camera-slot)<0:outward=-outward
        state,image,obs=await observe(client,arm,output,1);offsets=key_samples(controller,obs,data['tip_px'],cal)
        print('Wrist slot estimate mm',(slot*1000).round(1).tolist(),'long axis',slot_axis.round(2).tolist(),'outward',outward.round(2).tolist(),flush=True)
        options=await plan(controller,state,slot,outward,slot_axis,offsets)
        summary={'slot_mm':(slot*1000).round(1).tolist(),'slot_long_axis':slot_axis.tolist(),'estimated_outward_horizontal':outward.tolist(),'triangulation_residual_mm':error*1000,'tool_mm':xyz(state),'gripper_opening_percent':obs['gripper_opening_percent'],'candidates':[{k:v for k,v in o.items() if k!='goal'} for o in options]}
        (output/'candidates.json').write_text(json.dumps(summary,indent=2)+'\n');print('Alignment candidates',len(options),flush=True);require(options,'No clearance-checked alignment candidate.')
        schema={'type':'object','additionalProperties':False,'properties':{'action':{'type':'string','enum':['align','hold']},'candidate':{'type':'string','enum':['none',*[o['id'] for o in options]]},'rationale':{'type':'string'}},'required':['action','candidate','rationale']}
        t=time.monotonic();decision=await asyncio.to_thread(astra.respond_json,{'model':MODEL,'instructions':'Use the actual wrist image and triangulated marked slot to select the best clearance-checked pre-insertion key orientation. The lock entrance is the narrow dark slot in the gray cylinder on the red housing. The key must point into the side-entry slot and its blade width match the long slot axis. Prefer small axis and width errors while retaining a safe standoff. If wrist rotation is currently blocked, choose a free-space withdrawal that increases clearance for the next alignment batch. Choose only one provided candidate. This stage is free-space alignment, not contact. Hold if no option is reasonable.','input':[{'role':'user','content':[{'type':'input_text','text':json.dumps(summary)},image_input(image)]}],'reasoning':{'effort':'low'},'max_output_tokens':280,'store':False,'text':{'format':{'type':'json_schema','name':'lock_alignment','schema':schema,'strict':True}}});decision['latency_s']=round(time.monotonic()-t,2);print('Astra',decision,flush=True);(output/'decision.json').write_text(json.dumps(decision,indent=2)+'\n')
        if args.execute and decision['action']=='align':
            selected=next(o for o in options if o['id']==decision['candidate']);current=await fresh_hold(arm);hw.check_same_hold(state,current);require(math.dist(state.measured_joints,current.measured_joints)<.008,'Pose changed during reasoning.')
            async with client.session(record=True):
                state=await execute(controller,current,selected['goal'])
            state,image,obs=await observe(client,arm,output,2)
        tool,tips=tips_at(controller,state.measured_joints,state.gripper_opening,offsets);R=controller.data.site('gripper_frame').xmat.reshape(3,3);axis=R@unit(offsets[2]);width=R@unit(np.cross([1.,0.,0.],unit(offsets[2])))
        result={'tool_mm':xyz(state),'slot_mm':(slot*1000).tolist(),'outward':outward.tolist(),'slot_long_axis':slot_axis.tolist(),'tip_tool_offsets_m':offsets.tolist(),'estimated_tip_mm':(tips[2]*1000).tolist(),'estimated_distance_mm':float(np.linalg.norm(tips[2]-slot)*1000),'axis_error_deg':math.degrees(math.acos(np.clip(axis@(-outward),-1,1))),'width_error_deg':math.degrees(math.acos(np.clip(abs(width@slot_axis),0,1))),'gripper_opening_percent':state.gripper_opening*100};(output/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(result,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--pickup-profile',type=Path,required=True);p.add_argument('--landmarks',type=Path,required=True);p.add_argument('--execute',action='store_true');asyncio.run(main(p.parse_args()))
