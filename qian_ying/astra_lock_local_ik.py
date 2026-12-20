"""Local SO-101 inverse kinematics for a wrist-localized lock alignment target."""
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
from astra_lock_search import observe
from astra_lock_approach import tips_at
from astra_lock_align import unit
from audio_sync import auth_token
from simulator.model_pickup import MODEL, configured_client
from simulator.key_sim import mujoco as mj
from acoustic_robotics.astra import image_input

HERE=Path(__file__).resolve().parent


def solve_local(controller, state, target, inward, width_axis, offsets, sign, seeds):
    """Damped numerical IK uses the pinned arm's FK and measured joint seeds."""
    axis_tool=unit(offsets[2]);width_tool=unit(np.cross([1.,0.,0.],axis_tool))
    lo=controller.model.jnt_range[:5,0]+.008;hi=controller.model.jnt_range[:5,1]-.008
    def evaluate(q):
        tool,tips=tips_at(controller,q,state.gripper_opening,offsets)
        R=controller.data.site('gripper_frame').xmat.reshape(3,3)
        return tips[2],R@axis_tool,R@width_tool,tool,tips
    def residual(q):
        tip,axis,width,_,_=evaluate(q)
        return np.r_[(tip-target)*1000,65*(axis-inward),45*(width-sign*width_axis)]
    solutions=[]
    for seed in seeds:
        q=np.clip(np.asarray(seed).copy(),lo,hi);damping=.02
        for _ in range(100):
            error=residual(q)
            J=np.column_stack([(residual(q+np.eye(5)[i]*1e-5)-error)/1e-5 for i in range(5)])
            delta=np.clip(np.linalg.solve(J.T@J+damping*np.eye(5),-J.T@error),-.25,.25)
            trial=np.clip(q+delta,lo,hi)
            if np.linalg.norm(residual(trial))<np.linalg.norm(error):
                q=trial;damping=max(.001,damping*.4)
            else:damping*=5
            if np.linalg.norm(delta)<1e-5:break
        tip,axis,width,tool,tips=evaluate(q)
        solutions.append({'goal':q.tolist(),'cost':float(np.linalg.norm(residual(q))),
            'tool_mm':(tool*1000).round(1).tolist(),'tip_mm':(tip*1000).round(1).tolist(),
            'position_error_mm':round(float(np.linalg.norm(tip-target)*1000),2),
            'axis_error_deg':round(math.degrees(math.acos(np.clip(axis@inward,-1,1))),1),
            'width_error_deg':round(math.degrees(math.acos(np.clip(abs(width@width_axis),0,1))),1)})
    return min(solutions,key=lambda s:s['cost'])


def path_safe(controller,state,waypoints,offsets,slot,outward,minimum=.020):
    initial=np.asarray(state.measured_joints)
    for target in waypoints:
        for q in np.linspace(initial,target,60):
            tool,tips=tips_at(controller,q,state.gripper_opening,offsets)
            points=np.vstack((tool,tips))
            if tool[2]<.095 or tips[:,2].min()<.060 or np.min((points-slot)@outward)<minimum or np.min(np.linalg.norm(points-slot,axis=1))<minimum+.005:
                return False
        initial=np.asarray(target)
    return True


async def validate_pose(controller, state, q):
    tool,_=tips_at(controller,q,state.gripper_opening,np.zeros((1,3)))
    site=controller.data.site('gripper_frame');quat=np.zeros(4);mj.mju_mat2Quat(quat,site.xmat)
    req=hw.PosePreviewCandidate(id=str(uuid4()),pose=hw.PreviewPose(position=tool.tolist(),
        orientation=hw.QuaternionOrientation(quaternion=[*quat[1:].tolist(),float(quat[0])]),max_joint_speed=controller.speed))
    ans=(await controller.arm.preview_poses([req])).results[0]
    result=getattr(getattr(ans.answer,'projection',None),'outcome',None)
    require(ans.id==req.id and isinstance(result,hw.ProjectedPoseOutcome) and result.within_tolerance,
            'RUA refused the locally solved joint endpoint: '+str(getattr(result,'reason',getattr(ans.answer,'detail',''))))
    require(np.max(np.abs(np.asarray(result.pose.joints)-q))<.035,'RUA pose differs from local IK solution.')


async def run_path(controller,state,waypoints,offsets,slot,outward,minimum=.020):
    require(path_safe(controller,state,waypoints,offsets,slot,outward,minimum),'Local joint sweep violates key clearance.')
    for target in waypoints:
        target=np.asarray(target)
        await validate_pose(controller,state,target)
        current=await fresh_hold(controller.arm,stamp(state));hw.check_same_hold(state,current)
        delta=float(np.max(np.abs(target-np.asarray(current.commanded_joints))))
        command=hw.JobMove(goal=hw.JobJointsGoal(joints=target.tolist()),max_joint_speed=controller.speed,
                           at_seconds=max(2.,1.4*delta/controller.speed))
        finish=await hw.execute_move(controller.arm,current,command,purpose='Astra target, locally solved lock alignment')
        await hw.wait_for_holding(controller.client,ARM,finish+hw.SETTLE_NS)
        state=await fresh_hold(controller.arm,finish+hw.SETTLE_NS)
        print('Local IK measured',xyz(state),'grip',state.gripper_opening*100,flush=True)
    return state


async def main(args):
    load_environment(HERE/'.env');output=args.output;output.mkdir(parents=True,exist_ok=False)
    geometry=json.loads(args.geometry.read_text());slot=np.array(geometry['slot_mm'])/1000;outward=np.array(geometry['outward']);inward=-outward
    long_axis=np.array(geometry['slot_long_axis']);width_axis=unit(long_axis-(long_axis@inward)*inward)
    offsets=np.array(geometry['tip_tool_offsets_m']);api=os.environ['RUA_API_URL'];astra=configured_client(20)
    async with hw.RuaClient(api,robot=os.environ['RUA_ROBOT'],bearer_token=auth_token(api)) as client:
        arm=client.arm(ARM,required_cameras=(CAMERA,));prev=await client.get_session();require(not prev or prev.phase.state=='ended','Another session is active.')
        controller=FreeSpace(client,arm,astra,output,.15);state,image,obs=await observe(client,arm,output,1)
        q0=np.asarray(state.measured_joints);seeds=[q0,q0+np.array([0,0,0,0,-math.pi]),np.array([q0[0],-1.6,1.,1.,-2.2]),np.array([q0[0],-.8,.8,.3,1.5])]
        options=[]
        minimum=.005 if args.close_view else (.010 if args.near else .020)
        for standoff in ((.030,.028,.025) if args.close_view else ((.035,.030,.025) if args.near else (.055,.050,.045))):
            for sign in (-1,1):
                solution=solve_local(controller,state,slot+outward*standoff,inward,width_axis,offsets,sign,seeds)
                goal=np.asarray(solution['goal']);roll=q0.copy();roll[4]=goal[4]
                # First roll in open space, then advance the remaining joints.
                if (args.near or args.close_view) and abs(goal[4]-q0[4])>.35:continue
                waypoints=[goal.tolist()] if abs(goal[4]-q0[4])<.35 else [roll.tolist(),goal.tolist()]
                if not path_safe(controller,state,waypoints,offsets,slot,outward,minimum):continue
                solution.update({'id':f'target-{len(options)+1}','standoff_mm':round(standoff*1000,1),'waypoints':waypoints})
                options.append(solution)
        require(options,'No locally solved, clearance-checked lock alignment path.')
        visible=[{k:v for k,v in opt.items() if k not in ('goal','waypoints','cost')} for opt in options]
        summary={'slot_mm':geometry['slot_mm'],'inward_direction':inward.tolist(),'slot_long_axis':long_axis.tolist(),'current_tool_mm':xyz(state),'targets':visible}
        (output/'candidates.json').write_text(json.dumps(summary,indent=2)+'\n');print('Local IK targets',visible,flush=True)
        schema={'type':'object','additionalProperties':False,'properties':{'action':{'type':'string','enum':['align','hold']},'target':{'type':'string','enum':['none',*[o['id'] for o in options]]},'rationale':{'type':'string'}},'required':['action','target','rationale']}
        start=time.monotonic();decision=await asyncio.to_thread(astra.respond_json,{'model':MODEL,'instructions':'Reason only about the physical lock insertion target from this current wrist image. The marked dark slot in the red lock is the target. Local IK has computed safe standoff alignment targets. Choose the target with the best estimated blade axis and width alignment while outside the lock. The arm checks grip and geometry locally. No contact or insertion from these targets yet.','input':[{'role':'user','content':[{'type':'input_text','text':json.dumps(summary)},image_input(image)]}],'reasoning':{'effort':'low'},'max_output_tokens':200,'store':False,'text':{'format':{'type':'json_schema','name':'local_ik_target','schema':schema,'strict':True}}});decision['latency_s']=round(time.monotonic()-start,2);(output/'decision.json').write_text(json.dumps(decision,indent=2)+'\n');print('Astra target',decision,flush=True)
        if args.execute and decision['action']=='align':
            chosen=next(o for o in options if o['id']==decision['target']);current=await fresh_hold(arm);hw.check_same_hold(state,current);require(math.dist(state.measured_joints,current.measured_joints)<.008,'Arm changed during target reasoning.')
            async with client.session(record=True):
                state=await run_path(controller,current,chosen['waypoints'],offsets,slot,outward,minimum)
            state,image,obs=await observe(client,arm,output,2)
        tool,tips=tips_at(controller,state.measured_joints,state.gripper_opening,offsets);R=controller.data.site('gripper_frame').xmat.reshape(3,3);axis=R@unit(offsets[2]);width=R@unit(np.cross([1.,0.,0.],unit(offsets[2])))
        result={**geometry,'tool_mm':xyz(state),'estimated_tip_mm':(tips[2]*1000).tolist(),'estimated_distance_mm':float(np.linalg.norm(tips[2]-slot)*1000),'axis_error_deg':math.degrees(math.acos(np.clip(axis@inward,-1,1))),'width_error_deg':math.degrees(math.acos(np.clip(abs(width@width_axis),0,1))),'gripper_opening_percent':state.gripper_opening*100};(output/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(result,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--geometry',type=Path,required=True);p.add_argument('--execute',action='store_true');p.add_argument('--near',action='store_true',help='Use the near-slot noncontact alignment envelope');p.add_argument('--close-view',action='store_true',help='Use the conservative close-view noncontact envelope after fresh visual confirmation');asyncio.run(main(p.parse_args()))
