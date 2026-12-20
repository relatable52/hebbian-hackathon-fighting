"""Supervised held-key downward orientation test using Astra and RUA feedback."""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
from pathlib import Path
import sys

import numpy as np
from hebbian_rua.client.environment import load_environment
from astra_free_space import fresh_hold
from audio_sync import auth_token
from simulator.model_pickup import MODEL, configured_client
from simulator.key_sim import mujoco as mj
from acoustic_robotics.astra import image_input

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'amit_kumar/Hebbian_Hackathon'))
from key_pick_hw import ARM,CAMERA,fresh_frame,stamp,retained,xyz,hw,require

SCHEMA={'type':'object','additionalProperties':False,'properties':{'action':{'type':'string','enum':['move_batch','verify','abort','reassess']},'pitches_deg':{'type':'array','items':{'type':'integer','enum':[40,60,75]},'maxItems':3},'rationale':{'type':'string'}},'required':['action','pitches_deg','rationale']}
# All three waypoints were individually previewed in RUA. A local mesh sweep
# verified the held key remains above the table during the transitions.
POSES={40:(.28,.006,.145),60:(.26,.006,.145),75:(.24,.006,.13)}

def orientation(point,pitch):
    x,y,_=point; yaw=math.atan2(y,x-.0388353);radial=np.array([math.cos(yaw),math.sin(yaw),0.]);side=np.array([-math.sin(yaw),math.cos(yaw),0.]);angle=math.radians(pitch);forward=math.cos(angle)*radial+np.array([0.,0.,-math.sin(angle)]);matrix=np.column_stack([np.cross(side,forward),side,forward]);q=np.zeros(4);mj.mju_mat2Quat(q,matrix.ravel());return [*q[1:].tolist(),float(q[0])]

async def main(args):
    load_environment(HERE/'.env'); output=args.output;output.mkdir(parents=True,exist_ok=False); api=os.environ['RUA_API_URL'];robot=os.environ['RUA_ROBOT'];astra=configured_client(20)
    async with hw.RuaClient(api,robot=robot,bearer_token=auth_token(api)) as client:
        arm=client.arm(ARM,required_cameras=(CAMERA,));previous=await client.get_session();require(not previous or previous.phase.state=='ended','Another session is active.')
        history=[];remaining=list(POSES); state=await fresh_hold(arm)
        if not args.execute:
            print('Read-only preview: retained key at', xyz(state), 'opening', state.gripper_opening, flush=True)
            return
        verified_hold_opening=state.gripper_opening
        async with client.session(record=True):
            for turn in range(1,7):
                state=await fresh_hold(arm);frame=await fresh_frame(client,stamp(state));after=await fresh_hold(arm,frame.captured_at_unix_ns);hw.check_same_hold(state,after);require(math.dist(state.measured_joints,after.measured_joints)<.008,'Pose changed during image capture.');state=after
                (output/f'wrist-{turn:02d}.jpg').write_bytes(frame.jpeg)
                obs={'tool_xyz_mm':xyz(state),'approach_vector':state.tool.orientation.approach,
                     'gripper_opening_percent_of_range':round(state.gripper_opening*100,3),
                     'verified_free_space_hold_opening_percent_of_range':round(verified_hold_opening*100,3),
                     'change_since_verified_hold_percentage_points':round((state.gripper_opening-verified_hold_opening)*100,3),
                     'encoder_retention_check_passed':retained(state,.0556),
                     'allowed_downward_pitch_sequence_deg':remaining,'candidate_positions_mm':{str(p):[v*1000 for v in POSES[p]]for p in remaining},'minimum_estimated_key_tip_clearance_at_final_pose_mm':43.1}
                payload={'model':MODEL,'instructions':'The user wants to check a firm grip by directing the retained key downward. The key was already picked up and verified in free space; the current encoder opening is the same as that verified hold. The gripper readings are percentages of its calibrated opening range, not lengths or forces. The wrist may show the held key edge-on. Observe the current wrist image and grip encoder. If the retention check passes and nothing indicates the key has dropped, choose the ordered reachable gradual downward pitch candidates. The executor checks the grip after each movement. At the final pose, verify retention from current feedback. Abort if the key appears lost.','input':[{'role':'user','content':[{'type':'input_text','text':json.dumps(obs)},image_input(frame.jpeg)]}],'reasoning':{'effort':'low'},'text':{'format':{'type':'json_schema','name':'downward_grasp','strict':True,'schema':SCHEMA}},'max_output_tokens':400,'store':False}
                decision=await asyncio.to_thread(astra.respond_json,payload); history.append({'observation':obs,'decision':decision});(output/'decisions.json').write_text(json.dumps(history,indent=2)+'\n');print('Astra downward:',decision,flush=True)
                current=await fresh_hold(arm);hw.check_same_hold(state,current);require(math.dist(state.measured_joints,current.measured_joints)<.008,'Held pose changed during reasoning.');state=current
                if decision['action']=='abort':break
                if decision['action']=='verify' and not remaining:
                    await asyncio.sleep(2);final=await fresh_hold(arm);verify=retained(final,.0556);(output/'result.json').write_text(json.dumps({'success':verify,'estimated_pitch_down_deg':90-math.degrees(final.tool.orientation.radians_from_down),'final_tool_xyz_mm':xyz(final),'final_gripper_opening':final.gripper_opening,'held_seconds':2},indent=2)+'\n');print('DOWNWARD_TEST_VERIFIED',verify,flush=True);return
                if decision['action']!='move_batch':continue
                chosen=decision['pitches_deg'];require(chosen and chosen==remaining[:len(chosen)],'Decision outside previewed downward sequence.')
                for pitch in chosen:
                    point=POSES[pitch];req=hw.PosePreviewCandidate(id=str(hw.uuid4()),pose=hw.PreviewPose(position=list(point),orientation=hw.QuaternionOrientation(quaternion=orientation(point,pitch)),max_joint_speed=.15));ans=(await arm.preview_poses([req])).results[0];out=getattr(getattr(ans.answer,'projection',None),'outcome',None);require(ans.id==req.id and isinstance(out,hw.ProjectedPoseOutcome) and out.within_tolerance,'Downward pose preview refused.')
                    q=out.pose.joints;distance=max(abs(a-b) for a,b in zip(q,state.commanded_joints));cmd=hw.JobMove(goal=hw.JobJointsGoal(joints=q),max_joint_speed=.15,at_seconds=max(2.,1.6*distance/.15));state=await fresh_hold(arm,stamp(state));finish=await hw.execute_move(arm,state,cmd,purpose=f'Astra retained key pitch {pitch} degrees');await hw.wait_for_holding(client,ARM,finish+hw.SETTLE_NS);state=await fresh_hold(arm,finish+hw.SETTLE_NS);remaining.pop(0);print('Measured pose',xyz(state),'opening',state.gripper_opening,'pitch down',90-math.degrees(state.tool.orientation.radians_from_down),flush=True)
        (output/'result.json').write_text(json.dumps({'success':False,'remaining_pitches':remaining},indent=2)+'\n')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--execute',action='store_true');asyncio.run(main(parser.parse_args()))
