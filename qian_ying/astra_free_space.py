"""Astra-guided lift and withdrawal with retained-key encoder checks."""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
from pathlib import Path
import sys
from uuid import uuid4

import numpy as np
from hebbian_rua.client.environment import load_environment

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'amit_kumar/Hebbian_Hackathon'))
from key_pick_hw import ARM, CAMERA, stable, stamp, fresh_frame, retained, xyz, hw, require
from audio_sync import auth_token
from simulator.model_pickup import configured_client
from simulator.key_sim import RUA, mujoco as mj
from acoustic_robotics.astra import MODEL, image_input

SCHEMA = {'type':'object','additionalProperties':False,'properties':{
    'action':{'type':'string','enum':['move_batch','verify','reassess','abort']},
    'increments_mm':{'type':'array','maxItems':10,'items':{'type':'array','minItems':3,'maxItems':3,'items':{'type':'number'}}},
    'rationale':{'type':'string'}},'required':['action','increments_mm','rationale']}


async def fresh_hold(arm, after=0):
    for _ in range(12):
        try:
            s = await stable(arm, after)
            require(s.mode == hw.ArmMode.holding and retained(s,.0556), 'Key retention or holding state changed.')
            return s
        except (TimeoutError, RuntimeError) as error:
            if not isinstance(error, TimeoutError) and 'No feedback' not in str(error) and 'busy or unavailable' not in str(error):
                raise
            print('Waiting for fresh holding feedback.',flush=True)
            await asyncio.sleep(.3)
    raise RuntimeError('Fresh arm feedback did not return.')


class FreeSpace:
    def __init__(self, client, arm, astra, output, speed):
        self.client, self.arm, self.astra, self.output = client, arm, astra, output
        self.speed = speed
        sys.path.insert(0, str(RUA/'examples/mujoco_sim'))
        from so101_model import So101MujocoModelPin
        self.model=mj.MjModel.from_xml_path(str(So101MujocoModelPin.load().model_path))
        self.data=mj.MjData(self.model)
        self.history=[]

    def nominal_pose(self, state):
        self.data.qpos[:5]=state.commanded_joints
        self.data.qpos[5]=state.gripper_opening*1.5
        mj.mj_forward(self.model,self.data)
        site=self.data.site('gripper_frame'); quat=np.zeros(4); mj.mju_mat2Quat(quat,site.xmat)
        return site.xpos.copy(), [*quat[1:].tolist(),float(quat[0])]

    async def observe(self):
        state=await fresh_hold(self.arm)
        frame=await fresh_frame(self.client,stamp(state))
        verified=await fresh_hold(self.arm,frame.captured_at_unix_ns)
        hw.check_same_hold(state,verified)
        require(math.dist(state.measured_joints,verified.measured_joints)<.008,'The held pose changed during the wrist exposure.')
        (self.output/f'wrist-{len(self.history)+1:02d}.jpg').write_bytes(frame.jpeg)
        return verified,frame.jpeg

    async def reason(self,state,image):
        position=xyz(state); nominal,_=self.nominal_pose(state)
        obs={'actual_tool_xyz_mm':position,'nominal_target_xyz_mm':(nominal*1000).tolist(),
             'joint_positions_rad':state.measured_joints,'gripper_opening':state.gripper_opening,
             'verified_grasp_opening':.0556,'prior_lift_mm':29.9,'stand_top_mm':40,
             'goal':'Lift the entire held key above the stand, then retreat toward the base into free space.',
             'motion_limits':{'vertical_increment_mm':[0,12],'retreat_increment_mm':[-15,0],
                              'retreat_permitted_above_measured_z_mm':130,'maximum_tool_z_mm':165,
                              'minimum_tool_x_mm':270,'target_tool_x_mm_max':310,'target_tool_z_mm_min':130},
             'previous':self.history[-1:]}
        instructions=('You are supervising a real SO-101 with a verified key grasp. Inspect one current wrist image and actual encoder feedback. '
            'Keep both jaws closed. Lift in vertical increments of up to 12 mm until the measured tool is above 130 mm; '
            'then retreat toward the base in increments of at most 15 mm while maintaining height and the held key orientation. '
            'No lateral motion is necessary. Choose a batch of up to ten relative XYZ increments in millimetres. '
            'The executor checks actual gripper retention, reachability and measured height after each increment. '
            'Choose verify only when the key appears retained and free of the stand at the goal; abort if retention or clearance is uncertain.')
        decision=await asyncio.to_thread(self.astra.respond_json,{'model':MODEL,'instructions':instructions,'input':[{'role':'user','content':[
            {'type':'input_text','text':json.dumps(obs,allow_nan=False)},image_input(image)]}], 'reasoning':{'effort':'low'},
            'text':{'format':{'type':'json_schema','name':'free_space_motion','schema':SCHEMA,'strict':True}},'max_output_tokens':500,'store':False})
        self.history.append({'observation':obs,'decision':decision});(self.output/'decisions.json').write_text(json.dumps(self.history,indent=2)+'\n'); print('Astra free space:',decision,flush=True)
        current=await fresh_hold(self.arm); hw.check_same_hold(state,current)
        require(math.dist(state.measured_joints,current.measured_joints)<.008,'Arm moved during model reasoning.')
        return current,decision

    async def move(self,state,increment):
        delta=np.asarray(increment,dtype=float);require(delta.shape==(3,) and np.isfinite(delta).all(),'Invalid model move.')
        x,y,z=xyz(state)
        require(-15<=delta[0]<=0 and abs(delta[1])<=.001 and 0<=delta[2]<=12 and np.linalg.norm(delta)>0,'Move exceeds free-space bounds.')
        if delta[0]<0 and z<130:
            print('Actual height requires another vertical step before retreat.',flush=True);return None
        nominal,quat=self.nominal_pose(state); target=nominal+delta/1000
        require(target[0]>=.270 and target[2]<=.170,'Target exceeds verified free-space envelope.')
        a=nominal[:2]-np.array([.0388353,0.]); b=target[:2]-np.array([.0388353,0.]); yaw=math.atan2(b[1],b[0])-math.atan2(a[1],a[0]); orient=hw.rotate_orientation(quat,yaw)
        req=hw.PosePreviewCandidate(id=str(uuid4()),pose=hw.PreviewPose(position=target.tolist(),orientation=hw.QuaternionOrientation(quaternion=orient),max_joint_speed=self.speed))
        answer=(await self.arm.preview_poses([req])).results[0]; outcome=getattr(getattr(answer.answer,'projection',None),'outcome',None)
        if not isinstance(outcome,hw.ProjectedPoseOutcome) or not outcome.within_tolerance or answer.id!=req.id:
            print('Replanning from RUA reachability feedback.',flush=True);return None
        goal=outcome.pose.joints;distance=max(abs(a-b) for a,b in zip(goal,state.commanded_joints));require(distance<.20,'Previewed joint increment is too large.')
        speed=self.speed; seconds=max(1.8,1.6*distance/speed)
        state=await fresh_hold(self.arm,stamp(state));cmd=hw.JobMove(goal=hw.JobJointsGoal(joints=goal),max_joint_speed=speed,at_seconds=seconds)
        finish=await hw.execute_move(self.arm,state,cmd,purpose='Astra retained-key free-space movement')
        await hw.wait_for_holding(self.client,ARM,finish+hw.SETTLE_NS); result=await fresh_hold(self.arm,finish+hw.SETTLE_NS)
        print('Measured free-space tool mm', [round(v,2) for v in xyz(result)], 'opening',round(result.gripper_opening,4),flush=True)
        return result

    async def run(self):
        for _ in range(12):
            try:
                state,image=await self.observe();state,decision=await self.reason(state,image)
                if decision['action']=='abort': return False
                if decision['action']=='verify':
                    p=xyz(state);require(p[2]>=130 and p[0]<=310,'Free-space position has not yet been reached.');await asyncio.sleep(1);end=await fresh_hold(self.arm);require(retained(end,.0556),'Retention changed.');return True
                if decision['action']!='move_batch':continue
                for move in decision['increments_mm'][:10]:
                    state=await self.move(state,move)
                    if state is None:break
            except RuntimeError as error:
                if 'feedback' not in str(error).lower() and 'camera' not in str(error).lower() and 'tracking lag' not in str(error).lower(): raise
                print('Temporary execution interruption; reassessing from a fresh hold.',error,flush=True)
                await asyncio.sleep(.5)
        return False


async def main(args):
    require(0 < args.speed <= .3, 'Choose a free-space speed above zero and at most 0.3 rad/s.')
    load_environment(HERE/'.env'); api=os.environ['RUA_API_URL']; robot=os.environ['RUA_ROBOT']; output=args.output;output.mkdir(parents=True,exist_ok=False)
    async with hw.RuaClient(api,robot=robot,bearer_token=auth_token(api)) as client:
        arm=client.arm(ARM,required_cameras=(CAMERA,)); session=await client.get_session();require(not session or session.phase.state=='ended','Another session is active.')
        state=await fresh_hold(arm);require(xyz(state)[2]>70,'Expected the previously verified lift pose.')
        if not args.execute:
            print('Read-only preview: held key',xyz(state),'opening',state.gripper_opening,flush=True)
            return
        controller=FreeSpace(client,arm,configured_client(20),output,args.speed)
        async with client.session(record=True):
            success=await controller.run()
        (output/'result.json').write_text(json.dumps({'success':success,'gripper_left_holding':True},indent=2)+'\n');print('FREE_SPACE_VERIFIED',success,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--execute',action='store_true');p.add_argument('--speed',type=float,default=.10,help='Validated default 0.10 rad/s; faster settings require physical validation');asyncio.run(main(p.parse_args()))
