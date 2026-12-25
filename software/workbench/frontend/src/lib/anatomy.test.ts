import { expect, test } from 'vitest';

import { jointsOf } from './anatomy';

const names = (name: string, params: Record<string, unknown>) =>
  jointsOf({ name, params }).map((joint) => joint.name);

test('joints that are written out keep their order', () => {
  expect(names('joint_pos', { joint_names: ['right_knee', 'neck_pitch', 'left_hip_yaw'] })).toEqual([
    'right_knee',
    'neck_pitch',
    'left_hip_yaw',
  ]);
});

test('every joint leads to the body that it turns', () => {
  const joints = jointsOf({ name: 'joint_pos', params: {} });
  expect(joints).toHaveLength(14);
  expect(new Set(joints.map((joint) => joint.body)).size).toBe(14);
  expect(joints.find((joint) => joint.name === 'left_knee')).toMatchObject({ title: '左膝', body: 'leg' });
  expect(joints.find((joint) => joint.name === 'right_hip_yaw')?.body).toBe('bearing_roll');
  expect(joints.find((joint) => joint.name === 'head_pitch')?.body).toBe('neck_pitch');
});

test('patterns, also inside the robot that a term selects', () => {
  expect(names('hip_yaw_twist', { asset_cfg: { joint_names: ['.*hip_yaw.*'] } })).toEqual([
    'left_hip_yaw',
    'right_hip_yaw',
  ]);
  expect(names('pose', { asset_cfg: { joint_names: ['^(?!passive_).*'] } })).toHaveLength(14);
  expect(names('joint_vel', { asset_cfg: { joint_names: ['(?P<bad>'] } })).toHaveLength(14);
});

test('a term that is not about joints has none', () => {
  expect(names('upright', { std: 0.2 })).toEqual([]);
  expect(names('air_time', { sensor_cfg: { body_names: ['ankle_left'] } })).toEqual([]);
});
