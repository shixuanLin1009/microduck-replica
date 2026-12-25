import { expect, test } from 'vitest';

import { describe as name, type Environment, formatRange, freeSpeed, KGCM, type Setting, settingValue, torqueAt } from './environment';

const setting = (changes: Partial<Setting>): Setting => ({
  id: 'x',
  term: null,
  path: 'a.b',
  value: null,
  mode: null,
  stages: [],
  place: null,
  ...changes,
});
const environment = { simulation_step_s: 0.005, actions_per_second: 50 } as Environment;
const show = (changes: Partial<Setting>) => settingValue(setting(changes), environment);

test('ranges are short', () => {
  expect(formatRange([-0.3, 0.3], 1, 'm/s')).toBe('±0.3 m/s');
  expect(formatRange([6.4, 8.4], 1, 'V')).toBe('6.4 到 8.4 V');
  expect(formatRange({ x: [-0.003, 0.003], y: [-0.003, 0.003] }, 1000, 'mm')).toBe('x、y 各 ±3 mm');
  expect(formatRange([0, 0])).toBe('0');
});

test('steps are shown as time', () => {
  expect(show({ id: 'command_delay', value: [3, 6] })).toBe('15 到 30 ms（3 到 6 個物理步）');
  expect(show({ id: 'sensor_delay', term: 'joint_vel', value: [1, 1] })).toBe('20 ms（1 個控制步）');
});

test('values have the unit of what they belong to', () => {
  expect(show({ id: 'noise', term: 'imu', value: { ang_vel: 0.03, gravity: 0.01 } })).toBe(
    '角速度 ±0.03 rad/s，重力方向 ±0.01',
  );
  expect(show({ id: 'noise', term: 'joint_vel', value: [-0.25, 0.25] })).toBe('±0.25 rad/s');
  expect(show({ id: 'event', term: 'mass_inertia', value: [0.9, 1.1] })).toBe('標準值 × 0.9 到 1.1');
  expect(show({ id: 'event', term: 'randomize_com', value: 0.015 })).toBe('±15 mm');
  expect(show({ id: 'gravity', value: [0, 0, -9.81] })).toBe('9.81 m/s²');
  expect(show({ id: 'standing_pose', value: { '.*hip_yaw': 0, left_ankle: 0.453 } })).toBe('左踝 26°，其餘 0°');
});

test('a setting that is not known keeps its own name', () => {
  expect(name(setting({ id: 'new_thing', path: 'sim.new_thing' }))).toMatchObject({ title: 'new_thing', plain: '' });
});

test('torque falls to zero at the free speed', () => {
  // The numbers of the Feetech fit, which the training's README also gives.
  const motor = { kt: 0.5645, resistance: 2.9665, max_pwm: 0.97 };
  expect(torqueAt(motor, 7.4, 0)).toBeCloseTo(1.37, 2);
  expect(torqueAt(motor, 7.4, 0) * KGCM).toBeCloseTo(13.9, 1);
  expect(freeSpeed(motor, 7.4)).toBeCloseTo(12.7, 1);
  expect(torqueAt(motor, 7.4, freeSpeed(motor, 7.4))).toBeCloseTo(0);
  expect(torqueAt({ ...motor, max_current: 1 }, 7.4, 0)).toBeCloseTo(0.5645);
});
