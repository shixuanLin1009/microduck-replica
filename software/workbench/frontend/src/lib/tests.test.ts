import { expect, test } from 'vitest';

import { placeOf, TRUNK } from './anatomy';
import { isWalking, pushName, skillMetrics, sortTests, testTitle } from './tests';

test('names of tests', () => {
  expect(testTitle('forward_fast')).toBe('快速前進');
  expect(testTitle(pushName('left', 2))).toBe('從左邊推 2 N');
  expect(testTitle('something_new')).toBe('something_new');
  expect(sortTests(['push_left_2', 'push_front_3', 'push_front_1', 'left', 'stand'])).toEqual([
    'stand',
    'left',
    'push_front_1',
    'push_front_3',
    'push_left_2',
  ]);
});

test('numbers of a skill', () => {
  // Named here, as in results from before the task package named its numbers.
  expect(skillMetrics({ metrics: { height_cm: 3.14, standing: 0.5, new_number: 1 }, titles: {} })).toEqual([
    { title: '最後站著', value: '50%' },
    { title: '離地高度', value: '3.1 公分' },
  ]);
  const titles: Record<string, [string, string]> = { spins: ['轉的圈數', '圈'], done: ['轉完', '%'], tilt: ['側傾', '°'] };
  expect(skillMetrics({ metrics: { spins: 1.5, done: 1, tilt: null, fell: 0 }, titles })).toEqual([
    { title: '轉的圈數', value: '1.50 圈' },
    { title: '轉完', value: '100%' },
    { title: '側傾', value: '–' },
    { title: '跌倒', value: '0%' },
  ]);
  expect(testTitle('upside_down', { upside_down: '從倒立開始' })).toBe('從倒立開始');
  expect(isWalking('Replica-Velocity-Flat-MicroDuck-HD1910FT')).toBe(true);
  expect(isWalking('Mjlab-Hop-Flat-MicroDuck-HD1910FT')).toBe(false);
});

test('terms of both engines have a place on the robot', () => {
  expect(placeOf('track_linear_velocity')).toBe(placeOf('track_lin_vel'));
  expect(placeOf('foot_slip').hint).toBe('feet');
  expect(placeOf('head_pose_bias').body).toBe('neck');
  expect(placeOf('randomize_head_com').body).toBe('jaw_soft');
  expect(placeOf('body_pose_commands').hint).toBe('tilt');
  expect(placeOf('velocity_commands').hint).toBe('speed');
  expect(placeOf('actions').parts).toHaveLength(14);
  expect(placeOf('a_new_term').body).toBe(TRUNK);
});
