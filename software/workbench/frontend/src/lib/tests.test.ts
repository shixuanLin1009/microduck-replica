import { expect, test } from 'vitest';

import { placeOf, TRUNK } from './anatomy';
import { pushName, sortTests, testTitle } from './tests';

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
