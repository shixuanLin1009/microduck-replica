import { expect, test } from 'vitest';

import { formatNumber, groupTags, smooth } from './metrics';

test('both engines land in the same groups, each tag once', () => {
  const groups = groupTags([
    'Train/mean_reward',
    'Training/mean_reward',
    'Training/mean_reward/time',
    'Episode_Reward/air_time',
    'Episode_Termination/fell_over',
    'Episode_Termination/time_out',
    'Perf/total_fps',
    'Custom/thing',
  ]);
  expect(Object.fromEntries(groups.map((g) => [g.id, g.tags]))).toEqual({
    key: ['Training/mean_reward', 'Episode_Termination/fell_over'],
    reward: ['Episode_Reward/air_time'],
    behaviour: ['Episode_Termination/time_out'],
    speed: ['Performance/steps_per_second'],
    other: ['Custom/thing'],
  });
});

test('smoothing keeps constants and gaps', () => {
  expect(smooth([2, null, 2], 0.9)).toEqual([2, null, 2]);
  expect(smooth([0, 1], 0)).toEqual([0, 1]);
});

test('numbers stay readable at any size', () => {
  expect([null, 0, 0.0001709, 0.1677, 151388].map(formatNumber)).toEqual([
    '–',
    '0',
    '1.71e-4',
    '0.1677',
    '151,388',
  ]);
});
