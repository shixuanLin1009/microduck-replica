import { expect, test } from 'vitest';

import type { Motion } from '../api/client';
import { scoreMotion, signed, tilt } from './motion';
import type { Recipe } from './terms';

const motion = {
  terms: ['air_time', 'action_rate_l2', 'new_term'],
  rewards: [
    [0.5, 2, 9],
    [1, 0, 9],
  ],
} as Motion;
const recipe = {
  rewards: [
    { name: 'air_time', weight: 3, stages: null },
    {
      name: 'action_rate_l2',
      weight: -0.1,
      stages: [
        { iteration: 0, value: -0.1 },
        { iteration: 500, value: -1 },
      ],
    },
  ],
} as unknown as Recipe;

test('scores use the weights at the end of the training', () => {
  const scores = scoreMotion(motion, recipe);
  expect(scores.terms.get('air_time')).toEqual([1.5, 3]);
  expect(scores.terms.get('action_rate_l2')).toEqual([-2, -0]);
  // A term that the training did not have does not count.
  expect(scores.terms.has('new_term')).toBe(false);
  expect(scores.total).toEqual([-0.5, 3]);
});

test('tilt ignores the heading', () => {
  const s = Math.SQRT1_2;
  expect(tilt([0, 0, s, s])).toBeCloseTo(0);
  expect(tilt([s, 0, 0, s])).toBeCloseTo(90);
});

test('signed', () => {
  expect([1.234, -0.5, -0.001].map((v) => signed(v))).toEqual(['+1.23', '−0.50', '0.00']);
});
