import { expect, test } from 'vitest';

import { formatValue, points, type Reward, rewardGroups, termEnglish, termMeaning, termTitle } from './terms';

const term = (changes: Partial<Reward>): Reward => ({
  name: 'x',
  group: null,
  mode: null,
  params: {},
  stages: [],
  function: null,
  code: null,
  settings: [],
  weight: 1,
  kind: 'reward',
  negative_function: false,
  contribution: null,
  ...changes,
});

test('points use the last scheduled weight and the sign of the function', () => {
  const stages = [{ iteration: 0, value: 0 }, { iteration: 600, value: 3 }];
  expect(points(term({ weight: 0, stages, negative_function: true }), 'weight')).toBe(-3);
  expect(points(term({ weight: -1 }), 'weight')).toBe(-1);
  expect(points(term({ contribution: 0.4 }), 'contribution')).toBe(0.4);
});

test('rewards are grouped and sorted by size', () => {
  const groups = rewardGroups(
    [
      term({ name: 'small' }),
      term({ name: 'bad', weight: -2, kind: 'penalty' }),
      term({ name: 'big', weight: 4 }),
    ],
    'weight',
  );
  expect(groups.map((g) => [g.kind, g.terms.map((t) => t.name)])).toEqual([
    ['reward', ['big', 'small']],
    ['penalty', ['bad']],
  ]);
});

test('unknown terms are explained by their own description', () => {
  const code = { file: '', path: '', line: 1, own: true, text: 'def f():\n  """Keep the\n  beak shut.\n\n  More."""' };
  expect(termMeaning({ name: 'beak', code })).toBe('Keep the beak shut.');
  expect(termTitle('beak')).toBe('beak');
  expect(termEnglish('beak')).toBeUndefined();
  expect(termEnglish('track_linear_velocity')).toBe('Linear velocity tracking');
  expect(termMeaning({ name: 'track_linear_velocity', code })).toMatch(/^跟上前後左右速度。/);
  expect(termTitle('track_linear_velocity')).toBe('線速度追蹤');
});

test('values are readable', () => {
  expect(formatValue({ a: [0.1, 2], b: true })).toBe('a: [0.1, 2]、b: 是');
});
