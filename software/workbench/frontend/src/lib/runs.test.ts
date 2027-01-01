import { expect, test } from 'vitest';

import type { Run } from '../api/client';
import { DEFAULT_SORT, experimentName, sortRuns, taskTitle, worldText } from './runs';

const world: Run['world'] = {
  simulator: 'Newton',
  physics_engine: 'MuJoCo Warp',
  motor: 'feetech',
  terrain: 'flat',
  backlash: false,
};
const title = (task: string | null, experiment = 'x', terrain: 'flat' | 'rough' = 'flat') =>
  taskTitle({ task, experiment, world: { ...world, terrain } });

test('a task is named in plain words, from its folder when it was not recorded', () => {
  expect(title('Replica-Velocity-Rough-MicroDuck-HD1910', 'x', 'rough')).toBe('走路・崎嶇地形');
  expect(title('Isaac-Cartpole')).toBe('倒立擺（範例）');
  expect(title(null, 'microduck_hd1910_velocity')).toBe('走路・平地');
  expect(title(null, 'microduck_hd1910_hop_v2')).toBe('跳躍');
  expect(title(null, 'microduck_hd1910_ballkickleft')).toBe('左腳踢球');
  expect(title(null, 'ball_kick_right')).toBe('右腳踢球');
  expect(title(null, 'microduck_hd1910_standup')).toBe('跌倒後爬起');
  expect(title(null, 'roller_standup')).toBe('輪鞋');
  expect(title('Something-New')).toBe('Something-New');
});

test('the simulated world is told in one line', () => {
  expect(worldText(world)).toBe('飛特官方馬達參數・平地');
  expect(worldText({ ...world, terrain: 'rough', backlash: true })).toBe('飛特官方馬達參數・崎嶇地形・有齒隙');
  expect(worldText({ ...world, motor: null, terrain: null })).toBe('');
});

test('runs without a value come last in both directions', () => {
  const run = (id: string, reward: number | null, day: number) =>
    ({ id, reward, updated_at: `2026-12-0${day}T00:00:00Z` }) as Run;
  const runs = [run('a', 5, 3), run('b', null, 2), run('c', 90, 1)];
  const order = (columnAccessor: string, direction: 'asc' | 'desc') =>
    sortRuns(runs, { columnAccessor, direction }, (id) => ({ b: 0.2, c: 0.1 })[id])
      .map((r) => r.id)
      .join('');
  expect(order('reward', 'asc')).toBe('acb');
  expect(order('reward', 'desc')).toBe('cab');
  expect(order('speed_error', 'asc')).toBe('cba');
  expect(order('updated_at', 'asc')).toBe('cba');
  expect(order('gone', 'asc')).toBe('abc');
  expect(sortRuns(runs, DEFAULT_SORT, () => null)[0]!.id).toBe('a');
});

test('an experiment is named after the day and the skill', () => {
  const day = new Date(2027, 0, 5);
  expect(experimentName('Replica-Velocity-Flat-MicroDuck-HD1910FT', day)).toBe('2027-01-05_velocity');
  expect(experimentName('', day)).toBe('2027-01-05_training');
});
