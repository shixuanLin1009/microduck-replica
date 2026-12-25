import { expect, test } from 'vitest';

import type { Run } from '../api/client';
import { taskTitle, worldText } from './runs';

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
