import type { Score } from '../api/client';
import { formatPercent } from './metrics';

export type ScoreResult = NonNullable<Score['result']>;

/** The walking tests. The recording of each has the same name. */
export const WALKS: Record<string, string> = {
  stand: '站著不動',
  forward_slow: '慢速前進',
  forward_fast: '快速前進',
  backward: '後退',
  left: '向左走',
  right: '向右走',
  turn_left: '原地左轉',
  turn_right: '原地右轉',
};
export const SIDES = [
  ['front', '從前面推'],
  ['back', '從後面推'],
  ['left', '從左邊推'],
  ['right', '從右邊推'],
] as const;

/** What each recording of another skill shows. */
const SKILL_TESTS: Record<string, string> = {
  success: '成功的一隻',
  failure: '失敗的一隻',
  face_down: '從趴著開始',
  face_up: '從仰躺開始',
  on_side: '從側躺開始',
  sitting: '從坐著開始',
};

type Unit = 'share' | 'cm' | 's' | 'm' | 'm/s' | '°';
/** The numbers of a skill, in the order of the page. Shares are of the robots, the rest medians. */
const METRICS: [string, string, Unit][] = [
  ['flew', '雙腳離地', 'share'],
  ['full_turn', '轉滿一圈', 'share'],
  ['turned_again', '又多轉了一圈', 'share'],
  ['hit', '踢到球', 'share'],
  ['landed', '落地後站穩', 'share'],
  ['standing', '最後站著', 'share'],
  ['standing_face_down', '從趴著站起來', 'share'],
  ['standing_face_up', '從仰躺站起來', 'share'],
  ['standing_on_side', '從側躺站起來', 'share'],
  ['standing_sitting', '從坐著站起來', 'share'],
  ['fell', '跌倒', 'share'],
  ['height_cm', '離地高度', 'cm'],
  ['flight_s', '離地時間', 's'],
  ['turn_deg', '轉動角度', '°'],
  ['air_turn_deg', '其中在空中轉的', '°'],
  ['ball_speed', '球速', 'm/s'],
  ['ball_distance', '球滾的距離', 'm'],
  ['stand_up_s', '站起來所需時間', 's'],
];

export function skillMetrics(metrics: Record<string, number>): { title: string; value: string }[] {
  return METRICS.filter(([id]) => metrics[id] !== undefined).map(([id, title, unit]) => {
    const value = metrics[id]!;
    if (unit === 'share') return { title, value: formatPercent(value) };
    if (unit === '°') return { title, value: `${value.toFixed(0)}°` };
    return { title, value: `${value.toFixed(unit === 'cm' ? 1 : 2)} ${unit === 's' ? '秒' : unit === 'cm' ? '公分' : unit === 'm' ? '公尺' : unit}` };
  });
}

/** Whether a task is about walking, so that the robot takes walking commands. */
export const isWalking = (task: string) => task.split('-')[1] === 'Velocity';

export const pushName = (side: string, force: number) => `push_${side}_${force}`;

export function testTitle(name: string): string {
  const push = /^push_([a-z]+)_([\d.]+)$/.exec(name);
  const side = push && SIDES.find(([id]) => id === push[1])?.[1];
  return side ? `${side} ${push[2]} N` : (WALKS[name] ?? SKILL_TESTS[name] ?? name);
}

/** In the order of the list on the page. */
export function sortTests(names: string[]): string[] {
  const order = [...Object.keys(WALKS), ...Object.keys(SKILL_TESTS), ...SIDES.map(([side]) => `push_${side}`)];
  const place = (name: string) => order.indexOf(name.replace(/_[\d.]+$/, ''));
  return [...names].sort((a, b) => place(a) - place(b) || a.localeCompare(b, 'en', { numeric: true }));
}
