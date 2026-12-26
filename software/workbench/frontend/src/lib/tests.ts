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

/** What a recording of another skill shows. Ways to start have a title from the task package. */
const SKILL_TESTS: Record<string, string> = {
  success: '成功的一隻',
  failure: '失敗的一隻',
  face_down: '從趴著開始',
  face_up: '從仰躺開始',
  on_side: '從側躺開始',
  sitting: '從坐著開始',
};

/** The numbers of a skill, in the order of the page. Shares are of the robots, the rest medians. */
const METRICS: [string, string, string][] = [
  ['flew', '雙腳離地', '%'],
  ['full_turn', '轉滿一圈', '%'],
  ['turned_again', '又多轉了一圈', '%'],
  ['hit', '踢到球', '%'],
  ['landed', '落地後站穩', '%'],
  ['standing', '最後站著', '%'],
  ['standing_face_down', '從趴著站起來', '%'],
  ['standing_face_up', '從仰躺站起來', '%'],
  ['standing_on_side', '從側躺站起來', '%'],
  ['standing_sitting', '從坐著站起來', '%'],
  ['fell', '跌倒', '%'],
  ['height_cm', '離地高度', '公分'],
  ['flight_s', '離地時間', '秒'],
  ['turn_deg', '轉動角度', '°'],
  ['air_turn_deg', '其中在空中轉的', '°'],
  ['ball_speed', '球速', 'm/s'],
  ['ball_distance', '球滾的距離', '公尺'],
  ['stand_up_s', '站起來所需時間', '秒'],
];

type Skill = Pick<NonNullable<ScoreResult['skill']>, 'metrics' | 'titles'>;

/** The numbers to show. The task package names its own; the others and older results are named here. */
export function skillMetrics({ metrics, titles }: Skill): { title: string; value: string }[] {
  const named = Object.keys(metrics).filter((id) => titles[id]);
  const rest = METRICS.filter(([id]) => id in metrics && !titles[id]);
  return [
    ...named.map((id) => ({ title: titles[id]![0]!, value: withUnit(metrics[id]!, titles[id]![1]!) })),
    ...rest.map(([id, title, unit]) => ({ title, value: withUnit(metrics[id]!, unit) })),
  ];
}

function withUnit(value: number | null, unit: string): string {
  if (value === null) return '–';
  if (unit === '%') return formatPercent(value);
  if (unit === '°') return `${value.toFixed(Math.abs(value) < 20 ? 1 : 0)}°`;
  return `${value.toFixed(Math.abs(value) < 2 ? 2 : 1)} ${unit}`;
}

/** Whether a task is about walking, so that the robot takes walking commands. */
export const isWalking = (task: string) => task.split('-')[1] === 'Velocity';

export const pushName = (side: string, force: number) => `push_${side}_${force}`;

export function testTitle(name: string, starts: Record<string, string> = {}): string {
  const push = /^push_([a-z]+)_([\d.]+)$/.exec(name);
  const side = push && SIDES.find(([id]) => id === push[1])?.[1];
  return side ? `${side} ${push[2]} N` : (starts[name] ?? WALKS[name] ?? SKILL_TESTS[name] ?? name);
}

/** In the order of the list on the page. */
export function sortTests(names: string[]): string[] {
  const order = [...Object.keys(WALKS), ...Object.keys(SKILL_TESTS), ...SIDES.map(([side]) => `push_${side}`)];
  const place = (name: string) => order.indexOf(name.replace(/_[\d.]+$/, ''));
  return [...names].sort((a, b) => place(a) - place(b) || a.localeCompare(b, 'en', { numeric: true }));
}
