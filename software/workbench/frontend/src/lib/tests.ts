import type { Score } from '../api/client';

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

export const pushName = (side: string, force: number) => `push_${side}_${force}`;

export function testTitle(name: string): string {
  const push = /^push_([a-z]+)_([\d.]+)$/.exec(name);
  const side = push && SIDES.find(([id]) => id === push[1])?.[1];
  return side ? `${side} ${push[2]} N` : (WALKS[name] ?? name);
}

/** In the order of the list on the page. */
export function sortTests(names: string[]): string[] {
  const order = [...Object.keys(WALKS), ...SIDES.map(([side]) => `push_${side}`)];
  const place = (name: string) => order.indexOf(name.replace(/_[\d.]+$/, ''));
  return [...names].sort((a, b) => place(a) - place(b) || a.localeCompare(b, 'en', { numeric: true }));
}
