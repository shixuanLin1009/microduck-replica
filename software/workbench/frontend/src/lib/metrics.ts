/** Metric names differ between the two engines; these pairs mean the same thing. */
const ALIASES: Record<string, string> = {
  'Train/mean_reward': 'Training/mean_reward',
  'Train/mean_episode_length': 'Training/mean_episode_length',
  'Policy/mean_std': 'Model/mean_policy_std',
  'Loss/learning_rate': 'Optimizer/learning_rate',
  'Perf/total_fps': 'Performance/steps_per_second',
  'Perf/collection_time': 'Performance/collection_time',
  'Perf/learning_time': 'Performance/learning_time',
  'Metrics/twist/error_vel_xy': 'Metrics/base_velocity/error_vel_xy',
  'Metrics/twist/error_vel_yaw': 'Metrics/base_velocity/error_vel_yaw',
};

export const canonicalTag = (tag: string) => ALIASES[tag] ?? tag;

const TITLES: Record<string, string> = {
  'Training/mean_reward': '平均總獎勵',
  'Training/mean_episode_length': '平均回合長度（步）',
  'Metrics/success_rate': '成功率',
  'Metrics/base_velocity/error_vel_xy': '前後左右速度誤差',
  'Metrics/base_velocity/error_vel_yaw': '轉向速度誤差',
  'Episode_Termination/fell_over': '跌倒比例',
  'Model/mean_policy_std': '策略標準差',
  'Optimizer/learning_rate': '學習率',
  'Performance/steps_per_second': '每秒步數',
};

export const metricTitle = (tag: string) => TITLES[tag] ?? tag.replace(/^[^/]+\//, '');

const KEY_TAGS = [
  'Training/mean_reward',
  'Training/mean_episode_length',
  'Metrics/base_velocity/error_vel_xy',
  'Metrics/base_velocity/error_vel_yaw',
  'Episode_Termination/fell_over',
  'Metrics/success_rate',
];

export interface MetricGroup {
  id: string;
  label: string;
  tags: string[];
}

/** Sort canonical tags into the tabs shown above the charts. */
export function groupTags(tags: string[]): MetricGroup[] {
  const all = [...new Set(tags.map(canonicalTag))].filter((tag) => !tag.endsWith('/time'));
  const starts = (...prefixes: string[]) =>
    all.filter((tag) => !KEY_TAGS.includes(tag) && prefixes.some((p) => tag.startsWith(p)));
  const groups = [
    { id: 'key', label: '重點', tags: KEY_TAGS.filter((tag) => all.includes(tag)) },
    { id: 'reward', label: '各項獎勵', tags: starts('Episode_Reward/') },
    { id: 'behaviour', label: '動作與結束原因', tags: starts('Metrics/', 'Episode_') },
    { id: 'learning', label: '學習', tags: starts('Loss/', 'Optimizer/', 'Model/', 'Curriculum/') },
    { id: 'speed', label: '速度', tags: starts('Performance/') },
  ];
  // "Episode_" also matches the reward tags, which have their own tab.
  groups[2]!.tags = groups[2]!.tags.filter((tag) => !groups[1]!.tags.includes(tag));
  const used = new Set(groups.flatMap((group) => group.tags));
  groups.push({ id: 'other', label: '其他', tags: all.filter((tag) => !used.has(tag)) });
  return groups.filter((group) => group.tags.length > 0);
}

/** Exponential moving average that skips gaps. `amount` runs from 0 (off) to just below 1. */
export function smooth(values: (number | null)[], amount: number): (number | null)[] {
  if (amount <= 0) return values;
  let average = 0;
  let weight = 0;
  return values.map((value) => {
    if (value === null) return null;
    average = average * amount + value * (1 - amount);
    weight = weight * amount + (1 - amount);
    return average / weight;
  });
}

export const formatPercent = (share: number) => `${Math.round(share * 100)}%`;

export function formatNumber(value: number | null | undefined): string {
  if (value === null || value === undefined) return '–';
  const size = Math.abs(value);
  if (size !== 0 && size < 0.001) return value.toExponential(2);
  return value.toLocaleString('en-US', { maximumFractionDigits: size >= 100 ? 1 : 4 });
}
