import type { Schemas } from '../api/client';
import { formatNumber } from './metrics';

export type Recipe = Schemas['Recipe'];
export type Term = Schemas['Term'];
export type Reward = Schemas['RewardTermInfo'];
export type CodeRef = Schemas['CodeRef'];

/** What each known term is for. Both engines use mostly the same names. */
const MEANINGS: Record<string, [title: string, meaning: string]> = {
  track_lin_vel: ['跟上前後左右速度', '實際移動速度越接近指令，分數越高。'],
  track_ang_vel: ['跟上轉向速度', '實際轉向速度越接近指令，分數越高。'],
  upright: ['身體保持直立', '軀幹越不傾斜，分數越高。'],
  pose: ['姿勢接近預設站姿', '腿部關節離預設角度越近，分數越高；每個關節允許的偏差不同。'],
  air_time: ['腳有確實抬離地面', '每一步騰空的時間落在設定範圍內才加分，用來鼓勵走路而不是拖著腳。'],
  head_pose_tracking: ['頭部跟上指令', '頭和脖子的角度越接近指令，分數越高。'],
  body_pose_tracking: ['身體姿勢跟上指令', '身體高度和傾斜越接近指令，分數越高。'],
  body_ang_vel: ['身體晃動', '軀幹前後、左右搖晃得越快，扣越多。'],
  angular_momentum: ['整機角動量', '全身甩動得越大，扣越多。'],
  dof_pos_limits: ['關節太接近極限', '關節超出安全範圍時扣分。'],
  action_rate_l2: ['動作變化太快', '相鄰兩次動作差越多扣越多，讓動作平順、保護舵機。'],
  foot_clearance: ['擺動時腳的高度不對', '腳在移動時離目標高度越遠，扣越多。'],
  foot_swing_height: ['抬腳最高點不對', '每一步的最高點離目標高度越遠，扣越多。'],
  foot_slip: ['腳在地上打滑', '腳踩在地上卻還在移動時扣分。'],
  self_collisions: ['身體互相碰撞', '自己的零件撞在一起時扣分。'],
  head_pose_bias: ['頭部長時間偏掉', '頭部角度的平均誤差越大扣越多，避免一直垂頭。'],
  hip_yaw_twist: ['兩腿往同一邊扭', '兩側髖關節同方向扭轉時扣分。'],
  time_out: ['時間到', '回合正常結束，不算失敗。'],
  fell_over: ['跌倒', '身體傾斜超過角度限制就結束回合。'],
  nan_state: ['模擬數值壞掉', '模擬算出無效數字時結束回合。'],
  out_of_terrain_bounds: ['走出地形範圍', '走到地圖外就結束回合。'],
  base_velocity: ['走路速度指令', '隨機給前後、左右、轉向速度，要機器人照著走。'],
  twist: ['走路速度指令', '隨機給前後、左右、轉向速度，要機器人照著走。'],
  head_pose: ['頭部角度指令', '隨機給頭和脖子的目標角度。'],
  body_pose: ['身體姿勢指令', '隨機給身體高度和傾斜的目標。'],
  joint_pos: ['關節角度', ''],
  joint_vel: ['關節速度', ''],
  imu: ['IMU（轉動速度與重力方向）', ''],
  base_lin_vel: ['身體移動速度', ''],
  base_ang_vel: ['身體轉動速度', ''],
  projected_gravity: ['重力方向', ''],
  actions: ['上一次的動作', ''],
  velocity_commands: ['走路速度指令', ''],
  command: ['走路速度指令', ''],
  head_pose_commands: ['頭部角度指令', ''],
  head_command: ['頭部角度指令', ''],
  body_pose_commands: ['身體姿勢指令', ''],
  body_command: ['身體姿勢指令', ''],
  foot_height: ['腳的高度', ''],
  foot_air_time: ['腳騰空的時間', ''],
  foot_contact: ['腳有沒有踩地', ''],
  foot_contact_forces: ['腳底受力', ''],
  action_rate_weight: ['逐步加重「動作變化太快」', ''],
  head_pose_bias_weight: ['逐步加重「頭部長時間偏掉」', ''],
  standing_envs: ['逐步增加站著不動的比例', ''],
  head_pose_range: ['逐步放大頭部指令範圍', ''],
  body_pose_range: ['逐步放大身體指令範圍', ''],
  com_range: ['逐步放大軀幹重心誤差', ''],
  head_com_range: ['逐步放大頭部重心誤差', ''],
  terrain_levels: ['地形難度', ''],
  foot_friction: ['腳底摩擦力', ''],
  encoder_bias: ['關節角度感測誤差', ''],
  mass_inertia: ['整機重量', ''],
  randomize_mass_inertia: ['整機重量', ''],
  base_com: ['軀幹重心', ''],
  randomize_com: ['軀幹重心', ''],
  randomize_head_com: ['頭部重心', ''],
  randomize_joint_friction: ['關節摩擦', ''],
  randomize_armature: ['關節轉動慣量', ''],
  reset_base: ['重新開始時的位置和方向', ''],
  reset_robot_joints: ['重新開始時的關節角度', ''],
  push_robot: ['隨機推機器人', ''],
};
const SAME: Record<string, string> = {
  track_linear_velocity: 'track_lin_vel',
  track_angular_velocity: 'track_ang_vel',
};

export const termTitle = (name: string) => MEANINGS[SAME[name] ?? name]?.[0] ?? name;

/** Our own explanation, or the first paragraph of the function's own description. */
export function termMeaning(term: Pick<Term, 'name' | 'code'>): string {
  const known = MEANINGS[SAME[term.name] ?? term.name]?.[1];
  if (known) return known;
  const doc = term.code?.text.match(/"""([\s\S]*?)(?:"""|\n\s*\n)/)?.[1];
  return doc ? doc.replace(/\s+/g, ' ').trim() : '';
}

export function formatValue(value: unknown): string {
  if (typeof value === 'number') return formatNumber(value);
  if (typeof value === 'boolean') return value ? '是' : '否';
  if (value === null || value === undefined) return '–';
  if (Array.isArray(value)) return `[${value.map(formatValue).join(', ')}]`;
  if (typeof value === 'object') {
    return Object.entries(value)
      .map(([key, item]) => `${key}: ${formatValue(item)}`)
      .join('、');
  }
  return String(value);
}

/** The statement that decides the weight, or else the last one that touches the term. */
export const mainSetting = (term: Term) =>
  term.settings.find((setting) => setting.sets_weight) ?? term.settings[0];

/** The curriculum term that changes a reward's weight during training. */
export const schedulerOf = (recipe: Recipe, reward: string) =>
  recipe.sections
    .find((section) => section.id === 'curriculum')
    ?.terms.find(
      ({ params }) =>
        params.address === `rewards.${reward}.weight` || params.reward_name === reward,
    );

export type Measure = 'weight' | 'contribution';

/** Points the term gives (positive) or takes away (negative). */
export function points(term: Reward, measure: Measure): number {
  if (measure === 'contribution') return term.contribution ?? 0;
  const last = term.stages?.at(-1)?.value;
  const weight = typeof last === 'number' ? last : term.weight;
  return term.negative_function ? -weight : weight;
}

export function rewardGroups(rewards: Reward[], measure: Measure) {
  const bySize = [...rewards].sort(
    (a, b) => Math.abs(points(b, measure)) - Math.abs(points(a, measure)),
  );
  return (['reward', 'penalty', 'off'] as const)
    .map((kind) => ({ kind, terms: bySize.filter((term) => term.kind === kind) }))
    .filter((group) => group.terms.length > 0);
}
