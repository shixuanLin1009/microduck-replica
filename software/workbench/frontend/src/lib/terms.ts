import type { Schemas } from '../api/client';
import { formatNumber } from './metrics';

export type Recipe = Schemas['Recipe'];
export type Term = Schemas['Term'];
export type Reward = Schemas['RewardTermInfo'];
export type CodeRef = Schemas['CodeRef'];

/** What each known term is for: its usual academic name and a plain explanation. Both engines use mostly the same names. */
const MEANINGS: Record<string, [title: string, meaning: string]> = {
  track_lin_vel: ['線速度追蹤', '實際移動速度越接近指令，獎勵越高。'],
  track_ang_vel: ['角速度追蹤', '實際轉向速度越接近指令，獎勵越高。'],
  upright: ['軀幹直立', '軀幹越不傾斜，獎勵越高。'],
  pose: ['姿態正則化', '腿部關節離預設角度越近，獎勵越高；每個關節允許的偏差不同。'],
  air_time: ['足部騰空時間', '每一步騰空的時間落在設定範圍內才給獎勵，用來鼓勵走路而不是拖著腳。'],
  head_pose_tracking: ['頭部姿態追蹤', '頭和脖子的角度越接近指令，獎勵越高。'],
  body_pose_tracking: ['軀幹姿態追蹤', '身體高度和傾斜越接近指令，獎勵越高。'],
  body_ang_vel: ['軀幹角速度', '軀幹前後、左右搖晃得越快，懲罰越大。'],
  angular_momentum: ['全身角動量', '全身甩動得越大，懲罰越大。'],
  dof_pos_limits: ['關節位置極限', '關節超出安全範圍時給予懲罰。'],
  action_rate_l2: ['動作變化率（L2）', '相鄰兩次動作差越多懲罰越大，讓動作平順、保護舵機。'],
  foot_clearance: ['擺動足離地高度', '腳在移動時離目標高度越遠，懲罰越大。'],
  foot_swing_height: ['擺動足最大高度', '每一步的最高點離目標高度越遠，懲罰越大。'],
  foot_slip: ['足部滑移', '腳踩在地上卻還在移動時給予懲罰。'],
  self_collisions: ['自碰撞', '自己的零件撞在一起時給予懲罰。'],
  head_pose_bias: ['頭部姿態平均偏差', '頭部角度的平均誤差越大懲罰越大，避免一直垂頭。'],
  hip_yaw_twist: ['髖關節偏航扭轉', '兩側髖關節同方向扭轉時給予懲罰。'],
  time_out: ['回合時限', '回合正常結束，不算失敗。'],
  fell_over: ['跌倒', '身體傾斜超過角度限制就結束回合。'],
  nan_state: ['數值發散', '模擬算出無效數字時結束回合。'],
  out_of_terrain_bounds: ['超出地形邊界', '走到地圖外就結束回合。'],
  base_velocity: ['速度指令', '隨機給前後、左右、轉向速度，要機器人照著走。'],
  twist: ['速度指令', '隨機給前後、左右、轉向速度，要機器人照著走。'],
  head_pose: ['頭部姿態指令', '隨機給頭和脖子的目標角度。'],
  body_pose: ['軀幹姿態指令', '隨機給身體高度和傾斜的目標。'],
  joint_pos: ['關節位置', ''],
  joint_vel: ['關節速度', ''],
  imu: ['IMU（角速度與重力投影）', ''],
  base_lin_vel: ['基座線速度', ''],
  base_ang_vel: ['基座角速度', ''],
  projected_gravity: ['重力投影向量', ''],
  actions: ['前一步動作', ''],
  velocity_commands: ['速度指令', ''],
  command: ['速度指令', ''],
  head_pose_commands: ['頭部姿態指令', ''],
  head_command: ['頭部姿態指令', ''],
  body_pose_commands: ['軀幹姿態指令', ''],
  body_command: ['軀幹姿態指令', ''],
  foot_height: ['足部高度', ''],
  foot_air_time: ['足部騰空時間', ''],
  foot_contact: ['足部接觸狀態', ''],
  foot_contact_forces: ['足部接觸力', ''],
  action_rate_weight: ['動作變化率權重排程', ''],
  head_pose_bias_weight: ['頭部姿態平均偏差權重排程', ''],
  standing_envs: ['靜止環境比例排程', ''],
  head_pose_range: ['頭部姿態指令範圍排程', ''],
  body_pose_range: ['軀幹姿態指令範圍排程', ''],
  com_range: ['軀幹質心偏移範圍排程', ''],
  head_com_range: ['頭部質心偏移範圍排程', ''],
  terrain_levels: ['地形難度等級', ''],
  foot_friction: ['足部摩擦係數', ''],
  encoder_bias: ['編碼器偏差', ''],
  mass_inertia: ['質量與轉動慣量', ''],
  randomize_mass_inertia: ['質量與轉動慣量', ''],
  base_com: ['軀幹質心', ''],
  randomize_com: ['軀幹質心', ''],
  randomize_head_com: ['頭部質心', ''],
  randomize_joint_friction: ['關節摩擦', ''],
  randomize_armature: ['馬達等效慣量（armature）', ''],
  reset_base: ['基座初始狀態', ''],
  reset_robot_joints: ['關節初始狀態', ''],
  push_robot: ['速度擾動（隨機推動）', ''],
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

/** Reward the term gives (positive) or takes away (negative). */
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
