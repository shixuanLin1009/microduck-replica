import type { Schemas } from '../api/client';
import { formatNumber } from './metrics';

export type Recipe = Schemas['Recipe'];
export type Term = Schemas['Term'];
export type Reward = Schemas['RewardTermInfo'];
export type CodeRef = Schemas['CodeRef'];

/** What each known term is for: its usual academic name in Chinese and in English
 * (to look it up in papers), and what it means in plain words. Both engines use mostly the same names. */
const MEANINGS: Record<string, [title: string, english: string, plain: string]> = {
  track_lin_vel: ['線速度追蹤', 'Linear velocity tracking', '跟上前後左右速度。實際移動速度越接近指令，獎勵越高。'],
  track_ang_vel: ['角速度追蹤', 'Angular velocity tracking', '跟上轉向速度。實際轉向速度越接近指令，獎勵越高。'],
  upright: ['軀幹直立', 'Upright orientation', '身體保持直立。軀幹越不傾斜，獎勵越高。'],
  pose: ['姿態正則化', 'Posture regularization', '姿勢接近預設站姿。腿部關節離預設角度越近，獎勵越高；每個關節允許的偏差不同。'],
  air_time: ['足部騰空時間', 'Feet air time', '腳有確實抬離地面。每一步騰空的時間落在設定範圍內才給獎勵，用來鼓勵走路而不是拖著腳。'],
  head_pose_tracking: ['頭部姿態追蹤', 'Head pose tracking', '頭部跟上指令。頭和脖子的角度越接近指令，獎勵越高。'],
  body_pose_tracking: ['軀幹姿態追蹤', 'Body pose tracking', '身體姿勢跟上指令。身體高度和傾斜越接近指令，獎勵越高。'],
  body_ang_vel: ['軀幹角速度', 'Body angular velocity penalty', '身體晃動。軀幹前後、左右搖晃得越快，懲罰越大。'],
  angular_momentum: ['全身角動量', 'Whole-body angular momentum penalty', '整機角動量。全身甩動得越大，懲罰越大。'],
  dof_pos_limits: ['關節位置極限', 'Joint position limits', '關節太接近極限。關節超出安全範圍時給予懲罰。'],
  action_rate_l2: ['動作變化率（L2）', 'Action rate penalty (L2)', '動作變化太快。相鄰兩次動作差越多懲罰越大，讓動作平順、保護舵機。'],
  foot_clearance: ['擺動足離地高度', 'Foot clearance', '擺動時腳的高度不對。腳在移動時離目標高度越遠，懲罰越大。'],
  foot_swing_height: ['擺動足最大高度', 'Foot swing height', '抬腳最高點不對。每一步的最高點離目標高度越遠，懲罰越大。'],
  foot_slip: ['足部滑移', 'Foot slip', '腳在地上打滑。腳踩在地上卻還在移動時給予懲罰。'],
  self_collisions: ['自碰撞', 'Self-collision', '身體互相碰撞。自己的零件撞在一起時給予懲罰。'],
  head_pose_bias: ['頭部姿態平均偏差', 'Mean head pose error', '頭部長時間偏掉。頭部角度的平均誤差越大懲罰越大，避免一直垂頭。'],
  hip_yaw_twist: ['髖關節偏航扭轉', 'Hip yaw twist', '兩腿往同一邊扭。兩側髖關節同方向扭轉時給予懲罰。'],
  time_out: ['回合時限', 'Episode timeout', '時間到。回合正常結束，不算失敗。'],
  fell_over: ['跌倒', 'Fall termination', '跌倒。身體傾斜超過角度限制就結束回合。'],
  nan_state: ['數值發散', 'Numerical divergence', '模擬數值壞掉。模擬算出無效數字時結束回合。'],
  out_of_terrain_bounds: ['超出地形邊界', 'Out of terrain bounds', '走出地形範圍。走到地圖外就結束回合。'],
  base_velocity: ['速度指令', 'Velocity command', '走路速度指令。隨機給前後、左右、轉向速度，要機器人照著走。'],
  twist: ['速度指令', 'Velocity command', '走路速度指令。隨機給前後、左右、轉向速度，要機器人照著走。'],
  head_pose: ['頭部姿態指令', 'Head pose command', '頭部角度指令。隨機給頭和脖子的目標角度。'],
  body_pose: ['軀幹姿態指令', 'Body pose command', '身體姿勢指令。隨機給身體高度和傾斜的目標。'],
  joint_pos: ['關節位置', 'Joint position', '關節角度。每個關節現在轉到哪裡，或策略要它轉到哪裡。'],
  joint_vel: ['關節速度', 'Joint velocity', '關節速度。每個關節現在轉得多快。'],
  imu: ['IMU（角速度與重力投影）', 'IMU: angular velocity, projected gravity', 'IMU 感測器。告訴機器人自己轉得多快、哪邊是下面。'],
  base_lin_vel: ['基座線速度', 'Base linear velocity', '身體移動速度。身體現在往哪裡走、走多快。'],
  base_ang_vel: ['基座角速度', 'Base angular velocity', '身體轉動速度。身體現在往哪邊轉、轉多快。'],
  projected_gravity: ['重力投影向量', 'Projected gravity', '重力方向。用來判斷身體有沒有傾斜。'],
  actions: ['前一步動作', 'Previous action', '上一次的動作。知道自己剛才做了什麼，動作才能連貫。'],
  velocity_commands: ['速度指令', 'Velocity command', '走路速度指令。現在被要求走多快、往哪裡走。'],
  command: ['速度指令', 'Velocity command', '走路速度指令。現在被要求走多快、往哪裡走。'],
  head_pose_commands: ['頭部姿態指令', 'Head pose command', '頭部角度指令。現在被要求把頭擺到什麼角度。'],
  head_command: ['頭部姿態指令', 'Head pose command', '頭部角度指令。現在被要求把頭擺到什麼角度。'],
  body_pose_commands: ['軀幹姿態指令', 'Body pose command', '身體姿勢指令。現在被要求的身體高度和傾斜。'],
  body_command: ['軀幹姿態指令', 'Body pose command', '身體姿勢指令。現在被要求的身體高度和傾斜。'],
  foot_height: ['足部高度', 'Foot height', '腳的高度。腳現在離地多高。'],
  foot_air_time: ['足部騰空時間', 'Feet air time', '腳騰空的時間。腳離地多久了。'],
  foot_contact: ['足部接觸狀態', 'Foot contact state', '腳有沒有踩地。'],
  foot_contact_forces: ['足部接觸力', 'Foot contact forces', '腳底受力。地面推腳的力有多大。'],
  action_rate_weight: ['動作變化率權重排程', 'Action rate weight schedule', '逐步加重「動作變化太快」的懲罰。先學會走，再要求動作平順。'],
  head_pose_bias_weight: ['頭部姿態平均偏差權重排程', 'Mean head pose error weight schedule', '逐步加重「頭部長時間偏掉」的懲罰。'],
  standing_envs: ['靜止環境比例排程', 'Standing environment ratio schedule', '逐步增加站著不動的比例。先練走路，再多練站穩。'],
  head_pose_range: ['頭部姿態指令範圍排程', 'Head pose command range schedule', '逐步放大頭部指令範圍。從小角度開始練，再越來越大。'],
  body_pose_range: ['軀幹姿態指令範圍排程', 'Body pose command range schedule', '逐步放大身體指令範圍。從小動作開始練，再越來越大。'],
  com_range: ['軀幹質心偏移範圍排程', 'Trunk CoM offset range schedule', '逐步放大軀幹重心誤差。先在接近理想的機器人上學，再適應偏差。'],
  head_com_range: ['頭部質心偏移範圍排程', 'Head CoM offset range schedule', '逐步放大頭部重心誤差。先在接近理想的機器人上學，再適應偏差。'],
  terrain_levels: ['地形難度等級', 'Terrain curriculum level', '地形難度。走得好就換到更難的地形。'],
  foot_friction: ['足部摩擦係數', 'Foot friction coefficient', '腳底摩擦力。有的地面滑，有的不滑，都要能走。'],
  encoder_bias: ['編碼器偏差', 'Encoder bias', '關節角度感測誤差。假裝感測到的角度有一點偏。'],
  mass_inertia: ['質量與轉動慣量', 'Mass and inertia', '整機重量。每隻機器人的重量都稍微不同。'],
  randomize_mass_inertia: ['質量與轉動慣量', 'Mass and inertia', '整機重量。每隻機器人的重量都稍微不同。'],
  base_com: ['軀幹質心', 'Trunk center of mass', '軀幹重心。每隻機器人的重心位置都稍微偏一點。'],
  randomize_com: ['軀幹質心', 'Trunk center of mass', '軀幹重心。每隻機器人的重心位置都稍微偏一點。'],
  randomize_head_com: ['頭部質心', 'Head center of mass', '頭部重心。每隻機器人頭部的重心都稍微偏一點。'],
  randomize_joint_friction: ['關節摩擦', 'Joint friction', '關節摩擦。有的舵機比較緊，有的比較鬆，都要能走。'],
  randomize_armature: ['馬達等效慣量（armature）', 'Rotor armature (reflected inertia)', '關節轉動慣量。舵機內部轉動零件的慣性，每隻稍微不同。'],
  reset_base: ['基座初始狀態', 'Initial base state', '重新開始時的位置和方向。每回合從不同的位置和方向出發。'],
  reset_robot_joints: ['關節初始狀態', 'Initial joint state', '重新開始時的關節角度。每回合從稍微不同的姿勢出發。'],
  push_robot: ['速度擾動（隨機推動）', 'Velocity perturbation (random push)', '不時突然改變機器人的速度，像被推了一下，讓它學會站穩。'],
};
const SAME: Record<string, string> = {
  track_linear_velocity: 'track_lin_vel',
  track_angular_velocity: 'track_ang_vel',
};

const known = (name: string) => MEANINGS[SAME[name] ?? name];

export const termTitle = (name: string) => known(name)?.[0] ?? name;

/** The name used in papers, if we know the term. */
export const termEnglish = (name: string) => known(name)?.[1];

/** Our own explanation in plain words, or the first paragraph of the function's own description. */
export function termMeaning(term: Pick<Term, 'name' | 'code'>): string {
  const plain = known(term.name)?.[2];
  if (plain) return plain;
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
