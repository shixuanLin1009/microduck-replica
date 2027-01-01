import type { Schemas } from '../api/client';
import { type Joint, ROBOT_JOINTS } from './anatomy';
import { formatNumber } from './metrics';
import { formatValue, termEnglish, termMeaning, termTitle } from './terms';

export type Environment = Schemas['Environment'];
export type Setting = Schemas['Setting'];
export type Motor = Schemas['Motor'];
export type GroupId = Schemas['SettingGroup']['id'];

export const GROUPS: Record<GroupId, [title: string, note: string]> = {
  motor: ['馬達（Actuator）', '舵機怎麼把角度誤差變成扭矩。數值都是減速後、在舵機輸出軸上的值，已經包含 1:320 減速器，不要再乘一次。'],
  joint_friction: ['關節與減速器摩擦（Friction）', 'BAM 模型用這些係數，在每個物理步算出每顆舵機的摩擦。'],
  supply: ['供電與指令延遲（Supply and latency）', '電池電壓決定舵機的力量和速度；延遲是指令送到舵機前的等待。'],
  sensors: ['感測器誤差（Sensor noise and latency）', '策略看到的觀測會加上這些誤差，和真實的 IMU、編碼器一樣不完美。'],
  body: ['機器人本體（Rigid bodies）', '重量、重心、關節範圍和站姿。'],
  contact: ['接觸與地面摩擦（Contact）', '腳踩到地面時的滑動和軟硬。'],
  terrain: ['地形（Terrain）', '機器人走在什麼地面上。'],
  disturbance: ['外力擾動與初始狀態（Perturbation and reset）', '訓練中的突然推動，以及每回合開始時的位置。'],
  physics: ['物理引擎（Physics solver）', '模擬本身的計算方式。影響準確度和速度，不是機器人的特性。'],
};

/** Name, name in papers, what it means, and the unit. */
const NAMES: Record<string, [title: string, english: string, plain: string, unit?: string]> = {
  kp_fw: ['韌體位置增益 P', 'Firmware proportional gain', '角度差多少時出多少力。越大越硬，也越容易抖。要和實機舵機的 P 值一樣。'],
  error_gain: ['誤差對占空比係數', 'Error-to-duty gain', '角度誤差 × P × 這個數 = 占空比。由舵機韌體決定。', '1/rad'],
  max_pwm: ['最大占空比', 'Maximum duty cycle', '舵機最多用電池電壓的幾成。'],
  max_current: ['電流上限', 'Current limit', '超過就限制輸出。0 代表不限制。', 'A'],
  kt: ['扭矩常數 Kt', 'Torque constant', '每安培電流產生的扭矩，也決定轉動時的反電動勢。', 'N·m/A'],
  resistance: ['繞組電阻 R', 'Winding resistance', '電阻越小，同樣電壓的電流和扭矩越大。', 'Ω'],
  armature: ['馬達等效慣量（armature）', 'Reflected rotor inertia', '馬達轉子經過減速器放大後的慣量。越大，關節越不容易突然加速。', 'kg·m²'],
  friction_base: ['庫侖摩擦', 'Coulomb friction', '只要在轉就有的固定阻力。', 'N·m'],
  friction_stribeck: ['Stribeck 附加摩擦', 'Stribeck friction', '快要停下來時多出來的阻力，所以剛起步比較費力。', 'N·m'],
  dtheta_stribeck: ['Stribeck 速度', 'Stribeck velocity', '轉速高過這個值後，附加摩擦就明顯變小。', 'rad/s'],
  alpha: ['Stribeck 指數', 'Stribeck exponent', '附加摩擦隨轉速下降得多急。'],
  friction_viscous: ['黏滯摩擦', 'Viscous friction', '轉得越快阻力越大的部分。', 'N·m·s/rad'],
  load_friction_motor: ['負載摩擦（馬達側）', 'Load-dependent friction, motor side', '馬達出力越大，齒輪摩擦也越大。'],
  load_friction_external: ['負載摩擦（外力側）', 'Load-dependent friction, external side', '外面壓在關節上的力越大，齒輪摩擦也越大。'],
  load_friction_motor_stribeck: ['低速負載摩擦（馬達側）', 'Stribeck load friction, motor side', '快停下來時，隨馬達出力增加的額外摩擦。'],
  load_friction_external_stribeck: ['低速負載摩擦（外力側）', 'Stribeck load friction, external side', '快停下來時，隨外力增加的額外摩擦。'],
  load_friction_motor_quad: ['二次負載摩擦（馬達側）', 'Quadratic load friction, motor side', '出力很大時，摩擦增加得更快的部分。', '1/(N·m)'],
  load_friction_external_quad: ['二次負載摩擦（外力側）', 'Quadratic load friction, external side', '外力很大時，摩擦增加得更快的部分。', '1/(N·m)'],
  vin: ['供電電壓', 'Supply voltage', '電池電壓。', 'V'],
  vin_range: ['電池電壓範圍', 'Supply voltage range', '每隻機器人抽一個電壓，模擬滿電到快沒電。訓練中不會慢慢掉電。', 'V'],
  vin_drop_gain_range: ['負載壓降係數', 'Voltage sag gain', '所有舵機一起出力時電壓掉多少：係數 × 扭矩總和。每隻機器人抽一個值。', 'V/(N·m)'],
  vin_min: ['負載下最低電壓', 'Minimum supply voltage', '壓降再大，電壓也不會低於這個值。', 'V'],
  command_delay: ['指令延遲', 'Command latency', '策略送出目標角度後，舵機隔多久才開始動。在範圍內隨機抽。'],
  mass: ['整機質量', 'Total mass', '所有零件一起按比例縮放到這個重量。實機秤重後要改這裡。', 'kg'],
  self_collision: ['自碰撞', 'Self-collision', '身體零件會不會互相碰撞。'],
  soft_joint_pos_limit_factor: ['關節軟極限比例', 'Soft joint limit factor', '超過關節範圍的這個比例，就開始扣分。'],
  standing_pose: ['預設站姿', 'Default joint positions', '動作 0 對應的關節角度，也是每回合開始的姿勢。'],
  ground_friction: ['地面摩擦係數', 'Ground friction coefficient', '地面本身的摩擦。'],
  ground_restitution: ['地面恢復係數', 'Coefficient of restitution', '0 代表碰到地面不會彈起來。'],
  contact_stiffness: ['接觸剛性', 'Contact stiffness', '接觸面的硬度。越大，腳陷進地面越少。', 'N/m'],
  contact_damping: ['接觸阻尼', 'Contact damping', '接觸時吸收多少震動。', 'N·s/m'],
  contact_margin: ['接觸厚度', 'Contact margin', '碰撞外形額外加厚多少。', 'm'],
  contact_gap: ['接觸偵測距離', 'Contact gap', '還差多遠就開始計算接觸。', 'm'],
  collision_friction: ['碰撞面摩擦係數', 'Sliding friction', '腳底的摩擦。訓練時會被下面的隨機值取代。'],
  collision_condim: ['接觸維度', 'Contact dimensionality (condim)', '3 代表會計算滑動摩擦，1 代表只有支撐力、沒有摩擦。'],
  collision_solref: ['接觸剛性與阻尼（solref）', 'Constraint solver reference', 'MuJoCo 的接觸軟硬設定。'],
  collision_solimp: ['接觸阻抗（solimp）', 'Constraint solver impedance', 'MuJoCo 的接觸阻抗設定。'],
  terrain_type: ['地形種類', 'Terrain type', '平地，或由程式產生的起伏地形。'],
  proportion: ['出現比例', 'Proportion', '這種地形占全部的比例。'],
  step_height_range: ['階梯高度', 'Step height', '最簡單到最難的每階高度。', 'm'],
  grid_height_range: ['方塊高度', 'Grid height', '最簡單到最難的方塊高低差。', 'm'],
  slope_range: ['斜率', 'Slope', '最簡單到最難的坡度（高度 ÷ 距離）。'],
  noise_range: ['起伏高度', 'Height noise', '地面隨機起伏的高度。', 'm'],
  terrain_levels: ['難度級數', 'Terrain levels', '地形從易到難分成幾級。'],
  max_init_terrain_level: ['起始最高難度', 'Maximum initial level', '一開始最多從第幾級出發。'],
  timestep: ['物理步長', 'Physics timestep', '每次計算往前走多少時間。越小越準，也越慢。', 's'],
  decimation: ['控制間隔', 'Control decimation', '每幾個物理步，策略輸出一次動作。'],
  gravity: ['重力加速度', 'Gravity', '往下的重力。', 'm/s²'],
  substeps: ['子步數', 'Substeps', '每個物理步再切成幾份計算。'],
  integrator: ['積分器', 'Integrator', '從力算出速度和位置的方法。'],
  solver: ['約束求解器', 'Constraint solver', '計算接觸力和摩擦力的方法。'],
  iterations: ['求解迭代上限', 'Solver iterations', '接觸力最多反覆計算幾次。太少，腳會稍微滑動或陷入地面。'],
  ls_iterations: ['線搜尋迭代上限', 'Line-search iterations', '每次迭代裡找最佳步幅的次數。'],
  tolerance: ['收斂容許誤差', 'Solver tolerance', '誤差小於這個值就提早停止計算。'],
  cone: ['摩擦錐', 'Friction cone', 'pyramidal 是比較快的近似，elliptic 比較準。'],
  impratio: ['摩擦阻抗比', 'Friction impedance ratio', '越大，腳越不容易慢慢滑動。'],
  nconmax: ['接觸點上限', 'Maximum contacts', '每個環境最多同時計算幾個接觸點。'],
  njmax: ['約束數上限', 'Maximum constraints', '每個環境最多同時計算幾個約束。'],
};
const TERRAINS: Record<string, string> = {
  flat: '平地',
  pyramid_stairs: '階梯',
  pyramid_stairs_inv: '下凹階梯',
  random_grid: '高低方塊',
  pyramid_slope: '斜坡',
  random_rough: '隨機起伏',
};
const TERRAIN_TYPES: Record<string, string> = { plane: '平地', generator: '程式產生的起伏地形' };
/** Units of what the policy sees, by the observation. */
const SENSOR_UNITS: [RegExp, string][] = [
  [/joint_vel|ang_vel/, 'rad/s'],
  [/joint_pos/, 'rad'],
];
/** Units of what an event changes: the factor to the shown unit, and the unit. */
const EVENT_UNITS: [RegExp, number, string][] = [
  [/com$|_com_/, 1000, 'mm'],
  [/encoder_bias/, 1, 'rad'],
  [/push/, 1, 'm/s'],
];

export interface Described {
  title: string;
  english?: string;
  code: string;
  plain: string;
}

/** What a setting is called on the page. */
export function describe(setting: Pick<Setting, 'id' | 'term' | 'path'>): Described {
  const { id, term } = setting;
  const code = setting.path.replace(/^.*: /, '');
  if (id === 'event') {
    const name = term ?? id;
    return { title: termTitle(name), english: termEnglish(name), code: name, plain: termMeaning({ name, code: null }) };
  }
  if (id === 'event_interval') {
    return { title: `${termTitle(term!)}的間隔`, english: 'Interval', code, plain: '每隔多久發生一次，在範圍內隨機抽。' };
  }
  if (id === 'noise') {
    return { title: `${termTitle(term!)}雜訊`, english: 'Observation noise', code, plain: '每次讀取都加上範圍內的隨機誤差。' };
  }
  if (id === 'sensor_delay') {
    return { title: `${termTitle(term!)}延遲`, english: 'Observation latency', code, plain: '策略看到的是多久以前的讀數。' };
  }
  if (id === 'misalignment') {
    return { title: `${termTitle(term!)}安裝角度誤差`, english: 'Sensor misalignment', code, plain: 'IMU 裝歪的最大角度，每隻機器人的方向和角度都不同。' };
  }
  const [title, english, plain] = NAMES[id] ?? [id, undefined, ''];
  return { title: setting.term ? `${TERRAINS[setting.term] ?? setting.term}：${title}` : title, english, code, plain };
}

const isRange = (value: unknown): value is [number, number] =>
  Array.isArray(value) && value.length === 2 && value.every((item) => typeof item === 'number');

export function formatRange(value: unknown, scale = 1, unit = ''): string {
  const after = unit && ` ${unit}`;
  // Rounding hides what the conversion of a unit adds, such as 0.003 * 1000 = 3.0000000000000004.
  const number = (item: number) => formatNumber(Number((item * scale).toPrecision(9)));
  if (typeof value === 'number') return `${number(value)}${after}`;
  if (isRange(value)) {
    const [low, high] = value;
    if (low === high) return `${number(low)}${after}`;
    if (low === -high) return `±${number(high)}${after}`;
    return `${number(low)} 到 ${number(high)}${after}`;
  }
  if (value && typeof value === 'object' && !Array.isArray(value)) {
    const parts = Object.entries(value).map(([key, item]) => [key, formatRange(item, scale, unit)] as const);
    if (parts.length > 1 && parts.every(([, text]) => text === parts[0]![1])) {
      return `${parts.map(([key]) => key).join('、')} 各 ${parts[0]![1]}`;
    }
    return parts.map(([key, text]) => `${key}：${text}`).join('，');
  }
  return formatValue(value);
}

function pose(value: Record<string, unknown>): string {
  const angle = (joint: Joint) => {
    const found = Object.entries(value).find(([pattern]) => new RegExp(`^(?:${pattern})$`).test(joint.name));
    return typeof found?.[1] === 'number' ? Math.round((found[1] * 180) / Math.PI) : null;
  };
  return ROBOT_JOINTS.map((joint) => [joint.title, angle(joint)] as const)
    .filter(([, degrees]) => degrees !== null && degrees !== 0)
    .map(([title, degrees]) => `${title} ${degrees}°`)
    .join('、')
    .concat('，其餘 0°');
}

const GEOMS: [RegExp, string][] = [
  [/foot/, '腳底'],
  [/^\.\*/, '其他零件'],
];
const geom = (pattern: string) => GEOMS.find(([known]) => known.test(pattern))?.[1] ?? pattern;

export function settingValue(setting: Setting, environment: Environment): string {
  const { id, term, value } = setting;
  const steps = (seconds: number | null, unit: string) => {
    const text = `${formatRange(value)} ${unit}`;
    return seconds ? `${formatRange(value, seconds * 1000, 'ms')}（${text}）` : text;
  };
  if (id === 'command_delay') return steps(environment.simulation_step_s, '個物理步');
  if (id === 'sensor_delay') {
    const rate = environment.actions_per_second;
    return steps(rate && 1 / rate, '個控制步');
  }
  if (id === 'noise') {
    if (value && typeof value === 'object' && !Array.isArray(value)) {
      const { ang_vel, gravity, ...rest } = value as Record<string, number>;
      if (ang_vel !== undefined && gravity !== undefined && Object.keys(rest).length === 0) {
        return `角速度 ±${formatNumber(ang_vel)} rad/s，重力方向 ±${formatNumber(gravity)}`;
      }
    }
    return formatRange(value, 1, SENSOR_UNITS.find(([known]) => known.test(term!))?.[1]);
  }
  if (id === 'misalignment') return `最多 ${formatRange(value)}°`;
  if (id === 'event_interval') return formatRange(value, 1, '秒');
  if (id === 'event') return eventValue(setting, value);
  if (id === 'terrain_type') return TERRAIN_TYPES[String(value)] ?? String(value);
  if (id === 'proportion' && typeof value === 'number') return `${formatNumber(value * 100)}%`;
  if (id === 'max_current' && value === 0) return '0（不限制）';
  if (id === 'standing_pose' && value && typeof value === 'object') return pose(value as Record<string, unknown>);
  if (id.startsWith('collision_') && value && typeof value === 'object' && !Array.isArray(value)) {
    return Object.entries(value)
      .map(([pattern, item]) => `${geom(pattern)} ${formatValue(Array.isArray(item) && item.length === 1 ? item[0] : item)}`)
      .join('，');
  }
  if (id === 'gravity' && Array.isArray(value) && !value[0] && !value[1]) {
    return `${formatNumber(-(value[2] as number))} m/s²`;
  }
  return formatRange(value, 1, NAMES[id]?.[3]);
}

/** Also used for the values that a schedule puts in its place. */
export function eventValue({ term, path }: Pick<Setting, 'term' | 'path'>, value: unknown): string {
  const name = term ?? '';
  if (/mass|joint_friction|armature/.test(name) && isRange(value)) {
    return `標準值 × ${formatRange(value)}`;
  }
  const [, scale, unit] = EVENT_UNITS.find(([known]) => known.test(name)) ?? [null, 1, ''];
  // mjlab's schedule gives one number for a range on both sides.
  if (/com$|_com_/.test(name) && typeof value === 'number') return `±${formatRange(value, scale, unit)}`;
  if (name === 'reset_base' && path.endsWith('pose_range') && value && typeof value === 'object') {
    const { x, y, z, yaw } = value as Record<string, unknown>;
    const parts = [
      x && `前後 ${formatRange(x, 1, 'm')}`,
      y && `左右 ${formatRange(y, 1, 'm')}`,
      z && `高度 ${formatRange(z, 1000, 'mm')}`,
      yaw && `朝向 ${formatRange(yaw, 180 / Math.PI, '°').replace(/\.\d+/g, '')}`,
    ];
    return parts.filter(Boolean).join('，');
  }
  return formatRange(value, scale, unit);
}

/** How often a random value is drawn again. */
export const DRAWN: Record<string, string> = {
  startup: '每隻機器人固定一個值',
  reset: '每回合重抽',
  interval: '訓練中不定時',
};

// Motor ------------------------------------------------------------------------------------------

export const KGCM = 1 / 0.0980665;

/** The strongest torque [N·m] at a speed [rad/s], before friction. */
export function torqueAt(motor: Motor, voltage: number, speed: number): number {
  const torque = (motor.kt * (motor.max_pwm * voltage - motor.kt * speed)) / motor.resistance;
  return motor.max_current ? Math.min(torque, motor.kt * motor.max_current) : torque;
}

/** The speed [rad/s] at which no torque is left, before friction. */
export const freeSpeed = (motor: Motor, voltage: number) => (motor.max_pwm * voltage) / motor.kt;
