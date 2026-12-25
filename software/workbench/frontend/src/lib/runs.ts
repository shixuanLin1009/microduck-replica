import type { EngineId, Run } from '../api/client';

export const FRAMEWORKS: Record<EngineId, { label: string; color: string; plain: string }> = {
  isaaclab: {
    label: 'Isaac Lab',
    color: 'indigo',
    plain: 'NVIDIA 的訓練框架。它不等於 Isaac Sim，底下也可以接 Newton。',
  },
  mjlab: { label: 'mjlab', color: 'orange', plain: '寫法仿照 Isaac Lab 的訓練框架，底下固定用 MuJoCo。' },
};

export const frameworkLabel = (engine: EngineId) => FRAMEWORKS[engine].label;

/** The first part of a run's id is its framework. */
export const engineOf = (runId: string) => runId.split('~')[0] as EngineId;

const SIMULATORS: Record<string, string> = {
  Newton: '輕量的模擬程式庫，只算物理，沒有逼真畫面。適合同時跑幾千隻機器人。',
  MuJoCo: '輕量的模擬軟體，只算物理，沒有逼真畫面。',
  'Isaac Sim': 'NVIDIA 的完整模擬軟體，除了物理，還有逼真畫面、相機和光達。',
  OvPhysX: '不開 Isaac Sim，單獨使用 PhysX 的模擬程式庫。',
};
const PHYSICS: Record<string, string> = {
  'MuJoCo Warp': 'MuJoCo 的顯示卡版本，實際計算關節、接觸和摩擦。',
  PhysX: 'NVIDIA 的物理引擎，是 Isaac Sim 通常使用的那一個。',
};

export const UNKNOWN = '未記錄';

type World = Run['world'];

export const simulatorPlain = ({ simulator }: World) =>
  `模擬軟體：建立機器人和場地，並推進時間。${SIMULATORS[simulator ?? ''] ?? ''}`;
export const physicsPlain = ({ physics_engine }: World) =>
  `物理引擎：最底層的計算。${PHYSICS[physics_engine ?? ''] ?? ''}`;

const MOTORS: Record<NonNullable<World['motor']>, string> = {
  feetech: '飛特官方馬達參數',
  luwu: '陸吾馬達參數',
  xl330: '官方 XL330 馬達參數',
};
const TERRAINS = { flat: '平地', rough: '崎嶇地形' };

/** The motor, and the rest of the simulated world. Empty when the settings do not tell, as for other robots. */
export const worldParts = ({ motor, terrain, backlash }: World) =>
  [
    motor && MOTORS[motor],
    [terrain && TERRAINS[terrain], backlash && '有齒隙'].filter(Boolean).join('・'),
  ].filter((part) => !!part) as string[];
export const worldText = (world: World) => worldParts(world).join('・');

// The first that fits counts, so a longer name comes before one it contains.
const TASKS: [RegExp, string][] = [
  [/cartpole/, '倒立擺（範例）'],
  [/roller|swizzle/, '輪鞋'],
  [/backflip/, '後空翻'],
  [/frontflip/, '前空翻'],
  [/roulade/, '前滾翻'],
  [/ballkickleft/, '左腳踢球'],
  [/ballkickright/, '右腳踢球'],
  [/ballkick/, '踢球'],
  [/groundpick/, '撿地上的東西'],
  [/sitstand/, '坐下與站起'],
  [/velstand/, '走路與站立'],
  [/standup|microduckstand/, '跌倒後爬起'],
  [/balance/, '平衡'],
  [/dance/, '跳舞'],
  [/spin/, '原地旋轉'],
  [/hop/, '跳躍'],
  [/velocity/, '走路'],
];

/** What the robot learns, in plain words. mjlab does not record the task, but its folder tells. */
export function taskTitle(run: Pick<Run, 'task' | 'experiment' | 'world'>) {
  const name = taskCode(run);
  const code = name.toLowerCase().replace(/[^a-z0-9]/g, '');
  const title = TASKS.find(([words]) => words.test(code))?.[1];
  if (!title) return name;
  return title === '走路' && run.world.terrain ? `${title}・${TERRAINS[run.world.terrain]}` : title;
}

/** The name in the program: of the task, or else of the folder. */
export const taskCode = (run: Pick<Run, 'task' | 'experiment'>) => run.task ?? run.experiment;

/** Everything a search may name. */
export const runWords = (run: Run) =>
  [
    run.name,
    run.engine_label,
    run.world.simulator,
    run.world.physics_engine,
    run.task,
    run.experiment,
    taskTitle(run),
    worldText(run.world),
  ]
    .join(' ')
    .toLowerCase();
