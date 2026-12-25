import { Alert, Button, Group, SegmentedControl, Stack, Text } from '@mantine/core';
import { IconArrowLeft } from '@tabler/icons-react';

import { type EngineId, useCurrentRecipe } from '../../api/client';
import { jointsOf } from '../../lib/anatomy';
import { formatNumber } from '../../lib/metrics';
import { isComputedDifferently, type Scores, signed, weightAt } from '../../lib/motion';
import { type Playback, useFrame } from '../../lib/playback';
import { points, type Recipe, type Reward, rewardGroups, type Term, termTitle } from '../../lib/terms';
import { Plain, PlainTerm, TermNames } from '../Plain';
import { Loop, OtherSettings, RecipeNotes, RewardDetails, TermCard } from '../RecipeView';
import { Heading } from './ScoreList';

const LAYERS = [
  { value: 'rewards', label: '獎勵函數', english: 'Reward', plain: '怎麼計分：哪些動作加分，哪些扣分。' },
  { value: 'observations', label: '觀測', english: 'Observation', plain: '看得到什麼：機器人只能依靠這些資料決定動作。' },
  { value: 'actions', label: '動作', english: 'Action', plain: '能控制什麼：每一步要送給馬達的目標。' },
  { value: 'events', label: '領域隨機化', english: 'Domain Rand.', plain: '隨機干擾：每隻機器人的條件都故意弄得不一樣，學到的動作才比較能搬到實機。' },
  { value: 'other', label: '其他', english: 'Others', plain: '指令、什麼時候結束回合、難度怎麼增加，以及學習的設定。' },
] as const;
export type Layer = (typeof LAYERS)[number]['value'];

const NOTES: Partial<Record<Layer, string>> = {
  observations: '策略網路（Actor）的輸入。只供 Critic 使用的特權觀測列在「其他」。',
  actions: '策略網路（Actor）的輸出。',
  events: '訓練時每個環境的物理參數和初始狀態都不同，讓策略更能轉移到實機。',
};

/** The tooltip of a row leaves the label on the robot's side visible [CSS px]. */
const BESIDE_LABEL = 214;

const isReward = (term: Term): term is Reward => 'kind' in term;

/** The terms that are pinned to the robot in a layer. */
export function layerTerms(recipe: Recipe, layer: Layer): (Term | Reward)[] {
  if (layer === 'rewards') return recipe.rewards.filter((term) => term.kind !== 'off');
  const terms = recipe.sections.find((section) => section.id === layer)?.terms ?? [];
  // The critic only exists during training, so the robot does not see its data.
  if (layer === 'observations') return terms.filter((term) => term.group !== 'critic');
  return terms;
}

interface Props {
  recipe: Recipe;
  engine: EngineId;
  /** Of the checkpoint on screen. */
  iteration: number;
  layer: Layer;
  onLayer: (layer: Layer) => void;
  picked: string | null;
  marked: string | null;
  onPick: (id: string | null) => void;
  onHover: (id: string | null) => void;
  joint: string | null;
  onJoint: (name: string) => void;
  onJointHover: (name: string | null) => void;
  scores: Scores | null;
  playback: Playback | null;
  live: boolean;
}

/** How the training works, term by term. The same terms are pinned to the robot. */
export function LogicPanel(props: Props) {
  const { recipe, layer, picked, onPick } = props;
  const terms = layerTerms(recipe, layer);
  const term = terms.find((t) => t.name === picked);
  if (term) {
    return (
      <Stack key={term.name} gap="sm">
        <Button
          variant="subtle"
          size="compact-sm"
          leftSection={<IconArrowLeft size={16} />}
          onClick={() => onPick(null)}
          style={{ alignSelf: 'flex-start' }}
        >
          全部
        </Button>
        {isReward(term) ? (
          <RewardPage {...props} term={term} />
        ) : (
          terms
            .filter((t) => t.name === term.name)
            .map((t) => (
              <TermCard key={`${t.group} ${t.name}`} term={t}>
                <JointList {...props} term={t} />
              </TermCard>
            ))
        )}
      </Stack>
    );
  }
  return (
    <Stack>
      <SegmentedControl
        fullWidth
        size="xs"
        aria-label="訓練邏輯的哪一部分"
        data={LAYERS.map(({ value, label, english, plain }) => ({
          value,
          label: (
            <Plain text={plain}>
              <span className="run-layer">
                {label}
                <small>{english}</small>
              </span>
            </Plain>
          ),
        }))}
        value={layer}
        onChange={(value) => props.onLayer(value as Layer)}
      />
      {layer === 'rewards' && <RewardList {...props} />}
      {NOTES[layer] && (
        <div onPointerLeave={() => props.onHover(null)}>
          <Text size="sm" c="dimmed" mb="xs">
            {NOTES[layer]}
          </Text>
          {terms.map((t) => (
            <Row key={`${t.group} ${t.name}`} {...props} term={t} />
          ))}
        </div>
      )}
      {layer === 'other' && (
        <>
          <Loop recipe={recipe} />
          <OtherSettings recipe={recipe} without={['actions', 'events']} />
        </>
      )}
      <RecipeNotes recipe={recipe} />
    </Stack>
  );
}

/** Every joint of a term has the same number here and on the robot. */
function JointList({ term, joint, onJoint, onJointHover }: Props & { term: Term }) {
  const joints = jointsOf(term);
  if (joints.length === 0) return null;
  return (
    <div className="run-joint-list" onPointerLeave={() => onJointHover(null)}>
      <Heading title={`對應的關節（${joints.length}）`} />
      <Text size="xs" c="dimmed" mb={4}>
        編號和機器人身上的相同。指到或點選一個關節，就會標出它的位置。
      </Text>
      <div>
        {joints.map(({ name, title }, i) => (
          <button
            key={name}
            type="button"
            className="run-row run-joint"
            data-marked={joint === name}
            onClick={() => onJoint(name)}
            onPointerEnter={() => onJointHover(name)}
          >
            <b>{i + 1}</b>
            <span>
              {title}
              <small>{name}</small>
            </span>
          </button>
        ))}
      </div>
    </div>
  );
}

const KINDS = { reward: '獎勵項', penalty: '懲罰項', off: '未啟用（權重為 0）' };

function RewardList(props: Props) {
  const { recipe, scores, playback } = props;
  const { data: current } = useCurrentRecipe(props.engine, recipe.task);
  const changed = current ? recipe.rewards.filter((term) => isComputedDifferently(term, current)) : [];
  const measured = recipe.rewards.some((term) => term.contribution !== null);
  const measure = measured ? 'contribution' : 'weight';
  return (
    <>
      {scores && playback ? (
        <Group gap="xl">
          <div>
            <Text size="xl" fw={700} className="tabular" lh={1.2}>
              <Value values={scores.total} playback={playback} digits={1} />
            </Text>
            <Text size="xs" c="dimmed">
              當下總獎勵（每秒）
            </Text>
          </div>
          <Text size="xs" c="dimmed" style={{ flex: 1 }}>
            以目前的獎勵函數計算，再乘上這個檢查點當時的權重。
            {changed.length > 0 && '標 * 的獎勵函數後來修改過，數值和訓練時不同。'}
          </Text>
        </Group>
      ) : (
        <Text size="sm" c="dimmed">
          {measured ? '數值為訓練最後 50 輪的平均獎勵。' : '數值為權重。'}
          {props.live ? '播放錄影時才有逐時刻的獎勵。' : '錄下動作後會改為逐時刻的獎勵。'}
        </Text>
      )}
      <Stack gap="sm" onPointerLeave={() => props.onHover(null)}>
        {rewardGroups(recipe.rewards, measure).map(({ kind, terms }) => (
          <div key={kind}>
            <Heading title={KINDS[kind]} />
            {terms.map((term) => (
              <Row
                key={term.name}
                {...props}
                term={term}
                changed={scores !== null && changed.includes(term)}
              />
            ))}
          </div>
        ))}
      </Stack>
    </>
  );
}

function Row(props: Props & { term: Term | Reward; changed?: boolean }) {
  const { term, marked, onPick, onHover, scores, playback } = props;
  const reward = isReward(term) ? term : null;
  const measured = props.recipe.rewards.some((r) => r.contribution !== null);
  const values = scores?.terms.get(term.name);
  return (
    <PlainTerm term={term} position="right" offset={BESIDE_LABEL}>
      <button
        type="button"
        className="run-row run-term"
        data-term={term.name}
        data-kind={reward?.kind}
        data-marked={marked === term.name}
        onClick={() => onPick(term.name)}
        onPointerEnter={() => onHover(term.name)}
      >
        <span>
          {termTitle(term.name)}
          {props.changed && ' *'}
        </span>
        {reward &&
          (values && playback ? (
            <>
              <Bar values={values} largest={scores!.largest} playback={playback} />
              <Value values={values} playback={playback} />
            </>
          ) : (
            <>
              <span />
              <span className="tabular nowrap">
                {plain(measured ? reward.contribution : points(reward, 'weight'))}
              </span>
            </>
          ))}
      </button>
    </PlainTerm>
  );
}

/** Without the powers of ten that very small numbers get. */
const plain = (value: number | null) =>
  value && Math.abs(value) < 0.001 ? '≈ 0' : formatNumber(value);

/** The number at the frame on screen. */
export function Value(props: { values: number[]; playback: Playback; digits?: number }) {
  const frame = useFrame(props.playback);
  return <span className="tabular">{signed(props.values[frame] ?? 0, props.digits)}</span>;
}

function Bar(props: { values: number[]; largest: number; playback: Playback }) {
  const { values, largest, playback } = props;
  const frame = useFrame(playback);
  return (
    <span className="run-bar" aria-hidden>
      <i style={{ transform: `scaleX(${Math.abs(values[frame] ?? 0) / largest})` }} />
    </span>
  );
}

function RewardPage(props: Props & { term: Reward }) {
  const { term, recipe, engine, iteration, scores, playback } = props;
  const { data: current } = useCurrentRecipe(engine, recipe.task);
  const values = scores?.terms.get(term.name);
  return (
    <>
      <div>
        <Text size="lg" fw={700}>
          {termTitle(term.name)}
        </Text>
        <TermNames name={term.name} />
      </div>
      <Group gap="xl">
        {values && playback && (
          <Number label="當下獎勵（每秒）">
            <Value values={values} playback={playback} />
          </Number>
        )}
        <Number label={term.stages?.length ? `這個檢查點當時的權重，從 ${formatNumber(term.weight)} 開始調整` : '權重'}>
          {formatNumber(weightAt(term, iteration))}
        </Number>
      </Group>
      {values && playback && <Curve kind={term.kind} values={values} playback={playback} />}
      {values && current && isComputedDifferently(term, current) && (
        <Alert color="yellow">
          這個獎勵函數在這筆訓練之後修改過。逐時刻的獎勵是用目前的程式碼計算，和訓練時不同。
        </Alert>
      )}
      {scores && !values && term.kind !== 'off' && (
        <Alert color="yellow">目前的程式碼已經沒有這一項，所以沒有逐時刻的獎勵。</Alert>
      )}
      <JointList {...props} term={term} />
      <RewardDetails term={term} recipe={recipe} />
    </>
  );
}

function Number({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div>
      <Text size="xl" fw={700} lh={1.2} className="tabular">
        {children}
      </Text>
      <Text size="xs" c="dimmed">
        {label}
      </Text>
    </div>
  );
}

/** The score of one term over the recording. A click moves the recording there. */
function Curve(props: { kind: Reward['kind']; values: number[]; playback: Playback }) {
  const { kind, values, playback } = props;
  const frame = useFrame(playback);
  const low = Math.min(0, ...values);
  const high = Math.max(0, ...values, low + 1e-6);
  const digits = Math.max(high, -low) < 0.1 ? 3 : 2;
  const y = (value: number) => 4 + (1 - (value - low) / (high - low)) * 72;
  const last = Math.max(1, values.length - 1);
  return (
    <div>
      <svg
        className="run-curve"
        data-kind={kind}
        viewBox={`0 0 ${last} 80`}
        preserveAspectRatio="none"
        role="img"
        aria-label="這段動作的獎勵變化"
        onPointerDown={({ currentTarget, clientX }) => {
          const box = currentTarget.getBoundingClientRect();
          playback.seek(Math.round(((clientX - box.left) / box.width) * last));
        }}
      >
        <line x1={0} x2={last} y1={y(0)} y2={y(0)} />
        <polyline points={values.map((value, i) => `${i},${y(value)}`).join(' ')} />
        <line className="playhead" x1={frame} x2={frame} y1={0} y2={80} />
      </svg>
      <Text size="xs" c="dimmed">
        這段動作的獎勵變化，{signed(low, digits)} 到 {signed(high, digits)}
      </Text>
    </div>
  );
}
