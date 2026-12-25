import { Alert, Button, Group, SegmentedControl, Stack, Text } from '@mantine/core';
import { IconArrowLeft } from '@tabler/icons-react';

import { formatNumber } from '../../lib/metrics';
import { finalWeight, type Scores, signed } from '../../lib/motion';
import { type Playback, useFrame } from '../../lib/playback';
import { points, type Recipe, type Reward, rewardGroups, type Term, termTitle } from '../../lib/terms';
import { Loop, OtherSettings, RecipeNotes, RewardDetails, TermCard } from '../RecipeView';
import { Heading } from './ScoreList';

const LAYERS = [
  { value: 'rewards', label: '怎麼計分' },
  { value: 'observations', label: '看得到什麼' },
  { value: 'events', label: '隨機干擾' },
  { value: 'other', label: '其他' },
] as const;
export type Layer = (typeof LAYERS)[number]['value'];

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
  layer: Layer;
  onLayer: (layer: Layer) => void;
  picked: string | null;
  marked: string | null;
  onPick: (id: string | null) => void;
  onHover: (id: string | null) => void;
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
            .map((t) => <TermCard key={`${t.group} ${t.name}`} term={t} />)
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
        data={[...LAYERS]}
        value={layer}
        onChange={(value) => props.onLayer(value as Layer)}
      />
      {layer === 'rewards' && <RewardList {...props} />}
      {(layer === 'observations' || layer === 'events') && (
        <div onPointerLeave={() => props.onHover(null)}>
          <Text size="sm" c="dimmed" mb="xs">
            {layer === 'observations'
              ? '策略只能依靠這些資料決定動作。'
              : '訓練時每隻機器人的條件都不同，動作才比較能搬到實機。'}
          </Text>
          {terms.map((t) => (
            <Row key={`${t.group} ${t.name}`} {...props} term={t} />
          ))}
        </div>
      )}
      {layer === 'other' && (
        <>
          <Loop recipe={recipe} />
          <OtherSettings recipe={recipe} without={['events']} />
        </>
      )}
      <RecipeNotes recipe={recipe} />
    </Stack>
  );
}

const KINDS = { reward: '加分', penalty: '扣分', off: '沒有作用（權重是 0）' };

function RewardList(props: Props) {
  const { recipe, scores, playback } = props;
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
              這一刻的總分（每秒）
            </Text>
          </div>
          <Text size="xs" c="dimmed" style={{ flex: 1 }}>
            目前的計分函式算出的值，乘上這筆訓練最後的權重。
          </Text>
        </Group>
      ) : (
        <Text size="sm" c="dimmed">
          {measured ? '數字是訓練最後 50 輪的平均得分。' : '數字是權重。'}
          {props.live ? '每一刻的分數只有播放錄影時才有。' : '錄下動作後會改成每一刻的分數。'}
        </Text>
      )}
      <Stack gap="sm" onPointerLeave={() => props.onHover(null)}>
        {rewardGroups(recipe.rewards, measure).map(({ kind, terms }) => (
          <div key={kind}>
            <Heading title={KINDS[kind]} />
            {terms.map((term) => (
              <Row key={term.name} {...props} term={term} />
            ))}
          </div>
        ))}
      </Stack>
    </>
  );
}

function Row(props: Props & { term: Term | Reward }) {
  const { term, marked, onPick, onHover, scores, playback } = props;
  const reward = isReward(term) ? term : null;
  const measured = props.recipe.rewards.some((r) => r.contribution !== null);
  const values = scores?.terms.get(term.name);
  return (
    <button
      type="button"
      className="run-row run-term"
      data-kind={reward?.kind}
      data-marked={marked === term.name}
      onClick={() => onPick(term.name)}
      onPointerEnter={() => onHover(term.name)}
    >
      <span>{termTitle(term.name)}</span>
      {reward &&
        (values && playback ? (
          <>
            <Bar values={values} playback={playback} />
            <Value values={values} playback={playback} />
          </>
        ) : (
          <>
            <span />
            <span className="tabular">{formatNumber(measured ? reward.contribution : points(reward, 'weight'))}</span>
          </>
        ))}
    </button>
  );
}

/** The number at the frame on screen. */
export function Value(props: { values: number[]; playback: Playback; digits?: number }) {
  const frame = useFrame(props.playback);
  return <span className="tabular">{signed(props.values[frame] ?? 0, props.digits)}</span>;
}

function Bar({ values, playback }: { values: number[]; playback: Playback }) {
  const frame = useFrame(playback);
  const largest = Math.max(0.02, ...values.map(Math.abs));
  return (
    <span className="run-bar" aria-hidden>
      <i style={{ transform: `scaleX(${Math.abs(values[frame] ?? 0) / largest})` }} />
    </span>
  );
}

function RewardPage({ term, recipe, scores, playback }: Props & { term: Reward }) {
  const values = scores?.terms.get(term.name);
  return (
    <>
      <div>
        <Text size="lg" fw={700}>
          {termTitle(term.name)}
        </Text>
        <Text size="xs" c="dimmed">
          {term.name}
        </Text>
      </div>
      <Group gap="xl">
        {values && playback && (
          <Number label="這一刻的分數（每秒）">
            <Value values={values} playback={playback} />
          </Number>
        )}
        <Number label={term.stages?.length ? `最後的權重，從 ${formatNumber(term.weight)} 開始調整` : '權重'}>
          {formatNumber(finalWeight(term))}
        </Number>
      </Group>
      {values && playback && <Curve kind={term.kind} values={values} playback={playback} />}
      {scores && !values && term.kind !== 'off' && (
        <Alert color="yellow">目前的程式碼已經沒有這一項，所以沒有每一刻的分數。</Alert>
      )}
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
        aria-label="這段動作的分數變化"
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
        這段動作的分數變化，{signed(low, digits)} 到 {signed(high, digits)}
      </Text>
    </div>
  );
}
