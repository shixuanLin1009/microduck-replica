import {
  Accordion,
  Alert,
  Badge,
  Card,
  Code,
  Group,
  SegmentedControl,
  SimpleGrid,
  Stack,
  Table,
  Text,
  useComputedColorScheme,
} from '@mantine/core';
import { type ReactNode, useState } from 'react';

import { formatNumber } from '../lib/metrics';
import {
  formatValue,
  mainSetting,
  type Measure,
  points,
  type Recipe,
  type Reward,
  rewardGroups,
  schedulerOf,
  type Term,
  termMeaning,
  termTitle,
} from '../lib/terms';
import { CodeBlock, CodePlace, OtherCheckout } from './CodePlace';
import { Section } from './common';
import { SERIES_COLORS } from './MetricChart';
import { PlainTerm, TermNames } from './Plain';

const KINDS = {
  reward: { title: '獎勵項（Reward）', color: 0 },
  penalty: { title: '懲罰項（Penalty）', color: 1 },
  off: { title: '未啟用（權重為 0）', color: 0 },
};

const SECTIONS: Record<string, { title: string; note: string }> = {
  commands: { title: '指令（Command）', note: '訓練時隨機取樣，作為機器人的目標。' },
  observations: {
    title: '觀測（Observation）',
    note: 'Actor 是策略網路在實機上也能取得的觀測；Critic 只在訓練時用來估計狀態價值，可以使用特權資訊。',
  },
  actions: { title: '動作（Action）', note: '策略網路輸出的內容。' },
  terminations: { title: '終止條件（Termination）', note: '除了達到回合時限以外，提早終止就拿不到後續的獎勵。' },
  curriculum: { title: '課程學習（Curriculum）', note: '訓練到指定的輪數後，自動換成新的數值。' },
  events: { title: '領域隨機化（Domain Randomization）', note: '每個環境的物理參數和初始狀態都不同，讓策略更能轉移到實機。' },
};
const MODES: Record<string, string> = {
  startup: '啟動時',
  reset: '回合重置時',
  interval: '固定間隔',
};
const GROUPS: Record<string, string> = { policy: 'Actor', actor: 'Actor', critic: 'Critic' };

/** How a training works: the loop, its rewards and penalties, and where each is set. */
export function RecipeView({ recipe }: { recipe: Recipe }) {
  return (
    <Stack>
      <RecipeNotes recipe={recipe} />
      <Loop recipe={recipe} />
      <Rewards recipe={recipe} />
      <Section title="其他訓練設定">
        <OtherSettings recipe={recipe} />
      </Section>
    </Stack>
  );
}

/** What to know before trusting the places in the code. */
export function RecipeNotes({ recipe }: { recipe: Recipe }) {
  return (
    <>
      <OtherCheckout folder={recipe.other_checkout} />
      {recipe.run_id && recipe.code === 'current' && (
        <Alert color="yellow" title="這筆訓練沒有保存當時的程式碼">
          權重和參數是這筆訓練當時的設定。檔案位置和程式內容則來自電腦上目前的程式碼，可能已經改過。
        </Alert>
      )}
      {recipe.task_guessed && (
        <Alert color="yellow">
          這筆訓練沒有記錄是哪個任務。修改位置是依 {recipe.task} 找的，這是從資料夾名稱推測的。
        </Alert>
      )}
    </>
  );
}

export function OtherSettings({ recipe, without = [] }: { recipe: Recipe; without?: string[] }) {
  return (
    <Accordion variant="contained" multiple>
      {recipe.sections
        .filter((section) => section.terms.length > 0 && !without.includes(section.id))
        .map((section) => (
          <Accordion.Item key={section.id} value={section.id}>
            <Accordion.Control>
              {SECTIONS[section.id]!.title}（{section.terms.length}）
            </Accordion.Control>
            <Accordion.Panel>
              <Stack gap="sm">
                <Text size="sm" c="dimmed">
                  {SECTIONS[section.id]!.note}
                </Text>
                {section.terms.map((term) => (
                  <TermCard key={`${term.group} ${term.name}`} term={term} />
                ))}
              </Stack>
            </Accordion.Panel>
          </Accordion.Item>
        ))}
      <Accordion.Item value="ppo">
        <Accordion.Control>PPO 超參數</Accordion.Control>
        <Accordion.Panel>
          <Values values={(recipe.agent.algorithm ?? {}) as Record<string, unknown>} />
        </Accordion.Panel>
      </Accordion.Item>
    </Accordion>
  );
}

export function Loop({ recipe }: { recipe: Recipe }) {
  const { timing, agent } = recipe;
  const terms = (id: string) => recipe.sections.find((s) => s.id === id)?.terms ?? [];
  const seen = terms('observations').filter((t) => t.group === 'policy' || t.group === 'actor');
  const network = (agent.actor ?? agent.policy ?? {}) as Record<string, unknown>;
  const layers = network.hidden_dims ?? network.actor_hidden_dims;
  const ppo = (agent.algorithm ?? {}) as Record<string, unknown>;
  const count = (kind: Reward['kind']) => recipe.rewards.filter((r) => r.kind === kind).length;
  const steps: [string, ReactNode][] = [
    ['指令取樣', terms('commands').map((t) => termTitle(t.name)).join('、') || '–'],
    ['觀測', `${seen.length} 項觀測，加上雜訊`],
    [
      '策略網路輸出動作',
      `${Array.isArray(layers) ? layers.join(' → ') : '–'} 神經元，每秒 ${formatNumber(timing.actions_per_second)} 次`,
    ],
    ['物理模擬', `一步 ${formatNumber((timing.simulation_step_s ?? 0) * 1000)} 毫秒，一回合最多 ${formatNumber(timing.episode_s)} 秒`],
    ['計算獎勵', `${count('reward')} 個獎勵項、${count('penalty')} 個懲罰項`],
    [
      'PPO 更新策略',
      `每 ${timing.steps_per_iteration ?? '–'} 步算一輪，起始學習率 ${formatNumber(ppo.learning_rate as number)}`,
    ],
  ];
  return (
    <Section title="訓練怎麼進行">
      <SimpleGrid type="container" cols={{ base: 1, '400px': 2, '720px': 3 }} component="ol" p={0} m={0} style={{ listStyle: 'none' }}>
        {steps.map(([title, text], i) => (
          <Card key={title} component="li" withBorder p="sm">
            <Text size="sm" fw={600}>
              {i + 1}. {title}
            </Text>
            <Text size="sm" c="dimmed">
              {text}
            </Text>
          </Card>
        ))}
      </SimpleGrid>
      <Text size="sm" c="dimmed" mt="sm">
        做完第 6 步就回到第 1 步。總獎勵是每一項「函數值 × 權重」的總和，PPO 會更新策略，使累積獎勵越高越好。
      </Text>
    </Section>
  );
}

function Rewards({ recipe }: { recipe: Recipe }) {
  const measured = recipe.rewards.some((term) => term.contribution !== null);
  const [chosen, setChosen] = useState<Measure>('contribution');
  const measure = measured ? chosen : 'weight';
  const largest = Math.max(...recipe.rewards.map((t) => Math.abs(points(t, measure))), 1e-9);
  return (
    <Section
      title="獎勵函數（Reward Function）"
      right={
        measured && (
          <SegmentedControl
            size="xs"
            aria-label="長條代表什麼"
            value={measure}
            onChange={(value) => setChosen(value as Measure)}
            data={[
              { value: 'contribution', label: '實際獎勵' },
              { value: 'weight', label: '權重' },
            ]}
          />
        )
      }
    >
      <Text size="sm" c="dimmed" mb="sm">
        {measure === 'contribution'
          ? '長條是這筆訓練最後 50 輪的平均獎勵，也就是各項真正的影響。'
          : '長條是權重；會隨訓練調整的項目用最後的權重。權重大不代表影響一定大，還要看函數值。'}
        點一項可以看說明、程式碼和修改位置。
      </Text>
      <Stack>
        {rewardGroups(recipe.rewards, measure).map(({ kind, terms }) => (
          <div key={kind}>
            <Text size="sm" fw={600} mb={4}>
              {KINDS[kind].title}
            </Text>
            <Accordion variant="contained" multiple>
              {terms.map((term) => (
                <Accordion.Item key={term.name} value={term.name}>
                  <Accordion.Control>
                    <RewardRow term={term} measure={measure} largest={largest} />
                  </Accordion.Control>
                  <Accordion.Panel>
                    <RewardDetails term={term} recipe={recipe} />
                  </Accordion.Panel>
                </Accordion.Item>
              ))}
            </Accordion>
          </div>
        ))}
      </Stack>
    </Section>
  );
}

function RewardRow({ term, measure, largest }: { term: Reward; measure: Measure; largest: number }) {
  const scheme = useComputedColorScheme('light');
  const value = points(term, measure);
  const last = term.stages?.at(-1)?.value;
  return (
    <div className="reward-row">
      <div>
        <PlainTerm term={term}>
          <Text size="sm" fw={600} w="fit-content">
            {termTitle(term.name)}
          </Text>
        </PlainTerm>
        <TermNames name={term.name} />
      </div>
      <div className="reward-bar" aria-hidden>
        {value !== 0 && <span
          style={{
            width: `${(100 * Math.abs(value)) / largest}%`,
            background: SERIES_COLORS[scheme][KINDS[term.kind].color],
          }}
        />}
      </div>
      <Text size="sm" className="numeric">
        {measure === 'contribution' ? formatNumber(term.contribution) : ''}
        <Text span size={measure === 'contribution' ? 'xs' : 'sm'} c={measure === 'contribution' ? 'dimmed' : undefined} display="block">
          {measure === 'contribution' && '權重 '}
          {formatNumber(term.weight)}
          {typeof last === 'number' && last !== term.weight && ` → ${formatNumber(last)}`}
        </Text>
      </Text>
    </div>
  );
}

export function RewardDetails({ term, recipe }: { term: Reward; recipe: Recipe }) {
  const setting = mainSetting(term);
  const scheduler = schedulerOf(recipe, term.name);
  const schedule = scheduler && mainSetting(scheduler);
  const builtIn = (schedule ?? setting)?.own === false;
  const existing = schedule ? undefined : term.settings.find((s) => s !== setting && s.own);
  const override = schedule
    ? recipe.sections.find((section) => section.id === 'curriculum')?.override
    : recipe.override;
  const shown = builtIn ? existing : undefined;
  const others = term.settings.filter((s) => s !== setting && s !== shown && s.own);
  return (
    <Stack gap="sm">
      {termMeaning(term) && <Text size="sm">{termMeaning(term)}</Text>}
      {term.negative_function && (
        <Text size="sm">這個函式本身算出來就是負值，所以權重是正的，仍然屬於懲罰項。</Text>
      )}
      <Stack gap={6}>
        <Text size="sm" fw={600}>
          在哪裡改
        </Text>
        {schedule ? (
          <>
            <Text size="sm">權重會隨訓練自動調整，所以要改的是排程，只改起始權重很快就會被蓋掉。</Text>
            <CodeBlock place={schedule} label="權重排程" />
          </>
        ) : (
          setting && <CodeBlock place={setting} label="權重" />
        )}
        {builtIn && existing && (
          <>
            <Text size="sm">
              權重是訓練框架內建的值，請不要直接改那個檔案。你的專案已經在下面這裡調整這一項，把權重加在這裡就好：
            </Text>
            <CodeBlock place={existing} label="你的調整" />
          </>
        )}
        {builtIn && !existing && override && (
          <>
            <Text size="sm">
              這是訓練框架內建的值，請不要直接改那個檔案。在你的專案裡覆寫同名的項目就好：
            </Text>
            <CodePlace place={override} label="覆寫的地方" />
          </>
        )}
        {!schedule && !setting && <Text size="sm">在程式碼裡找不到這一項是在哪裡設定的。</Text>}
        {!schedule && term.kind !== 'off' && (
          <Text size="sm" c="dimmed">
            只想試一次別的權重，可以在「新增訓練」的「獎勵權重」裡填，不用改程式。
          </Text>
        )}
      </Stack>
      {term.stages && term.stages.length > 0 && <Stages term={term} />}
      <Values values={term.params} title="參數" />
      {others.length > 0 && (
        <Stack gap={4}>
          <Text size="sm" fw={600}>
            其他也會改到這一項的地方
          </Text>
          {others.map((place) => (
            <CodePlace key={`${place.file}:${place.line}`} place={place} />
          ))}
        </Stack>
      )}
      {term.code ? (
        <CodeBlock place={term.code} label="獎勵函數" />
      ) : (
        <Text size="sm">
          找不到獎勵函數 <Code>{term.function ?? '–'}</Code> 的程式碼，可能已經刪除或改名。
        </Text>
      )}
    </Stack>
  );
}

function Stages({ term }: { term: Pick<Term, 'stages'> }) {
  return (
    <Table maw={480}>
      <Table.Thead>
        <Table.Tr>
          <Table.Th className="nowrap">從第幾輪開始</Table.Th>
          <Table.Th>數值</Table.Th>
        </Table.Tr>
      </Table.Thead>
      <Table.Tbody>
        {term.stages!.map((stage) => (
          <Table.Tr key={stage.iteration}>
            <Table.Td>{formatNumber(stage.iteration)}</Table.Td>
            <Table.Td>{formatValue(stage.value)}</Table.Td>
          </Table.Tr>
        ))}
      </Table.Tbody>
    </Table>
  );
}

function Values({ values, title }: { values: Record<string, unknown>; title?: string }) {
  const entries = Object.entries(values);
  if (entries.length === 0) return null;
  return (
    <div>
      {title && (
        <Text size="sm" fw={600}>
          {title}
        </Text>
      )}
      <Table maw={640}>
        <Table.Tbody>
          {entries.map(([name, value]) => (
            <Table.Tr key={name}>
              <Table.Td c="dimmed" miw={150} style={{ overflowWrap: 'anywhere' }}>
                {name}
              </Table.Td>
              <Table.Td style={{ overflowWrap: 'anywhere' }}>{formatValue(value)}</Table.Td>
            </Table.Tr>
          ))}
        </Table.Tbody>
      </Table>
    </div>
  );
}

export function TermCard({ term, children }: { term: Term; children?: ReactNode }) {
  const setting = mainSetting(term);
  // A schedule is shown as a table instead of its raw parameters.
  const params = term.stages?.length ? {} : term.params;
  return (
    <Card withBorder p="sm">
      <Group gap="xs">
        <Text size="sm" fw={600}>
          {termTitle(term.name)}
        </Text>
        {termTitle(term.name) !== term.name && <TermNames name={term.name} />}
        {term.group && (
          <Badge size="xs" variant="light">
            {GROUPS[term.group] ?? term.group}
          </Badge>
        )}
        {term.mode && (
          <Badge size="xs" variant="light">
            {MODES[term.mode] ?? term.mode}
          </Badge>
        )}
      </Group>
      {termMeaning(term) && (
        <Text size="sm" c="dimmed">
          {termMeaning(term)}
        </Text>
      )}
      {children}
      {term.stages && term.stages.length > 0 && <Stages term={term} />}
      <Values values={params} />
      <Stack gap={2} mt="xs">
        {setting && <CodePlace place={setting} label="設定" />}
        {term.code && <CodePlace place={term.code} label="函式" />}
      </Stack>
    </Card>
  );
}
