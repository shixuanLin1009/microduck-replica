import {
  Accordion,
  Alert,
  Button,
  Group,
  NumberInput,
  SegmentedControl,
  Select,
  SimpleGrid,
  Stack,
  Switch,
  Table,
  Text,
  TextInput,
  Title,
} from '@mantine/core';
import { useForm } from '@mantine/form';
import { notifications } from '@mantine/notifications';
import { useEffect, useRef } from 'react';
import { useNavigate, useSearchParams } from 'react-router';

import {
  type EngineId,
  errorMessage,
  type Schemas,
  type TrainSettings,
  useCreateJob,
  useCurrentRecipe,
  useEngines,
  useJob,
  useRewardDefaults,
  useRun,
} from '../api/client';
import { Loaded, Section } from '../components/common';
import { taskLabel } from '../lib/runs';
import { formatTime } from '../lib/time';

type Engine = Schemas['EngineInfo'];
/** Mantine number fields hold text while they are empty or half typed, such as "-". */
type Field = number | string;
const toNumber = (value: Field) =>
  value === '' || !Number.isFinite(Number(value)) ? null : Number(value);

interface FormValues {
  engine: EngineId;
  task: string;
  name: string;
  num_envs: Field;
  max_iterations: Field;
  seed: Field;
  save_interval: Field;
  learning_rate: Field;
  mass_kg: Field;
  symmetry: boolean;
  backlash: boolean;
  watch: boolean;
  score: boolean;
  /** Only the terms that were edited. */
  reward_weights: Record<string, Field>;
}

const SMOKE = { num_envs: 64, max_iterations: 5, watch: false, score: false };

const ITERATIONS = 6000;
const ENVIRONMENTS = (task: string) => (task.includes('Rough') ? 16384 : 4096);

function startValues(engines: Engine[], from?: TrainSettings, checkpoint?: Schemas['RunDetail']): FormValues {
  const engine =
    engines.find((e) => e.id === (from?.engine ?? checkpoint?.summary.engine)) ??
    engines.find((e) => !e.problem) ??
    engines[0]!;
  const wanted = from?.task ?? checkpoint?.summary.task ?? '';
  const task = engine.tasks.some((t) => t.name === wanted) ? wanted : (engine.tasks[0]?.name ?? '');
  return {
    engine: engine.id,
    task,
    name: from?.name ?? (checkpoint ? `${checkpoint.summary.name} 接續` : ''),
    num_envs: from?.num_envs ?? ENVIRONMENTS(task),
    max_iterations: from?.max_iterations ?? ITERATIONS,
    seed: from?.seed ?? 42,
    save_interval: from?.save_interval ?? 250,
    learning_rate: from?.learning_rate ?? '',
    mass_kg: from?.mass_kg ?? '',
    symmetry: from?.symmetry ?? false,
    backlash: from?.backlash ?? false,
    watch: from?.watch ?? true,
    score: from?.score ?? true,
    reward_weights: from?.reward_weights ?? {},
  };
}

const options = (tasks: Engine['tasks']) => tasks.map((t) => ({ value: t.name, label: taskLabel(t) }));

const required = (value: Field) => (toNumber(value) === null ? '請填數字' : null);

export function NewJobPage() {
  const [search] = useSearchParams();
  const jobId = Number(search.get('job'));
  const runId = search.get('run');
  const engines = useEngines();
  const job = useJob(jobId, jobId > 0);
  const run = useRun(runId);
  const waiting = (jobId > 0 && !job.data) || (runId !== null && !run.data);

  return (
    <Stack maw={860}>
      <Title order={3}>新增訓練</Title>
      <Loaded
        query={{
          data: waiting ? undefined : engines.data,
          error: engines.error ?? job.error ?? run.error,
        }}
      >
        {(all) => (
          <JobForm
            key={search.toString()}
            engines={all}
            startsNew={!job.data && runId === null}
            initial={startValues(all, job.data?.settings, run.data)}
            checkpoint={
              runId !== null
                ? { run_id: runId, file: search.get('checkpoint') ?? '' }
                : (job.data?.settings.checkpoint ?? null)
            }
          />
        )}
      </Loaded>
    </Stack>
  );
}

function JobForm(props: {
  engines: Engine[];
  initial: FormValues;
  startsNew: boolean;
  checkpoint: Schemas['CheckpointRef'] | null;
}) {
  const { engines, initial, startsNew, checkpoint } = props;
  const navigate = useNavigate();
  const create = useCreateJob();
  const form = useForm<FormValues>({
    initialValues: initial,
    validate: {
      name: (value) => (value.trim() ? null : '請取一個名稱'),
      num_envs: required,
      max_iterations: required,
      seed: required,
      save_interval: required,
    },
  });
  const values = form.values;
  const engine = engines.find((e) => e.id === values.engine)!;
  const isaac = values.engine === 'isaaclab';
  const task = engine.tasks.find((t) => t.name === values.task);
  const walks = task?.walks ?? true;
  const recipe = useCurrentRecipe(values.engine, values.task || null);

  // A skill's own number of iterations, unless somebody entered another one.
  const planned = recipe.data?.agent.max_iterations;
  const suggested = useRef(startsNew ? initial.max_iterations : null);
  const { setFieldValue } = form;
  useEffect(() => {
    const wanted = walks ? ITERATIONS : planned;
    if (typeof wanted !== 'number' || wanted === suggested.current) return;
    if (values.max_iterations === suggested.current) {
      suggested.current = wanted;
      setFieldValue('max_iterations', wanted);
    }
  }, [walks, planned, values.max_iterations, setFieldValue]);

  const chooseTask = (task: string) =>
    form.setValues({ task, num_envs: ENVIRONMENTS(task), reward_weights: {} });

  const submit = (changes: Partial<TrainSettings> = {}) =>
    form.onSubmit((v) => {
      const settings: TrainSettings = {
        ...v,
        name: v.name.trim(),
        num_envs: Number(v.num_envs),
        max_iterations: Number(v.max_iterations),
        seed: Number(v.seed),
        save_interval: Number(v.save_interval),
        learning_rate: toNumber(v.learning_rate),
        mass_kg: toNumber(v.mass_kg),
        symmetry: isaac && walks && v.symmetry,
        backlash: isaac && walks && v.backlash,
        checkpoint,
        reward_weights: Object.fromEntries(
          Object.entries(v.reward_weights).flatMap(([term, value]) => {
            const weight = toNumber(value);
            return weight === null ? [] : [[term, weight]];
          }),
        ),
        ...changes,
      };
      create.mutate(settings, {
        onSuccess: (job) => navigate(`/jobs/${job.id}`),
        onError: (error) =>
          notifications.show({ color: 'red', title: '無法建立', message: errorMessage(error) }),
      });
    })();

  return (
    <form
      onSubmit={(event) => {
        event.preventDefault();
        submit();
      }}
    >
      <Stack>
        {checkpoint && (
          <Alert title={`從 ${checkpoint.file} 接續`}>
            {checkpoint.run_id.split('~').at(-1)}。下面的訓練輪數是要再多練的輪數。
          </Alert>
        )}
        <Section title="訓練什麼">
          <Stack>
            <SegmentedControl
              aria-label="訓練框架"
              data={engines.map((e) => ({ value: e.id, label: e.label }))}
              value={values.engine}
              disabled={checkpoint !== null}
              onChange={(id) => {
                const next = engines.find((e) => e.id === id)!;
                form.setFieldValue('engine', next.id);
                chooseTask(next.tasks[0]?.name ?? '');
              }}
            />
            {engine.problem && <Alert color="red">{engine.problem}</Alert>}
            <Select
              label="任務"
              description={task?.checkout && `程式碼在 ${task.checkout}`}
              data={[
                { group: '走路', items: options(engine.tasks.filter((t) => t.walks)) },
                { group: '其他技能', items: options(engine.tasks.filter((t) => !t.walks)) },
              ].filter((group) => group.items.length > 0)}
              searchable
              value={values.task}
              onChange={(task) => task && chooseTask(task)}
              allowDeselect={false}
            />
            <TextInput
              label="名稱"
              description="會出現在訓練紀錄裡；英文和數字也會用在資料夾名稱"
              placeholder="例如 ft_flat_airtime_1.5"
              maxLength={60}
              {...form.getInputProps('name')}
            />
          </Stack>
        </Section>
        <Section title="規模">
          <SimpleGrid cols={{ base: 1, xs: 2 }}>
            <NumberInput
              label="同時模擬的環境數"
              min={16}
              max={65536}
              step={isaac ? 1024 : 4}
              allowDecimal={false}
              thousandSeparator=","
              {...form.getInputProps('num_envs')}
            />
            <NumberInput
              label="訓練輪數"
              description={typeof planned === 'number' && `這個任務的預設是 ${planned.toLocaleString()} 輪`}
              min={1}
              max={200000}
              step={1000}
              allowDecimal={false}
              thousandSeparator=","
              {...form.getInputProps('max_iterations')}
            />
          </SimpleGrid>
        </Section>
        <Section title="看成果">
          <Stack>
            {isaac && (
              <Switch
                label="訓練時播放畫面"
                description="在另一個模擬裡播放最新的檢查點，會多用一些電腦資源"
                {...form.getInputProps('watch', { type: 'checkbox' })}
              />
            )}
            <Switch
              label="訓練結束後自動評估"
              description={
                walks ? '測試有沒有照指令走，以及被推會不會跌倒，並錄下動作' : '讓 256 隻機器人各做一次這個動作，算成功的比例，並錄下動作'
              }
              {...form.getInputProps('score', { type: 'checkbox' })}
            />
          </Stack>
        </Section>
        <Accordion variant="contained" multiple>
          <Accordion.Item value="rewards">
            <Accordion.Control>
              獎勵權重
              {Object.keys(values.reward_weights).length > 0 &&
                `（改了 ${Object.keys(values.reward_weights).length} 項）`}
            </Accordion.Control>
            <Accordion.Panel>
              <RewardTable
                engine={values.engine}
                task={values.task}
                edited={values.reward_weights}
                onChange={(next) => form.setFieldValue('reward_weights', next)}
              />
            </Accordion.Panel>
          </Accordion.Item>
          <Accordion.Item value="more">
            <Accordion.Control>更多設定</Accordion.Control>
            <Accordion.Panel>
              <Stack>
                <SimpleGrid cols={{ base: 1, xs: 2 }}>
                  <NumberInput
                    label="學習率"
                    placeholder="任務預設"
                    min={0.000001}
                    max={0.01}
                    step={0.0001}
                    decimalScale={6}
                    {...form.getInputProps('learning_rate')}
                  />
                  <NumberInput
                    label="整機重量（kg）"
                    placeholder="任務預設"
                    min={0.3}
                    max={2}
                    step={0.01}
                    decimalScale={3}
                    disabled={!values.task.includes('HD1910')}
                    {...form.getInputProps('mass_kg')}
                  />
                  <NumberInput
                    label="每幾輪存一次檢查點"
                    min={1}
                    max={10000}
                    step={50}
                    allowDecimal={false}
                    {...form.getInputProps('save_interval')}
                  />
                  <NumberInput
                    label="亂數種子"
                    min={0}
                    max={2147483647}
                    allowDecimal={false}
                    {...form.getInputProps('seed')}
                  />
                </SimpleGrid>
                {isaac && walks && (
                  <>
                    <Switch
                      label="左右對稱訓練"
                      description="讓左右腳學到相同的動作"
                      {...form.getInputProps('symmetry', { type: 'checkbox' })}
                    />
                    <Switch
                      label="齒隙模型"
                      description="模擬舵機齒輪 ±1° 的空隙"
                      {...form.getInputProps('backlash', { type: 'checkbox' })}
                    />
                  </>
                )}
              </Stack>
            </Accordion.Panel>
          </Accordion.Item>
        </Accordion>
        <Group justify="flex-end">
          <Button
            variant="default"
            disabled={engine.problem !== null}
            loading={create.isPending}
            onClick={() => submit({ ...SMOKE, name: `${values.name.trim().slice(0, 54)} smoke` })}
          >
            先試跑（64 環境、5 輪）
          </Button>
          <Button type="submit" disabled={engine.problem !== null} loading={create.isPending}>
            開始訓練
          </Button>
        </Group>
      </Stack>
    </form>
  );
}

function RewardTable(props: {
  engine: EngineId;
  task: string;
  edited: Record<string, Field>;
  onChange: (next: Record<string, Field>) => void;
}) {
  const { edited, onChange } = props;
  const query = useRewardDefaults(props.engine, props.task);
  const { data: recipe, isLoading: reading } = useCurrentRecipe(props.engine, props.task || null);
  const inCode = recipe?.rewards.map(({ name, weight, stages }) => ({ name, weight, scheduled: stages.length > 0 }));
  return (
    <Loaded query={query}>
      {({ terms: recorded, run_name, run_started_at }) => {
        const terms = inCode ?? recorded;
        return terms.length === 0 ? (
          <Text size="sm" c="dimmed">
            {reading ? '正在讀取程式碼裡的權重。' : '讀不到這個任務目前的權重。'}
          </Text>
        ) : (
          <>
            <Text size="sm" c="dimmed" mb="xs">
              {inCode
                ? '參考值是目前程式碼裡的權重。只有你改動的項目會送出。'
                : `參考值來自 ${formatTime(run_started_at)} 的「${run_name}」。如果之後改過程式，實際預設值可能不同；只有你改動的項目會送出。`}
            </Text>
            <Table>
              <Table.Tbody>
                {terms.map((term) => (
                  <Table.Tr key={term.name}>
                    <Table.Td>
                      <Text size="sm" fw={term.name in edited ? 700 : 400}>
                        {term.name}
                      </Text>
                      {term.scheduled && (
                        <Text size="xs" c="dimmed">
                          訓練中會自動調整，不能在這裡改
                        </Text>
                      )}
                    </Table.Td>
                    <Table.Td w={160}>
                      <NumberInput
                        aria-label={`${term.name} 權重`}
                        size="xs"
                        min={-1000}
                        max={1000}
                        step={0.1}
                        placeholder={String(term.weight)}
                        disabled={term.scheduled}
                        value={edited[term.name] ?? term.weight}
                        onChange={(value) => {
                          const { [term.name]: _, ...rest } = edited;
                          onChange(value === term.weight ? rest : { ...rest, [term.name]: value });
                        }}
                      />
                    </Table.Td>
                  </Table.Tr>
                ))}
              </Table.Tbody>
            </Table>
          </>
        );
      }}
    </Loaded>
  );
}
