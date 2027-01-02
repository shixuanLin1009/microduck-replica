import { ActionIcon, Button, Group, Loader, Select, Text, Tooltip } from '@mantine/core';
import { type HotkeyItem, useHotkeys, useMediaQuery, useWindowEvent } from '@mantine/hooks';
import {
  IconAdjustments,
  IconChartLine,
  IconClipboardCheck,
  IconCode,
  IconDeviceGamepad2,
  IconListDetails,
} from '@tabler/icons-react';
import { useEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { Link, useNavigate, useOutletContext, useSearchParams } from 'react-router';

import {
  isActive,
  type Schemas,
  type Score,
  useAddScore,
  useCloseViewer,
  useEngines,
  useJobs,
  useMotion,
  useOpenViewer,
  useRunRecipe,
  useRuns,
  useScores,
  useViewer,
} from '../../api/client';
import { jointsOf } from '../../lib/anatomy';
import { scoreMotion } from '../../lib/motion';
import { Playback } from '../../lib/playback';
import { taskCode, taskTitle } from '../../lib/runs';
import { isWalking, sortTests } from '../../lib/tests';
import { formatTime } from '../../lib/time';
import { FrameworkBadge, Loaded, PhysicsBadge, showError, SimulatorBadge } from '../common';
import { RunCharts } from '../RunCharts';
import { SavedCode } from '../SavedCode';
import { DuckView } from './DuckView';
import { LiveView } from './LiveView';
import { type Layer, LogicPanel, layerTerms } from './LogicPanel';
import { ScoreList } from './ScoreList';
import { SettingsPanel } from './SettingsPanel';

const TABS = [
  { id: 'score', label: '評估', icon: IconClipboardCheck, width: 400 },
  { id: 'charts', label: '曲線', icon: IconChartLine, width: 440 },
  { id: 'logic', label: '訓練邏輯', icon: IconListDetails, width: 400 },
  { id: 'code', label: '程式碼', icon: IconCode, width: 560 },
  { id: 'settings', label: '設定', icon: IconAdjustments, width: 560 },
] as const;
type TabId = (typeof TABS)[number]['id'];
const RAIL = 92;

/** What the page needs to know about recording a checkpoint. */
export interface Recording {
  score: Score | undefined;
  busy: boolean;
  /** Undefined while it is not clear which task the run belongs to. */
  start: (() => void) | undefined;
  starting: boolean;
  tasks: string[];
  task: string | null;
  /** Whether a new training can use this task. Skills may only exist in another checkout. */
  trainable: boolean;
  /** Only for a run that does not say which task it is. */
  setTask: ((task: string | null) => void) | undefined;
}

/** One training: the robot walking, with its data beside it. */
export function RunWorkspace({ detail }: { detail: Schemas['RunDetail'] }) {
  const { summary, checkpoints } = detail;
  const [search, setSearch] = useSearchParams();
  const set = (values: Record<string, string | null>) =>
    setSearch(
      (old) => {
        for (const [key, value] of Object.entries(values)) {
          if (value === null) old.delete(key);
          else old.set(key, value);
        }
        return old;
      },
      { replace: true },
    );
  const phone = useMediaQuery('(max-width: 51.25em)', undefined, { getInitialValueInEffect: false });

  const { data: jobs } = useJobs();
  const job = jobs?.find((j) => j.run_id === summary.id);
  const training = job !== undefined && isActive(job);
  const recipe = useRunRecipe(summary.id, training);
  const scores = useScores();
  const own = (scores.data ?? []).filter((s) => s.settings.checkpoint.run_id === summary.id);

  const wanted = search.get('checkpoint');
  const recorded = checkpoints.find((c) =>
    own.some((s) => s.settings.checkpoint.file === c.file && s.motions.length > 0),
  );
  const checkpoint =
    checkpoints.find((c) => c.file === wanted) ?? recorded ?? checkpoints[0] ?? null;
  const iteration = checkpoint?.iteration ?? 0;
  const recording = useRecording(summary, checkpoint?.file ?? null, own, recipe.data?.task, recipe.data?.task_guessed ?? false);

  const tests = sortTests(recording.score?.motions ?? []);
  const wantedTest = search.get('test') ?? 'forward_fast';
  const test = tests.includes(wantedTest) ? wantedTest : (tests[0] ?? null);
  const shownScore = own.find((s) => s.settings.checkpoint.file === checkpoint?.file);
  const motion =
    useMotion(
      summary.id,
      checkpoint?.file ?? null,
      test,
      shownScore?.result_created_at ?? shownScore?.created_at,
    ).data ?? null;
  const playback = useMemo(() => motion && new Playback(motion.poses.length, motion.fps), [motion]);
  const points = useMemo(
    () => (motion && recipe.data ? scoreMotion(motion, recipe.data, iteration) : null),
    [motion, recipe.data, iteration],
  );

  const tab = TABS.find((t) => t.id === search.get('tab')) ?? TABS.find((t) => t.id === (training ? 'charts' : 'logic'))!;
  const [shut, setShut] = useState(false);
  const [layer, setLayer] = useState<Layer>('rewards');
  const [picked, setPicked] = useState<string | null>(null);
  const [hovered, setHovered] = useState<string | null>(null);
  const [joint, setJoint] = useState<string | null>(null);
  const [overJoint, setOverJoint] = useState<string | null>(null);
  const showTab = (id: TabId) => {
    if (id === tab.id && !phone) return setShut(!shut);
    setShut(false);
    setPicked(null);
    setHovered(null);
    set({ tab: id });
  };
  const pick = (id: string | null) => {
    setHovered(null);
    setPicked(id === picked ? null : id);
    setJoint(null);
    setOverJoint(null);
  };
  const terms = recipe.data && tab.id === 'logic' ? layerTerms(recipe.data, layer) : [];
  const marked = hovered ?? picked;
  // The only term of a list needs no choice to be shown on the robot.
  const shown = terms.find((term) => term.name === marked) ?? (terms.length === 1 ? terms[0] : undefined);
  const joints = shown ? jointsOf(shown) : [];
  const pickJoint = (name: string) => {
    if (!picked && shown) setPicked(shown.name);
    setJoint(name === joint && picked ? null : name);
  };

  const panel = useRef<HTMLElement>(null);
  useEffect(() => {
    if (!picked) return;
    // The explanation starts at the top, also when the term was far down in the list.
    panel.current!.scrollTop = 0;
    if (phone) panel.current!.scrollIntoView();
  }, [picked, phone]);

  const viewer = useViewer();
  const view = viewer.data?.settings.checkpoint.run_id === summary.id ? viewer.data : null;
  const [wantsLive, setLive] = useState<boolean | null>(null);
  // While it is training, the simulation that walks along with it is the best picture.
  const live = view !== null && (wantsLive ?? (training && view.settings.follow));

  const onSpace = (event: KeyboardEvent) => {
    // On a button or a link, the space bar presses it.
    if (live || (event.target as Element).closest('button, a')) return;
    event.preventDefault();
    playback?.toggle();
  };
  useHotkeys([
    ...TABS.map(({ id }, i): HotkeyItem => [String(i + 1), () => showTab(id)]),
    ['Space', onSpace, { preventDefault: false }],
  ]);
  // Not a hotkey: a tooltip that is open on the focused button keeps Escape to itself.
  useWindowEvent(
    'keydown',
    (event) => {
      if (event.key === 'Escape' && !(event.target as Element).closest('input, textarea, select')) setPicked(null);
    },
    { capture: true },
  );

  const pickCheckpoint = (iteration: number) => {
    if (checkpoints.length === 0) return;
    const nearest = checkpoints.reduce((best, c) =>
      Math.abs(c.iteration - iteration) < Math.abs(best.iteration - iteration) ? c : best,
    );
    if (nearest.file !== checkpoint?.file) set({ checkpoint: nearest.file });
  };
  // Keeps the charts from redrawing when a poll returns the same tags.
  const tagKey = detail.tags.join('\n');
  const chartRuns = useMemo(
    () => [{ id: summary.id, name: summary.name, tags: tagKey ? tagKey.split('\n') : [] }],
    [summary.id, summary.name, tagKey],
  );

  const panels: Record<TabId, () => React.ReactNode> = {
    score: () => (
      <ScoreList
        recording={recording}
        test={live ? null : test}
        onTest={(name) => {
          set({ test: name });
          setLive(false); // the simulation stays open, and 即時操控 leads back to it
        }}
      />
    ),
    charts: () => (
      <RunCharts
        runs={chartRuns}
        live={training}
        marker={checkpoint?.iteration}
        onPick={pickCheckpoint}
      />
    ),
    logic: () => (
      <Loaded query={recipe}>
        {(data) => (
          <LogicPanel
            recipe={data}
            engine={summary.engine}
            iteration={iteration}
            layer={layer}
            onLayer={(value) => {
              setLayer(value);
              if (picked) pick(null);
            }}
            picked={picked}
            marked={marked}
            onPick={pick}
            onHover={setHovered}
            joint={overJoint ?? joint}
            onJoint={pickJoint}
            onJointHover={setOverJoint}
            // The recording stands still behind the live simulation.
            scores={live ? null : points}
            playback={live ? null : playback}
            live={live}
          />
        )}
      </Loaded>
    ),
    code: () => <SavedCode run={summary} />,
    settings: () => <SettingsPanel detail={detail} job={job} />,
  };

  return (
    <div className="run">
      <HeaderBar
        summary={summary}
        checkpoints={checkpoints}
        checkpoint={checkpoint}
        scores={own}
        onCheckpoint={(file) => set({ checkpoint: file })}
        live={live}
        onLive={setLive}
        task={recording.task}
        trainable={recording.trainable}
        training={training}
        phone={phone ?? false}
      />
      {live ? (
        <LiveView view={view} left={shut || phone ? RAIL : RAIL + tab.width} />
      ) : (
        <DuckView
          insetLeft={phone ? 0 : shut ? RAIL : RAIL + tab.width}
          motion={motion}
          playback={playback}
          scores={points}
          tests={tests}
          test={test}
          onTest={(name) => set({ test: name })}
          terms={terms}
          picked={picked}
          marked={marked ?? (overJoint && shown ? shown.name : null)}
          joints={joints}
          joint={overJoint ?? joint}
          onJoint={pickJoint}
          onJointHover={setOverJoint}
          onPick={(id) => {
            if (id && tab.id !== 'logic') return showTab('logic');
            if (id !== picked) pick(id);
          }}
          onHover={setHovered}
          showCommand={tab.id === 'score' && isWalking(recording.task ?? 'Any-Velocity')}
          recording={checkpoint ? recording : null}
          filmOf={[summary.name, `第${iteration}輪`]}
        />
      )}
      <nav className="run-rail" aria-label="這筆訓練的資料">
        {TABS.map(({ id, label, icon: Icon }) => (
          <button
            key={id}
            type="button"
            aria-current={id === tab.id}
            aria-expanded={id === tab.id && !shut}
            onClick={() => showTab(id)}
          >
            <Icon size={22} stroke={1.6} />
            {label}
          </button>
        ))}
        <i
          className="run-rail-mark"
          style={{ '--place': TABS.findIndex((t) => t.id === tab.id) } as React.CSSProperties}
        />
      </nav>
      <section
        ref={panel}
        className="run-panel"
        aria-label={tab.label}
        data-shut={shut && !phone}
        inert={shut && !phone}
        style={phone ? undefined : { width: tab.width }}
      >
        <div key={tab.id} className="run-panel-body">
          {/* The header of a phone has no room for it. */}
          {phone && tab.id !== 'settings' && (
            <Group gap="xs" mb="sm">
              <Text size="sm">{taskTitle(summary)}</Text>
              <FrameworkBadge engine={summary.engine} name={summary.name} />
              <SimulatorBadge world={summary.world} />
              <PhysicsBadge world={summary.world} />
            </Group>
          )}
          {panels[tab.id]()}
        </div>
      </section>
    </div>
  );
}

function useRecording(
  run: Schemas['RunSummary'],
  file: string | null,
  scores: Score[],
  guess: string | null | undefined,
  guessed: boolean,
): Recording {
  const engines = useEngines();
  const add = useAddScore();
  const [chosen, setTask] = useState<string | null>(null);
  const tasks = engines.data?.find((e) => e.id === run.engine)?.tasks.map((t) => t.name) ?? [];
  // mjlab does not record the task of a run that was started in a terminal, but the code that
  // trained it tells, and so does a test.
  const known = run.task ?? (guessed ? null : guess) ?? scores[0]?.settings.task;
  const task = known ?? chosen ?? guess ?? null;
  const choices = guess && !tasks.includes(guess) ? [guess, ...tasks] : tasks;
  const score = scores.find((s) => s.settings.checkpoint.file === file);
  const start = () =>
    add.mutate(
      { checkpoint: { run_id: run.id, file: file! }, task: task! },
      { onError: showError('評估') },
    );
  return {
    score,
    busy: score?.status === 'queued' || score?.status === 'running',
    start: file && task ? start : undefined,
    starting: add.isPending,
    tasks: choices,
    task,
    trainable: task !== null && tasks.includes(task),
    setTask: known ? undefined : setTask,
  };
}

function HeaderBar(props: {
  summary: Schemas['RunSummary'];
  checkpoints: Schemas['RunDetail']['checkpoints'];
  checkpoint: Schemas['RunDetail']['checkpoints'][number] | null;
  scores: Score[];
  onCheckpoint: (file: string) => void;
  live: boolean;
  onLive: (live: boolean) => void;
  task: string | null;
  trainable: boolean;
  training: boolean;
  phone: boolean;
}) {
  const { summary, checkpoints, checkpoint, scores, live, onLive, task, phone } = props;
  const slot = useOutletContext<HTMLElement | null>();
  const navigate = useNavigate();
  const runs = useRuns();
  const viewer = useViewer();
  const open = useOpenViewer();
  const close = useCloseViewer();
  const recorded = new Set(
    scores.filter((s) => s.motions.length > 0).map((s) => s.settings.checkpoint.file),
  );
  const byId = new Map((runs.data ?? [summary]).filter((run) => !run.hidden || run.id === summary.id).map((run) => [run.id, run]));
  if (!slot) return null;

  const startLive = () => {
    const current = viewer.data;
    // The newest checkpoint of a training moves on by itself.
    const follow = props.training && checkpoint === checkpoints[0];
    const same =
      current?.settings.checkpoint.run_id === summary.id &&
      (follow ? current.settings.follow : current.settings.checkpoint.file === checkpoint!.file);
    if (same && current.status !== 'failed') return onLive(true); // someone has it open already
    open.mutate(
      { checkpoint: { run_id: summary.id, file: checkpoint!.file }, task: task!, follow },
      // Not earlier: until then the picture would be of the simulation that this one replaces.
      { onSuccess: () => onLive(true), onError: showError('即時操控') },
    );
  };
  const stopLive = () => {
    onLive(false);
    close.mutate(undefined, { onError: showError('即時操控') });
  };
  // Until a simulation has closed, the page still believes that it is open.
  const busy = open.isPending || close.isPending;
  const other = viewer.data && viewer.data.settings.checkpoint.run_id !== summary.id;
  const liveHint = !checkpoint
    ? '還沒有檢查點'
    : !task
      ? '請先在「評估」選擇任務'
      : `${isWalking(task) ? '開啟模擬，可以叫它走、推它、丟球。' : '開啟模擬，看它重複做這個動作。'}${other ? '會關掉目前打開的另一個模擬。' : ''}`;

  return createPortal(
    <Group gap="xs" wrap="nowrap" style={{ flex: 1, minWidth: 0 }}>
      <Select
        aria-label="訓練紀錄"
        searchable
        allowDeselect={false}
        value={summary.id}
        data={[...byId.values()].map((run) => ({ value: run.id, label: run.name }))}
        onChange={(id) => id && navigate(`/runs/${id}`)}
        style={{ flex: '0 1 320px', minWidth: 90 }}
        comboboxProps={{ width: 340, position: 'bottom-start' }}
        maxDropdownHeight={420}
        renderOption={({ option }) => {
          const run = byId.get(option.value)!;
          return (
            <div>
              <Group gap="xs" wrap="nowrap" justify="space-between">
                <Text size="sm" style={{ minWidth: 0, overflowWrap: 'anywhere' }}>
                  {run.name}
                </Text>
                <FrameworkBadge engine={run.engine} name={run.name} />
              </Group>
              {/* Many runs share a name, such as those of the different skills. */}
              <Text size="xs" c="dimmed" style={{ overflowWrap: 'anywhere' }}>
                {taskTitle(run)}・{taskCode(run)}
              </Text>
              <Text size="xs" c="dimmed">
                {run.iteration?.toLocaleString('en-US') ?? '–'} 輪・{formatTime(run.updated_at)}
              </Text>
            </div>
          );
        }}
      />
      {!phone && (
        <Group gap={6} wrap="nowrap" style={{ flexShrink: 0 }}>
          <FrameworkBadge engine={summary.engine} name={summary.name} />
          <Group gap={6} wrap="nowrap" visibleFrom="lg">
            <SimulatorBadge world={summary.world} />
            <PhysicsBadge world={summary.world} />
          </Group>
        </Group>
      )}
      {checkpoint && (
        <Select
          aria-label="檢查點"
          allowDeselect={false}
          value={checkpoint.file}
          data={checkpoints.map((c) => ({
            value: c.file,
            label: `第 ${c.iteration.toLocaleString('en-US')} 輪`,
          }))}
          onChange={(file) => file && props.onCheckpoint(file)}
          style={{ flex: '0 0 auto', width: phone ? 134 : 150 }}
          comboboxProps={{ width: 220, position: 'bottom-start' }}
          renderOption={({ option }) => (
            <Group justify="space-between" w="100%" wrap="nowrap">
              <Text size="sm">{option.label}</Text>
              {recorded.has(option.value) && (
                <Text size="xs" c="dimmed">
                  已錄動作
                </Text>
              )}
            </Group>
          )}
        />
      )}
      <span style={{ flex: 1 }} />
      {checkpoint && props.trainable && (
        <Button
          component={Link}
          to={`/new?${new URLSearchParams({
            run: summary.id,
            checkpoint: checkpoint.file,
            ...(task ? { task } : {}),
          })}`}
          variant="default"
          size="xs"
          visibleFrom="md"
          style={{ flexShrink: 0 }}
        >
          從這裡接續
        </Button>
      )}
      {phone ? (
        <ActionIcon
          size="lg"
          aria-label={live ? '結束操控' : '即時操控'}
          color={live ? 'red' : undefined}
          disabled={busy || (!live && (!checkpoint || !task))}
          onClick={live ? stopLive : startLive}
        >
          {busy ? <Loader size="xs" color="white" /> : <IconDeviceGamepad2 size={20} />}
        </ActionIcon>
      ) : live ? (
        <Button size="xs" color="red" style={{ flexShrink: 0 }} onClick={stopLive} loading={close.isPending}>
          結束操控
        </Button>
      ) : (
        <Tooltip label={liveHint} multiline maw={260}>
          <Button
            size="xs"
            style={{ flexShrink: 0 }}
            leftSection={<IconDeviceGamepad2 size={16} />}
            data-disabled={!checkpoint || !task || undefined}
            onClick={() => checkpoint && task && startLive()}
            loading={busy}
          >
            即時操控
          </Button>
        </Tooltip>
      )}
    </Group>,
    slot,
  );
}
