import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import createClient from 'openapi-fetch';

import type { components, paths } from './schema';

export type Schemas = components['schemas'];
export type Job = Schemas['JobView'];
export type Run = Schemas['RunSummary'];
export type TrainSettings = Schemas['TrainSettings'];
export type EngineId = TrainSettings['engine'];
export type MetricSeries = Schemas['MetricSeries'];

const client = createClient<paths>();

/** Turns the backend's error body into a readable message. */
export function errorMessage(error: unknown): string {
  if (error instanceof Error) return error.message;
  const detail = (error as { detail?: unknown } | undefined)?.detail;
  if (typeof detail === 'string') return detail;
  if (Array.isArray(detail)) {
    return detail.map((d) => `${(d.loc ?? []).slice(1).join('.')}：${d.msg}`).join('；');
  }
  return '後端沒有回應';
}

async function unwrap<T>(request: Promise<{ data?: T; error?: unknown }>): Promise<T> {
  const { data, error } = await request;
  if (data === undefined) throw new Error(errorMessage(error));
  return data;
}

export const isActive = (job: Job) => job.status === 'running' || job.status === 'stopping';

export const useEngines = () =>
  useQuery({ queryKey: ['engines'], queryFn: () => unwrap(client.GET('/api/engines')) });

/** Folders that an Isaac Lab training can go into. */
export const useExperiments = () =>
  useQuery({ queryKey: ['experiments'], queryFn: () => unwrap(client.GET('/api/experiments')) });

export const useSystem = () =>
  useQuery({
    queryKey: ['system'],
    queryFn: () => unwrap(client.GET('/api/system')),
    refetchInterval: 3000,
  });

export const useJobs = () =>
  useQuery({
    queryKey: ['jobs'],
    queryFn: () => unwrap(client.GET('/api/jobs')),
    refetchInterval: 2000,
  });

export const useJob = (id: number, enabled = true) =>
  useQuery({
    queryKey: ['jobs', id],
    queryFn: () => unwrap(client.GET('/api/jobs/{job_id}', { params: { path: { job_id: id } } })),
    enabled,
    refetchInterval: 2000,
  });

export const useRuns = () =>
  useQuery({
    queryKey: ['runs'],
    queryFn: () => unwrap(client.GET('/api/runs')),
    refetchInterval: 10_000,
  });

export const fetchRun = (id: string) =>
  unwrap(client.GET('/api/runs/{run_id}', { params: { path: { run_id: id } } }));

export const useRun = (id: string | null | undefined, live = false) =>
  useQuery({
    queryKey: ['runs', id],
    queryFn: () => fetchRun(id!),
    enabled: Boolean(id),
    refetchInterval: live ? 4000 : false,
  });

export const fetchMetrics = (id: string, tags: string[]) =>
  unwrap(
    client.GET('/api/runs/{run_id}/metrics', {
      params: { path: { run_id: id }, query: { tag: tags } },
    }),
  );

export const useContinuation = (id: string | null) =>
  useQuery({
    queryKey: ['runs', id, 'continuation'],
    queryFn: () =>
      unwrap(
        client.GET('/api/runs/{run_id}/continuation', { params: { path: { run_id: id! } } }),
      ),
    enabled: id !== null,
    // The form takes its values once, so wait for a fresh answer.
    gcTime: 0,
  });

export function useCurrentRecipe(engine: EngineId, task: string | null) {
  const { data: engines } = useEngines();
  // A skill may only exist in another checkout, whose settings cannot be read from here.
  const known = engines?.find((e) => e.id === engine)?.tasks.some((t) => t.name === task) ?? false;
  return useQuery({
    queryKey: ['recipe', engine, task],
    queryFn: () => unwrap(client.GET('/api/recipe', { params: { query: { engine, task: task! } } })),
    enabled: known,
    retry: false,
  });
}

export const useRunRecipe = (id: string, live = false) =>
  useQuery({
    queryKey: ['runs', id, 'recipe'],
    queryFn: () =>
      unwrap(client.GET('/api/runs/{run_id}/recipe', { params: { path: { run_id: id } } })),
    refetchInterval: live ? 15_000 : false,
  });

export const useCurrentEnvironment = (engine: EngineId, task: string) =>
  useQuery({
    queryKey: ['environment', engine, task],
    queryFn: () => unwrap(client.GET('/api/environment', { params: { query: { engine, task } } })),
    retry: false,
  });

export const useRunEnvironment = (id: string) =>
  useQuery({
    queryKey: ['runs', id, 'environment'],
    queryFn: () =>
      unwrap(client.GET('/api/runs/{run_id}/environment', { params: { path: { run_id: id } } })),
  });

export const useRunCode = (id: string) =>
  useQuery({
    queryKey: ['runs', id, 'code'],
    queryFn: () =>
      unwrap(client.GET('/api/runs/{run_id}/code', { params: { path: { run_id: id } } })),
  });

export const useSavedFile = (id: string, name: string) =>
  useQuery({
    queryKey: ['runs', id, 'code', name],
    queryFn: () =>
      unwrap(
        client.GET('/api/runs/{run_id}/code/file', {
          params: { path: { run_id: id }, query: { name } },
        }),
      ),
    staleTime: Infinity,
  });

export const useChanges = (before: string, after: string | null) =>
  useQuery({
    queryKey: ['runs', before, 'changes', after],
    queryFn: () =>
      unwrap(
        client.GET('/api/runs/{run_id}/changes', {
          params: { path: { run_id: before }, query: { after } },
        }),
      ),
  });

export const fetchLog = (id: number, offset: number | undefined) =>
  unwrap(
    client.GET('/api/jobs/{job_id}/log', {
      params: { path: { job_id: id }, query: { offset } },
    }),
  );

export function useCreateJob() {
  const queries = useQueryClient();
  return useMutation({
    mutationFn: (body: TrainSettings) => unwrap(client.POST('/api/jobs', { body })),
    onSuccess: () => {
      void queries.invalidateQueries({ queryKey: ['experiments'] });
      return queries.invalidateQueries({ queryKey: ['jobs'] });
    },
  });
}

/** One request per run, so that one that is still training does not hold up the others. */
function useChangeRuns<T>(change: (variables: T) => Promise<{ error?: unknown }>[]) {
  const queries = useQueryClient();
  return useMutation({
    mutationFn: async (variables: T) => {
      const answers = await Promise.all(change(variables));
      const failed = answers.flatMap(({ error }) => (error === undefined ? [] : [errorMessage(error)]));
      if (failed.length > 0) throw new Error([...new Set(failed)].join('；'));
    },
    onSettled: () => queries.invalidateQueries({ queryKey: ['runs'], exact: true }),
  });
}

export const useHideRuns = () =>
  useChangeRuns(({ ids, hidden }: { ids: string[]; hidden: boolean }) =>
    ids.map((id) =>
      client.PATCH('/api/runs/{run_id}', { params: { path: { run_id: id } }, body: { hidden } }),
    ),
  );

export const useDeleteRuns = () =>
  useChangeRuns((ids: string[]) =>
    ids.map((id) => client.DELETE('/api/runs/{run_id}', { params: { path: { run_id: id } } })),
  );

export function useStopJob() {
  const queries = useQueryClient();
  return useMutation({
    mutationFn: (id: number) =>
      unwrap(client.POST('/api/jobs/{job_id}/stop', { params: { path: { job_id: id } } })),
    onSuccess: () => queries.invalidateQueries({ queryKey: ['jobs'] }),
  });
}

export type ViewerSettings = Schemas['ViewerSettings'];
export type RobotCommand = NonNullable<
  paths['/api/viewer/command']['post']['requestBody']
>['content']['application/json'];
export type Part = Schemas['Part'];

export const useViewer = () =>
  useQuery({
    queryKey: ['viewer'],
    queryFn: async () => {
      const { data, error } = await client.GET('/api/viewer');
      if (error) throw new Error(errorMessage(error));
      return data ?? null;
    },
    refetchInterval: (query) => (query.state.data?.robot ? 500 : 2000),
  });

export type View = NonNullable<ReturnType<typeof useViewer>['data']>;
export type RobotStatus = NonNullable<View['robot']>;

export function useOpenViewer() {
  const queries = useQueryClient();
  return useMutation({
    mutationFn: (body: ViewerSettings) => unwrap(client.POST('/api/viewer', { body })),
    onSuccess: async (view) => {
      await queries.cancelQueries({ queryKey: ['viewer'] });
      queries.setQueryData(['viewer'], view);
    },
    onSettled: () => queries.invalidateQueries({ queryKey: ['viewer'] }),
  });
}

export function useCloseViewer() {
  const queries = useQueryClient();
  return useMutation({
    mutationFn: async () => {
      const { error } = await client.POST('/api/viewer/close');
      if (error) throw new Error(errorMessage(error));
    },
    // An answer from before the view closed must not bring it back.
    onSuccess: async () => {
      await queries.cancelQueries({ queryKey: ['viewer'] });
      queries.setQueryData(['viewer'], null);
    },
    onSettled: () => queries.invalidateQueries({ queryKey: ['viewer'] }),
  });
}

export const useSendCommand = () =>
  useMutation({
    mutationFn: async (body: RobotCommand) => {
      const { error } = await client.POST('/api/viewer/command', { body });
      if (error) throw new Error(errorMessage(error));
    },
  });

export const useScores = () =>
  useQuery({
    queryKey: ['scores'],
    queryFn: () => unwrap(client.GET('/api/scores')),
    refetchInterval: 4000,
  });

export type Score = NonNullable<ReturnType<typeof useScores>['data']>[number];

export function useAddScore() {
  const queries = useQueryClient();
  return useMutation({
    mutationFn: (body: Schemas['ScoreSettings']) => unwrap(client.POST('/api/scores', { body })),
    // Earlier recordings stay until the new test succeeds. Their query key changes with the result.
    onSuccess: () => queries.invalidateQueries({ queryKey: ['scores'], exact: true }),
  });
}

export const useMotion = (
  id: string,
  file: string | null,
  test: string | null,
  version?: string | null,
) =>
  useQuery({
    queryKey: ['scores', id, file, test, version ?? null],
    queryFn: () =>
      unwrap(
        client.GET('/api/scores/{run_id}/{file}/motions/{test}', {
          params: { path: { run_id: id, file: file!, test: test! } },
        }),
      ),
    enabled: file !== null && test !== null,
    staleTime: Infinity,
  });

export type Motion = NonNullable<ReturnType<typeof useMotion>['data']>;

export const useMenu = () =>
  useQuery({
    queryKey: ['menu'],
    queryFn: () => unwrap(client.GET('/api/menu')),
    staleTime: Infinity,
  });

export const useModels = () =>
  useQuery({ queryKey: ['models'], queryFn: () => unwrap(client.GET('/api/models')) });

export const useModel = (id: string | undefined) =>
  useQuery({
    queryKey: ['models', id],
    queryFn: () =>
      unwrap(client.GET('/api/models/{file_id}', { params: { path: { file_id: id! } } })),
    enabled: Boolean(id),
  });

export const partUrl = (fileId: string, index: number) =>
  `/api/models/${fileId}/parts/${index}.stl`;
