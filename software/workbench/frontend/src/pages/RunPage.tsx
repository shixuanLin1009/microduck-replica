import { useParams } from 'react-router';

import { isActive, useJobs, useRun } from '../api/client';
import { Loaded } from '../components/common';
import { RunWorkspace } from '../components/run/RunWorkspace';

export function RunPage() {
  const { runId } = useParams();
  const { data: jobs } = useJobs();
  const training = jobs?.some((job) => job.run_id === runId && isActive(job)) ?? false;
  const query = useRun(runId, training);
  return (
    <Loaded query={query}>{(detail) => <RunWorkspace key={runId} detail={detail} />}</Loaded>
  );
}
