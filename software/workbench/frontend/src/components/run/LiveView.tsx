import { Card } from '@mantine/core';

import type { View } from '../../api/client';
import { Picture } from '../Picture';
import { RobotControls } from '../RobotControls';

/** The simulation that is running now, with its controls over the picture. */
export function LiveView({ view, left }: { view: View; left: number }) {
  const controls = view.status === 'ready' && view.robot;
  return (
    <>
      <div
        className="run-live"
        data-controls={Boolean(controls)}
        style={{ '--left': `${left}px` } as React.CSSProperties}
      >
        <Picture view={view} className="run-live-picture" />
      </div>
      {controls && (
        <Card withBorder className="run-controls">
          <RobotControls robot={controls} />
        </Card>
      )}
    </>
  );
}
