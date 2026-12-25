import { Card } from '@mantine/core';

import type { View } from '../../api/client';
import { Picture } from '../Player';
import { RobotControls } from '../RobotControls';

/** The simulation that is running now, with its controls over the picture. */
export function LiveView({ view, left }: { view: View; left: number }) {
  return (
    <>
      <div className="run-live" style={{ '--left': `${left}px` } as React.CSSProperties}>
        <Picture view={view} className="run-live-picture" />
      </div>
      {view.status === 'ready' && view.robot && (
        <Card withBorder className="run-controls">
          <RobotControls robot={view.robot} />
        </Card>
      )}
    </>
  );
}
