import { Button, Group, Text } from '@mantine/core';
import { Line, OrbitControls } from '@react-three/drei';
import { Canvas, type ThreeEvent } from '@react-three/fiber';
import { useState } from 'react';
import { type BufferGeometry, DoubleSide, Vector3 } from 'three';

const FOV = 35;

/** Camera position from which the whole part is visible, also on a narrow phone screen. */
function cameraFor(geometry: BufferGeometry): Vector3 {
  geometry.computeBoundingSphere();
  const { radius } = geometry.boundingSphere!;
  const margin = window.innerWidth < 600 ? 1.6 : 1.05;
  const distance = (margin * radius) / Math.sin((FOV / 2) * (Math.PI / 180));
  return new Vector3(0.55, -0.65, 0.52).setLength(distance);
}

/** One part that can be turned, zoomed and measured between two clicked points. */
export function PartView({ geometry, height }: { geometry: BufferGeometry; height: number }) {
  const [points, setPoints] = useState<Vector3[]>([]);
  const [camera] = useState(() => cameraFor(geometry));
  const [from, to] = points;

  const pick = (event: ThreeEvent<MouseEvent>) => {
    // Ends of a drag that turned the part are not clicks.
    if (event.delta > 4) return;
    event.stopPropagation();
    const point = event.point.clone();
    setPoints((old) => (old.length === 1 ? [...old, point] : [point]));
  };

  return (
    <>
      <Group justify="space-between" mb="xs" mih={30}>
        <Text size="sm">
          {to
            ? `兩點距離 ${from!.distanceTo(to).toFixed(2)} mm（X ${Math.abs(to.x - from!.x).toFixed(2)}、Y ${Math.abs(to.y - from!.y).toFixed(2)}、Z ${Math.abs(to.z - from!.z).toFixed(2)}）`
            : from
              ? '再點第二個點'
              : '在零件上點兩個點可以量距離；拖曳旋轉，滾輪縮放'}
        </Text>
        {from && (
          <Button size="compact-xs" variant="default" onClick={() => setPoints([])}>
            清除
          </Button>
        )}
      </Group>
      <div style={{ height: '58vh', minHeight: 320 }}>
        <Canvas
          camera={{ position: camera, up: [0, 0, 1], fov: FOV, near: 0.5, far: 5000 }}
          aria-label="零件 3D 畫面"
        >
          <hemisphereLight args={['#ffffff', '#777777', 2]} />
          <directionalLight position={[100, -200, 300]} intensity={2.5} />
          <mesh geometry={geometry} onClick={pick}>
            <meshStandardMaterial color="#8ea4bd" side={DoubleSide} />
          </mesh>
          <gridHelper
            args={[200, 20, '#8a8a8a', '#a5a5a5']}
            rotation={[Math.PI / 2, 0, 0]}
            position={[0, 0, -height / 2]}
          />
          {points.map((point, index) => (
            <mesh key={index} position={point}>
              <sphereGeometry args={[0.6]} />
              <meshBasicMaterial color="#e03131" depthTest={false} />
            </mesh>
          ))}
          {to && <Line points={[from!, to]} color="#e03131" lineWidth={2} depthTest={false} />}
          <OrbitControls makeDefault />
        </Canvas>
      </div>
    </>
  );
}
