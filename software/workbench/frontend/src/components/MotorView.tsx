import { Badge, Group, SegmentedControl, Stack, Table, Text, useComputedColorScheme } from '@mantine/core';
import { useMemo, useState } from 'react';

import { type Environment, freeSpeed, KGCM, type Motor, torqueAt } from '../lib/environment';
import { formatNumber } from '../lib/metrics';
import { type Line, MetricChart, SERIES_COLORS } from './MetricChart';

const POINTS = 80;
const AXIS = { name: '轉速（rad/s）', value: (x: number) => `${formatNumber(Number(x.toFixed(1)))} rad/s` };

interface Shown {
  id: string;
  name: string;
  slot: number;
  /** Without one it is the data sheet, which only gives the two ends. */
  motor?: Motor;
}

/** What the motor can do: the torque that is left at each speed, beside the other known numbers. */
export function MotorView({ environment }: { environment: Environment }) {
  const { motor, fit, fits, datasheet, groups } = environment;
  const scheme = useComputedColorScheme('light');
  const supply = groups.find((group) => group.id === 'supply')?.settings ?? [];
  const value = (id: string) => supply.find((setting) => setting.id === id)?.value;
  const range = value('vin_range');
  const lowest = value('vin_min');
  const voltages = [
    ...new Set([...(Array.isArray(range) ? range : []), lowest, datasheet.voltage].filter((v) => typeof v === 'number')),
  ].sort((a, b) => b - a);
  const [voltage, setVoltage] = useState(datasheet.voltage);

  const all = useMemo<Shown[]>(
    () => [
      { id: 'feetech', name: '飛特官方參數', slot: 0, motor: fits.feetech },
      { id: 'luwu', name: '陸吾參數', slot: 1, motor: fits.luwu },
      ...(motor && !fit ? [{ id: 'own', name: '這個任務的參數', slot: 3, motor }] : []),
      { id: 'datasheet', name: '飛特規格書', slot: 2 },
    ],
    [fits, fit, motor],
  );
  const lines = useMemo<Line[]>(() => {
    const shown = all.filter((item) => item.motor || (item.id === 'datasheet' && voltage === datasheet.voltage));
    const fastest = Math.max(
      ...shown.map((item) => (item.motor ? freeSpeed(item.motor, voltage) : datasheet.no_load_speed)),
    );
    const steps = Array.from({ length: POINTS + 1 }, (_, i) => (fastest * i) / POINTS);
    return shown.map(({ name, slot, motor: one }) => ({
      name,
      slot,
      steps,
      values: steps.map((speed) => {
        const torque = one
          ? torqueAt(one, voltage, speed)
          : datasheet.stall_torque * (1 - speed / datasheet.no_load_speed);
        return torque < -1e-9 ? null : Math.max(torque, 0);
      }),
    }));
  }, [all, datasheet, voltage]);
  if (!motor) return null;

  const used = fit ?? 'own';
  const torque = (newton: number) => (
    <>
      <span className="nowrap">{newton.toFixed(2)} N·m</span>{' '}
      <span className="nowrap">（{(newton * KGCM).toFixed(1)} kg·cm）</span>
    </>
  );
  return (
    <Stack gap="sm">
      <Group justify="space-between">
        <Text size="sm" fw={600}>
          扭矩與轉速（N·m，未扣摩擦）
        </Text>
        <Group gap="xs">
          <Text size="sm">電壓</Text>
          <SegmentedControl
            size="xs"
            aria-label="電壓"
            value={String(voltage)}
            onChange={(chosen) => setVoltage(Number(chosen))}
            data={voltages.map((v) => ({ value: String(v), label: `${v} V` }))}
          />
        </Group>
      </Group>
      <MetricChart title="扭矩與轉速" lines={lines} axis={AXIS} height={240} />
      <Table.ScrollContainer minWidth={300}>
        <Table>
          <Table.Thead>
            <Table.Tr>
              <Table.Th>參數來源</Table.Th>
              <Table.Th className="numeric">堵轉扭矩</Table.Th>
              <Table.Th className="numeric">空載轉速</Table.Th>
            </Table.Tr>
          </Table.Thead>
          <Table.Tbody>
            {all.map((item) => {
              const known = item.motor || voltage === datasheet.voltage;
              const speed = item.motor ? freeSpeed(item.motor, voltage) : datasheet.no_load_speed;
              return (
                (item.motor || item.id === 'datasheet') && (
                  <Table.Tr key={item.id}>
                    <Table.Td>
                      <Group gap="xs">
                        <Group gap="xs" wrap="nowrap">
                          <span className="dot" style={{ background: SERIES_COLORS[scheme][item.slot] }} aria-hidden />
                          <Text size="sm" fw={item.id === used ? 600 : undefined}>
                            {item.name}
                          </Text>
                        </Group>
                        {item.id === used && <Badge size="xs">使用中</Badge>}
                      </Group>
                    </Table.Td>
                    <Table.Td className="numeric">
                      {known ? torque(item.motor ? torqueAt(item.motor, voltage, 0) : datasheet.stall_torque) : '–'}
                    </Table.Td>
                    <Table.Td className="numeric">{known ? `${speed.toFixed(1)} rad/s` : '–'}</Table.Td>
                  </Table.Tr>
                )
              );
            })}
          </Table.Tbody>
        </Table>
      </Table.ScrollContainer>
      <Text size="sm" c="dimmed">
        陸吾和飛特官方的數值由各自的參數檔算出；規格書只有 {datasheet.voltage} V 的堵轉和空載兩個點，中間以直線連接。飛特官方參數的摩擦也比較大，所以扣掉摩擦後，它和陸吾參數的差距比圖上小。哪一份最接近實機，還沒有在測試台上驗證。
      </Text>
    </Stack>
  );
}
