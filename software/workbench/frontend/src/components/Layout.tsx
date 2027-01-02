import { AppShell, Badge, Box, Burger, Button, Group, NavLink, Text } from '@mantine/core';
import { useDisclosure } from '@mantine/hooks';
import { IconApps, IconChartLine, IconCube, IconHome, IconListDetails, IconPlus, IconWorldCog } from '@tabler/icons-react';
import { useState } from 'react';
import { Link, Outlet, useLocation, useMatch } from 'react-router';

import { isActive, useJobs, useMenu } from '../api/client';
import { StatusBadge } from './common';

const PAGES = [
  { to: '/home', label: '總覽', icon: IconHome },
  { to: '/runs', label: '訓練紀錄', icon: IconChartLine },
  { to: '/logic', label: '訓練邏輯', icon: IconListDetails },
  { to: '/environment', label: '模擬環境', icon: IconWorldCog },
  { to: '/parts', label: '列印零件', icon: IconCube },
];

export function Layout() {
  const [opened, { toggle, close }] = useDisclosure();
  const { pathname } = useLocation();
  const { data: jobs, isError } = useJobs();
  const { data: menu } = useMenu();
  const active = jobs?.find(isActive);
  // One run fills the window. The menu opens over it, and its own choices are in the header.
  const run = useMatch('/runs/:runId') !== null;
  const [slot, setSlot] = useState<HTMLElement | null>(null);

  return (
    <AppShell
      header={{ height: 56 }}
      navbar={{ width: 200, breakpoint: 'sm', collapsed: { mobile: !opened, desktop: run && !opened } }}
      padding={run ? 0 : 'md'}
    >
      <AppShell.Header>
        <Group h="100%" px="md" gap="sm" justify="space-between" wrap="nowrap">
          <Group gap="sm" wrap="nowrap">
            <Burger
              opened={opened}
              onClick={toggle}
              hiddenFrom={run ? undefined : 'sm'}
              size="sm"
              aria-label="選單"
            />
            <Text fw={600} className="nowrap" visibleFrom={run ? 'lg' : undefined}>
              🦆 <Text span inherit visibleFrom="xs">MicroDuck </Text>工作台
            </Text>
          </Group>
          {run && <div ref={setSlot} className="header-slot" />}
          <Group gap="sm" wrap="nowrap">
            {isError && <Badge color="red" style={{ flexShrink: 0 }}>後端離線</Badge>}
            {active && (
              <Box component={Link} to={`/jobs/${active.id}`} visibleFrom={run ? 'sm' : undefined} className="status-link">
                <StatusBadge status={active.status} />
              </Box>
            )}
            {!run && pathname !== '/new' && (
              <Button
                component={Link}
                to="/new"
                size="xs"
                // The pages of a job and of a comparison have a main button of their own.
                variant={pathname.startsWith('/jobs') ? 'default' : 'filled'}
                leftSection={<IconPlus size={16} />}
                style={{ flexShrink: 0 }}
              >
                新增訓練
              </Button>
            )}
          </Group>
        </Group>
      </AppShell.Header>
      <AppShell.Navbar p="xs">
        {PAGES.map(({ to, label, icon: Icon }) => (
          <NavLink
            key={to}
            component={Link}
            to={to}
            label={label}
            leftSection={<Icon size={18} />}
            active={pathname.startsWith(to)}
            onClick={close}
          />
        ))}
        {menu?.port && (
          <NavLink
            href={`http://${window.location.hostname}:${menu.port}/`}
            label="切換服務"
            leftSection={<IconApps size={18} />}
            mt="auto"
          />
        )}
      </AppShell.Navbar>
      <AppShell.Main>
        <div className={run ? undefined : 'page'}>
          <Outlet context={slot} />
        </div>
      </AppShell.Main>
    </AppShell>
  );
}
