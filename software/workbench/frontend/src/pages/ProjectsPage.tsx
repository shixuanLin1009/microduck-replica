import { Badge, Card, Container, SimpleGrid, Stack, Text, Title } from '@mantine/core';
import type { ReactNode } from 'react';
import { Link } from 'react-router';

import { isActive, useJobs, useProjects } from '../api/client';

/** The start page: this project and the others that run on the same PC. */
export function ProjectsPage() {
  const { data: jobs } = useJobs();
  const { data: projects } = useProjects();
  return (
    <Container size="sm" py={{ base: 'xl', sm: 80 }}>
      <Title order={2} mb="lg">
        選擇專案
      </Title>
      <SimpleGrid cols={{ base: 1, xs: 2 }}>
        <Card component={Link} to="/home" withBorder padding="lg">
          <Tile icon="🦆" name="MicroDuck" description="雙足機器人的訓練、評估和 3D 播放">
            {jobs?.some(isActive) ? <Badge>訓練中</Badge> : <Badge color="green">執行中</Badge>}
          </Tile>
        </Card>
        {projects?.map((project) => (
          <Card
            key={project.name}
            component="a"
            href={`http://${window.location.hostname}:${project.port}/`}
            withBorder
            padding="lg"
          >
            <Tile icon="🦾" name={project.name} description={project.description}>
              {project.running ? (
                <Badge color="green">執行中</Badge>
              ) : (
                <Badge color="gray">還沒啟動</Badge>
              )}
            </Tile>
          </Card>
        ))}
      </SimpleGrid>
    </Container>
  );
}

function Tile(props: { icon: string; name: string; description: string; children: ReactNode }) {
  return (
    <Stack gap="xs" align="flex-start">
      <Text fz={40} lh={1} aria-hidden>
        {props.icon}
      </Text>
      <Text fw={600} size="lg">
        {props.name}
      </Text>
      <Text size="sm" c="dimmed">
        {props.description}
      </Text>
      {props.children}
    </Stack>
  );
}
