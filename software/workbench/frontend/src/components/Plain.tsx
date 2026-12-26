import { type FloatingPosition, Text, Tooltip } from '@mantine/core';
import type { ReactElement, ReactNode } from 'react';

import { type Term, termEnglish, termMeaning, termTitle } from '../lib/terms';

/** What an academic name means in plain words, shown while the mouse or the focus is on it. */
export function Plain(props: { text: ReactNode; position?: FloatingPosition; offset?: number; children: ReactElement }) {
  return (
    <Tooltip
      label={props.text}
      position={props.position}
      offset={props.offset}
      multiline
      maw={300}
      openDelay={200}
      events={{ hover: true, focus: true, touch: false }}
    >
      {props.children}
    </Tooltip>
  );
}

/** The same for a term, with its names in papers and in the code. */
export function PlainTerm(props: { term: Term; position?: FloatingPosition; offset?: number; children: ReactElement }) {
  const { term } = props;
  return (
    <Plain
      position={props.position}
      offset={props.offset}
      text={
        <>
          <Text size="sm" fw={600}>
            {termTitle(term.name)}
          </Text>
          <TermNames name={term.name} />
          <Text size="sm" mt={4}>
            {termMeaning(term)}
          </Text>
        </>
      }
    >
      {props.children}
    </Plain>
  );
}

/** What to search for: in papers, and in the code. */
export function TermNames({ name }: { name: string }) {
  const english = termEnglish(name);
  return (
    <Text size="xs" opacity={0.75} style={{ overflowWrap: 'anywhere' }}>
      {english && `${english} · `}
      <span style={{ fontFamily: 'var(--mantine-font-family-monospace)' }}>{name}</span>
    </Text>
  );
}
