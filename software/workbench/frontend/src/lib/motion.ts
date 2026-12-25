import type { Motion } from '../api/client';
import type { Recipe, Reward } from './terms';

/** A term's weight at an iteration. A training that stopped early never reached the last stages. */
export function weightAt(term: Pick<Reward, 'weight' | 'stages'>, iteration: number): number {
  const last = term.stages?.findLast((stage) => stage.iteration <= iteration)?.value;
  return typeof last === 'number' ? last : term.weight;
}

/** Points per second of each term for every frame, in the order of ``motion.terms``. */
export interface Scores {
  terms: Map<string, number[]>;
  total: number[];
  /** The largest score of any term, so that all bars have the same scale. */
  largest: number;
}

export function scoreMotion(motion: Motion, recipe: Recipe, iteration: number): Scores {
  const terms = new Map<string, number[]>();
  const total = motion.rewards.map(() => 0);
  motion.terms.forEach((name, column) => {
    const term = recipe.rewards.find((reward) => reward.name === name);
    if (!term) return; // the training did not have it
    const weight = weightAt(term, iteration);
    const values = motion.rewards.map((row) => row[column]! * weight);
    values.forEach((value, frame) => (total[frame]! += value));
    terms.set(name, values);
  });
  const largest = Math.max(1e-6, ...[...terms.values()].flat().map(Math.abs));
  return { terms, total, largest };
}

const lastWord = (name: string | null) => name?.split(/[.:]/).at(-1);

/**
 * Whether the code on disk computes a term in another way than the training did. Then the scores
 * of a recording are not the ones the training saw. Only plain values are compared, because the
 * engines write the rest differently before and after a start.
 */
export function isComputedDifferently(term: Reward, current: Recipe): boolean {
  const now = current.rewards.find((reward) => reward.name === term.name);
  if (!now) return false; // it has no score at all
  if (term.function && now.function && lastWord(term.function) !== lastWord(now.function)) return true;
  return Object.entries(term.params).some(([name, value]) => {
    const other = now.params[name];
    return other !== undefined && typeof value !== 'object' && typeof other !== 'object' && value !== other;
  });
}

/** Angle between the body's up direction and the vertical [degrees]. */
export function tilt(quaternion: readonly number[]): number {
  const [x, y] = quaternion as [number, number];
  return (Math.acos(Math.max(-1, Math.min(1, 1 - 2 * (x * x + y * y)))) * 180) / Math.PI;
}

export const signed = (value: number, digits = 2) => {
  const text = Math.abs(value).toFixed(digits);
  if (Number(text) === 0) return text;
  return `${value > 0 ? '+' : '−'}${text}`;
};
