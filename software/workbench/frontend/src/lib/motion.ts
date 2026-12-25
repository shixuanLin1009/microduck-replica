import type { Motion } from '../api/client';
import type { Recipe, Reward } from './terms';

/** A term's score is what its function returned, times the weight at the end of the training. */
export function finalWeight(term: Pick<Reward, 'weight' | 'stages'>): number {
  const last = term.stages?.at(-1)?.value;
  return typeof last === 'number' ? last : term.weight;
}

/** Points per second of each term for every frame, in the order of ``motion.terms``. */
export interface Scores {
  terms: Map<string, number[]>;
  total: number[];
}

export function scoreMotion(motion: Motion, recipe: Recipe): Scores {
  const terms = new Map<string, number[]>();
  const total = motion.rewards.map(() => 0);
  motion.terms.forEach((name, column) => {
    const term = recipe.rewards.find((reward) => reward.name === name);
    if (!term) return; // the training did not have it
    const weight = finalWeight(term);
    const values = motion.rewards.map((row) => row[column]! * weight);
    values.forEach((value, frame) => (total[frame]! += value));
    terms.set(name, values);
  });
  return { terms, total };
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
