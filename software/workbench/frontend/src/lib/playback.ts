import { useSyncExternalStore } from 'react';

/** Position in a recorded motion. The 3D picture moves it on; the page follows it. */
export class Playback {
  /** Between two frames while playing. */
  position = 0;
  playing = true;
  speed = 1;
  private listeners = new Set<() => void>();

  constructor(
    readonly frames: number,
    readonly fps: number,
  ) {}

  /** The frame on screen. */
  get frame() {
    return Math.min(Math.floor(this.position), this.frames - 1);
  }

  advance(seconds: number) {
    if (!this.playing) return;
    const before = this.frame;
    this.position += seconds * this.fps * this.speed;
    if (this.position >= this.frames) this.position = 0;
    if (this.frame !== before) this.notify();
  }

  seek(frame: number) {
    this.position = frame;
    this.playing = false;
    this.notify();
  }

  toggle() {
    this.playing = !this.playing;
    this.notify();
  }

  setSpeed(speed: number) {
    this.speed = speed;
    this.notify();
  }

  subscribe = (listener: () => void) => {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  };

  private notify() {
    for (const listener of this.listeners) listener();
  }
}

const never = () => () => {};

export const useFrame = (playback: Playback | null) =>
  useSyncExternalStore(playback?.subscribe ?? never, () => playback?.frame ?? 0);
export const usePlaying = (playback: Playback) =>
  useSyncExternalStore(playback.subscribe, () => playback.playing);
export const useSpeed = (playback: Playback) =>
  useSyncExternalStore(playback.subscribe, () => playback.speed);
