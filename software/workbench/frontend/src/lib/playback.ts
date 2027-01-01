import { useSyncExternalStore } from 'react';

/** Position in a recorded motion. The 3D picture moves it on; the page follows it. */
export class Playback {
  /** Between two frames while playing. */
  position = 0;
  playing = true;
  speed = 1;
  private listeners = new Set<() => void>();
  /** Set while it runs once for a video. Nothing else can move it then. */
  private once: { onEnd: () => void; before: { position: number; playing: boolean } } | null = null;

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
    if (this.position >= this.frames) {
      this.position = this.once ? this.frames - 1 : 0;
      this.once?.onEnd();
    }
    if (this.frame !== before) this.notify();
  }

  /** From the first frame to the last, for a video. */
  playOnce(onEnd: () => void) {
    this.once = { onEnd, before: { position: this.position, playing: this.playing } };
    this.position = 0;
    this.playing = true;
    this.notify();
  }

  /** Back to where it was before ``playOnce``. */
  release() {
    if (!this.once) return;
    Object.assign(this, this.once.before);
    this.once = null;
    this.notify();
  }

  seek(frame: number) {
    if (this.once) return;
    this.position = frame;
    this.playing = false;
    this.notify();
  }

  toggle() {
    if (this.once) return;
    this.playing = !this.playing;
    this.notify();
  }

  setSpeed(speed: number) {
    if (this.once) return;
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
