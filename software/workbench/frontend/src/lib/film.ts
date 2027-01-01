/** Best first. Chrome and Safari make MP4 files, Firefox makes WebM. */
const FORMATS = [
  'video/mp4;codecs=avc1.640034',
  'video/mp4;codecs=avc1',
  'video/mp4',
  'video/webm;codecs=vp9',
  'video/webm',
];
/** The longer side of a video is at most this long [px]. */
const LONGEST = 1920;

/** The size of a video that shows a part of the picture. Video codecs need even numbers. */
export function filmSize(width: number, height: number) {
  const scale = Math.min(1, LONGEST / Math.max(width, height));
  const even = (length: number) => Math.max(2, 2 * Math.round((length * scale) / 2));
  return { width: even(width), height: even(height) };
}

/** A name that says what is in the video, without characters that a file name cannot have. */
export function filmName(parts: string[], type: string) {
  const name = parts.map((part) => part.replace(/[\\/:*?"<>|\s]+/g, '_')).join('_');
  return `${name}.${type.includes('mp4') ? 'mp4' : 'webm'}`;
}

/**
 * Makes a video file out of pictures, in real time. It uses MediaRecorder because browsers offer
 * the faster VideoEncoder only on https pages and localhost, and not at the PC's Tailscale address.
 */
export class Film {
  private canvas = document.createElement('canvas');
  private context = this.canvas.getContext('2d', { alpha: false })!;
  private recorder: MediaRecorder;
  private pieces: Blob[] = [];
  private onHide = () => {
    // A hidden page draws nothing. Without this, the video would stand still for that long.
    if (document.hidden && this.recorder.state === 'recording') this.recorder.pause();
    else if (!document.hidden && this.recorder.state === 'paused') this.recorder.resume();
  };
  /** The video, or null when it was cancelled. */
  readonly done: Promise<Blob | null>;
  private cancelled = false;

  constructor(width: number, height: number) {
    const mimeType =
      typeof MediaRecorder === 'undefined'
        ? undefined
        : FORMATS.find((format) => MediaRecorder.isTypeSupported(format));
    if (!mimeType) throw new Error('這個瀏覽器不能錄影，請改用新版的 Chrome、Edge、Safari 或 Firefox。');
    Object.assign(this.canvas, filmSize(width, height));
    this.recorder = new MediaRecorder(this.canvas.captureStream(), {
      mimeType,
      videoBitsPerSecond: 12_000_000,
    });
    this.done = new Promise((resolve, reject) => {
      this.recorder.ondataavailable = ({ data }) => data.size > 0 && this.pieces.push(data);
      this.recorder.onerror = (event) => {
        this.close();
        if (this.cancelled) resolve(null);
        else reject((event as ErrorEvent).error ?? new Error('瀏覽器無法完成錄影。'));
      };
      this.recorder.onstop = () => {
        this.close();
        if (this.cancelled) resolve(null);
        else if (this.pieces.length === 0) reject(new Error('瀏覽器沒有錄到畫面。'));
        else resolve(new Blob(this.pieces, { type: this.recorder.mimeType || mimeType }));
      };
    });
    document.addEventListener('visibilitychange', this.onHide);
    this.recorder.start();
  }

  /** Add a part of the picture, which must have been drawn just now. */
  add(picture: HTMLCanvasElement, left: number, top: number, width: number, height: number) {
    this.context.drawImage(picture, left, top, width, height, 0, 0, this.canvas.width, this.canvas.height);
  }

  finish() {
    if (this.recorder.state !== 'inactive') this.recorder.stop();
  }

  cancel() {
    this.cancelled = true;
    this.finish();
  }

  private close() {
    document.removeEventListener('visibilitychange', this.onHide);
    for (const track of this.recorder.stream.getTracks()) track.stop();
  }
}

export function saveFile(file: Blob, name: string) {
  const link = document.createElement('a');
  link.href = URL.createObjectURL(file);
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 60_000);
}
