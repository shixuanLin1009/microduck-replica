import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

import type { Motion } from '../api/client';
import { FEET, type Hint, type Place, TRUNK } from './anatomy';
import { Film } from './film';
import { tilt } from './motion';
import type { Playback } from './playback';

/** The camera goes up with a trunk above this height [m]. */
const RISES_AT = 0.18;
const ROBOT_URL = '/api/robot.glb';
const HOME = {
  eye: new THREE.Vector3(0.62, 0.5, 0.3),
  target: new THREE.Vector3(0, 0, 0.115),
};
/** Arrow length for a walking speed [m per m/s]. */
const SPEED_SCALE = 0.6;
/** A foot below this height counts as on the ground [m]. */
const GROUND = 0.004;
/** A label with its margins [CSS px]. */
const LABEL_ROOM = 215;
const COMMAND = 0x257de0;
const ACTUAL = 0xf47230;
const ON_GROUND = 0x23a35c;
const PUSH = 0xe03131;

export interface StageTheme {
  background: string;
  floor: string;
  line: string;
}

/** What to emphasise. */
export interface Focus {
  place: Place;
  color: string;
  /** For the height of a foot [m]. */
  targetHeight?: number;
}

export interface Pin {
  id: string;
  place: Place;
  /** Its row in the list, while the list is on the page. */
  row: () => Element | null;
  label: HTMLElement;
  line: SVGLineElement;
  dot: SVGCircleElement;
}

/** The number of a joint, on the joint itself. */
export interface JointMark {
  body: string;
  element: HTMLElement;
}

/** Room that the panels leave free, in CSS pixels. */
export interface Insets {
  left: number;
  top: number;
  bottom: number;
}

/** Measured values for the chosen hint, for the text beside the robot. */
export type Reading =
  | { hint: 'speed' | 'turn'; command: number; actual: number }
  | { hint: 'tilt'; degrees: number }
  | { hint: 'feet'; heights: [number, number] };

let robotFile: Promise<THREE.Group> | undefined;
/** The file is loaded once. Every picture gets its own materials. */
async function loadRobot(): Promise<THREE.Group> {
  robotFile ??= new GLTFLoader().loadAsync(ROBOT_URL).then((file) => file.scene);
  try {
    return (await robotFile).clone();
  } catch (error) {
    robotFile = undefined;
    throw error;
  }
}

/** Forward, left and turn. */
type Triple = [number, number, number];

interface Part {
  body: string;
  material: THREE.MeshStandardMaterial;
  fade: number;
  glow: number;
}

/** The robot on its floor. It stays in the middle, and the floor moves under it. */
export class Stage {
  onPick: (nearest: string | null) => void = () => {};
  onReading: (reading: Reading | null) => void = () => {};
  private renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera(32, 1, 0.01, 20);
  private orbit: OrbitControls;
  private world = new THREE.Group();
  private floor = new THREE.Mesh(
    new THREE.CircleGeometry(4, 64),
    new THREE.MeshStandardMaterial({ roughness: 1 }),
  );
  private grid?: THREE.GridHelper;
  private robot?: THREE.Group;
  private bodies = new Map<string, THREE.Object3D>();
  private rest = new Map<string, THREE.Matrix4>();
  private feetPoints: THREE.Vector3[][] = [];
  private parts: Part[] = [];
  private hints: ReturnType<typeof makeHints>;
  private motion: Motion | null = null;
  private playback: Playback | null = null;
  /** Objects of a skill, such as the ball to kick. */
  private things: THREE.Mesh[] = [];
  private pins: Pin[] = [];
  private jointMarks: JointMark[] = [];
  private rows = new Map<string, { middle: number; inView: boolean }>();
  private focus: Focus | null = null;
  /** The chosen term, or the one under the pointer. */
  private marked: string | null = null;
  private alwaysShowCommand = false;
  private insets: Insets = { left: 0, top: 0, bottom: 0 };
  private size = { width: 1, height: 1 };
  private flight: { from: THREE.Vector3; aim: THREE.Vector3; to: Place | null; time: number } | null =
    null;
  private yaw = 0;
  /** Heading at the start of the recording, so that each one starts with the same view. */
  private startYaw = 0;
  private last = performance.now();
  private film: Film | null = null;
  private lastReading = '';
  private observer: ResizeObserver;
  private disposed = false;

  constructor(
    private canvas: HTMLCanvasElement,
    private calm: boolean,
  ) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.shadowMap.enabled = true;
    this.camera.up.set(0, 0, 1);
    this.camera.position.copy(HOME.eye);
    this.orbit = new OrbitControls(this.camera, canvas);
    this.orbit.target.copy(HOME.target);
    this.orbit.enableDamping = !calm;
    this.orbit.minDistance = 0.2;
    this.orbit.maxDistance = 2.5;
    this.orbit.maxPolarAngle = 1.55;
    this.orbit.addEventListener('start', () => (this.flight = null));

    const sun = new THREE.DirectionalLight(0xffffff, 2.2);
    sun.position.set(0.5, 0.35, 1);
    sun.castShadow = true;
    sun.shadow.mapSize.set(1024, 1024);
    sun.shadow.bias = -0.0005;
    Object.assign(sun.shadow.camera, { left: -0.3, right: 0.3, top: 0.3, bottom: -0.3, near: 0.1, far: 3 });
    this.floor.receiveShadow = true;
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x8899aa, 1.7), sun, this.floor, this.world);
    this.hints = makeHints(this.world);
    this.hints.hide();

    this.listenForClicks();
    this.observer = new ResizeObserver(() => this.resize());
    this.observer.observe(canvas);
    this.renderer.setAnimationLoop((now) => this.tick(now));
  }

  async load() {
    const robot = await loadRobot();
    if (this.disposed) return;
    this.robot = robot;
    this.world.add(robot);
    robot.updateMatrixWorld(true);
    for (const mesh of robot.getObjectsByProperty('isMesh', true) as THREE.Mesh[]) {
      const body = mesh.parent!;
      const material = (mesh.material as THREE.MeshStandardMaterial).clone();
      material.transparent = true;
      mesh.material = material;
      mesh.castShadow = true;
      this.parts.push({ body: body.name, material, fade: 1, glow: 0 });
      this.bodies.set(body.name, body);
      this.rest.set(body.name, body.matrix.clone());
    }
    this.feetPoints = FEET.map((foot) => solePoints(this.bodies.get(foot)));
  }

  dispose() {
    this.disposed = true;
    this.film?.cancel();
    this.observer.disconnect();
    this.renderer.setAnimationLoop(null);
    this.orbit.dispose();
    this.scene.traverse((object) => {
      if (!(object instanceof THREE.Mesh || object instanceof THREE.LineSegments)) return;
      if (!this.robot || !isInside(object, this.robot)) object.geometry.dispose();
      for (const material of [object.material].flat()) material.dispose();
    });
    this.renderer.dispose();
  }

  setTheme({ background, floor, line }: StageTheme) {
    this.scene.background = new THREE.Color(background);
    this.scene.fog = new THREE.Fog(background, 1.2, 3.2);
    this.floor.material.color.set(floor);
    if (this.grid) {
      this.world.remove(this.grid);
      this.grid.dispose();
    }
    this.grid = new THREE.GridHelper(12, 120, line, line);
    this.grid.rotation.x = Math.PI / 2;
    this.grid.position.z = 0.0006;
    this.world.add(this.grid);
  }

  /**
   * A video of the whole recording, at the chosen speed and as the camera sees it. It leaves out
   * what the panels cover. Null when it was cancelled.
   */
  async makeFilm(): Promise<Blob | null> {
    const { playback } = this;
    if (!playback || this.film) return null;
    const { width, height } = this.freePart();
    const film = new Film(width, height);
    this.film = film;
    playback.playOnce(() => film.finish());
    try {
      return await film.done;
    } finally {
      this.film = null;
      playback.release();
    }
  }

  cancelFilm() {
    this.film?.cancel();
  }

  /** What the panels do not cover, in pixels of the canvas. */
  private freePart() {
    const ratio = this.renderer.getPixelRatio();
    const left = this.insets.left * ratio;
    return {
      left,
      width: Math.max(1, this.canvas.width - left),
      height: Math.max(1, this.canvas.height - this.insets.bottom * ratio),
    };
  }

  setMotion(motion: Motion | null, playback: Playback | null) {
    if (playback !== this.playback) this.film?.cancel();
    this.motion = motion;
    this.playback = playback;
    for (const thing of this.things) {
      this.world.remove(thing);
      thing.geometry.dispose();
      (thing.material as THREE.Material).dispose();
    }
    this.things = (motion?.things ?? []).map(({ shape, size }) => {
      const thing = new THREE.Mesh(
        shape === 'ball' ? new THREE.SphereGeometry(size[0], 32, 16) : new THREE.BoxGeometry(...size),
        new THREE.MeshStandardMaterial({ color: shape === 'ball' ? 0xf59f00 : 0x868e96, roughness: 0.6 }),
      );
      thing.castShadow = true;
      this.world.add(thing);
      return thing;
    });
    const trunk = motion?.bodies.indexOf(TRUNK) ?? -1;
    this.startYaw = trunk < 0 ? 0 : heading(turn.fromArray(motion!.poses[0]!, trunk * 7 + 3)) ?? 0;
  }

  setInsets(insets: Insets) {
    const first = this.insets.top === 0;
    this.insets = insets;
    this.resize();
    if (first) this.camera.position.copy(this.homeEye());
  }

  setPins(pins: Pin[]) {
    this.pins = pins;
    this.rows.clear();
  }

  setJoints(marks: JointMark[]) {
    this.jointMarks = marks;
  }

  /** The command and the actual speed are drawn all the time, to go with a list of tests. */
  showCommand(always: boolean) {
    this.alwaysShowCommand = always;
  }

  setFocus(marked: string | null, focus: Focus | null) {
    this.marked = marked;
    this.focus = focus;
  }

  /** Move the camera to a part of the robot, or back to the whole robot. */
  flyTo(place: Place | null) {
    this.flight = {
      from: this.camera.position.clone(),
      aim: this.orbit.target.clone(),
      to: place,
      time: this.calm ? 1 : 0,
    };
  }

  /** Further away when the labels leave little room. */
  private homeEye() {
    const free = this.size.width - this.insets.left - 2 * LABEL_ROOM;
    const wanted = this.size.height * 0.36; // about the width of the robot in the picture
    const factor = this.insets.left === 0 ? 1 : Math.min(1.7, Math.max(1, wanted / Math.max(1, free)));
    return HOME.eye.clone().sub(HOME.target).multiplyScalar(factor).add(HOME.target);
  }

  private resize() {
    const width = this.canvas.clientWidth || 1;
    const height = this.canvas.clientHeight || 1;
    this.size = { width, height };
    const { left, top, bottom } = this.insets;
    this.renderer.setSize(width, height, false);
    this.camera.aspect = width / height;
    // Puts the robot in the middle of the free part of the picture.
    this.camera.setViewOffset(width, height, -left / 2, (bottom - top) / 2, width, height);
    this.camera.updateProjectionMatrix();
  }

  private tick(now: number) {
    const seconds = Math.min(0.1, (now - this.last) / 1000);
    this.last = now;
    this.playback?.advance(seconds);
    if (this.robot) {
      this.pose();
      this.fly(seconds);
      this.drawHints();
      this.tint(seconds);
    }
    this.orbit.update();
    this.renderer.render(this.scene, this.camera);
    if (this.film) {
      const { left, width, height } = this.freePart();
      this.film.add(this.canvas, left, 0, width, height);
    }
    this.placePins();
  }

  private pose() {
    const { motion, playback } = this;
    if (!motion || !playback) {
      for (const [name, body] of this.bodies) {
        this.rest.get(name)!.decompose(body.position, body.quaternion, body.scale);
      }
    } else {
      const now = playback.frame;
      const a = motion.poses[now]!;
      const b = motion.poses[Math.min(now + 1, motion.poses.length - 1)]!;
      const share = Math.min(1, playback.position - now);
      const place = (object: THREE.Object3D, a: number[], b: number[], at: number) => {
        object.position.fromArray(a, at).lerp(next.fromArray(b, at), share);
        object.quaternion.fromArray(a, at + 3).slerp(turn.fromArray(b, at + 3), share);
      };
      motion.bodies.forEach((name, i) => {
        const body = this.bodies.get(name);
        if (body) place(body, a, b, i * 7);
      });
      const [from, to] = [now, Math.min(now + 1, motion.poses.length - 1)].map((f) => motion.thing_poses?.[f]);
      this.things.forEach((thing, i) => from && to && place(thing, from, to, i * 7));
    }
    const trunk = this.bodies.get(TRUNK);
    if (!trunk) return;
    // When it lies on its nose, the last known direction is the better guess.
    this.yaw = heading(trunk.quaternion) ?? this.yaw;
    this.world.rotation.z = -this.startYaw;
    this.world.position
      // It stays in the picture when it is thrown up for a flip.
      .set(-trunk.position.x, -trunk.position.y, Math.min(0, RISES_AT - trunk.position.z))
      .applyEuler(this.world.rotation);
    this.floor.position.z = this.world.position.z;
    this.world.updateMatrix();
  }

  /** From the robot's point of view to the world's directions. */
  private ahead(forward: number, left: number, up = 0) {
    const [c, s] = [Math.cos(this.yaw), Math.sin(this.yaw)];
    return new THREE.Vector3(c * forward - s * left, s * forward + c * left, up);
  }

  private anchor({ body, offset }: Place) {
    const at = this.bodies.get(body)?.position ?? new THREE.Vector3(0, 0, 0.12);
    return at.clone().add(this.ahead(...offset)).applyMatrix4(this.world.matrix);
  }

  private fly(seconds: number) {
    const flight = this.flight;
    if (!flight) return;
    flight.time = Math.min(1, flight.time + seconds / 0.6);
    const eased = 1 - (1 - flight.time) ** 3;
    const target = flight.to ? this.anchor(flight.to) : HOME.target;
    const eye = flight.to
      ? flight.from.clone().sub(flight.aim).setLength(0.75).add(target)
      : this.homeEye();
    this.camera.position.lerpVectors(flight.from, eye, eased);
    this.orbit.target.lerpVectors(flight.aim, target, eased);
    if (flight.time === 1) this.flight = null;
  }

  private drawHints() {
    const { hints, motion, playback } = this;
    hints.hide();
    const trunk = this.bodies.get(TRUNK);
    if (!trunk) return this.read(null);
    const frame = playback?.frame ?? 0;
    const floor = new THREE.Vector3(trunk.position.x, trunk.position.y, 0.004);
    let hint: Hint | undefined = this.focus?.place.hint;
    if (!hint && this.alwaysShowCommand && motion) hint = motion.command[2] ? 'turn' : 'speed';
    let reading: Reading | null = null;

    if (hint === 'speed' && motion) {
      const [forward, left] = motion.command as Triple;
      const [actualForward, actualLeft] = motion.velocity[frame] as Triple;
      const from = (side: number) => floor.clone().add(this.ahead(0.075, side));
      const to = (start: THREE.Vector3, x: number, y: number) =>
        start.clone().add(this.ahead(x * SPEED_SCALE, y * SPEED_SCALE));
      hints.command.draw([from(0.012), to(from(0.012), forward, left)]);
      hints.actual.draw([from(-0.012), to(from(-0.012), actualForward, actualLeft)]);
      reading = {
        hint,
        command: Math.hypot(forward, left),
        actual: Math.hypot(actualForward, actualLeft),
      };
    } else if (hint === 'turn' && motion) {
      const arc = (radius: number, rate: number) =>
        Array.from({ length: 14 }, (_, i) => {
          const angle = (rate * i) / 13;
          return floor
            .clone()
            .add(this.ahead(Math.cos(angle) * radius, Math.sin(angle) * radius));
        });
      const [command, actual] = [motion.command[2]!, motion.velocity[frame]![2]!];
      hints.command.draw(arc(0.12, command));
      hints.actual.draw(arc(0.105, actual));
      reading = { hint, command, actual };
    } else if (hint === 'tilt') {
      const from = trunk.position;
      const up = new THREE.Vector3(0, 0, 0.17);
      hints.command.draw([from, from.clone().add(up)], 0.001);
      hints.actual.draw([from, from.clone().add(up.clone().applyQuaternion(trunk.quaternion))], 0.001);
      reading = { hint, degrees: tilt(trunk.quaternion.toArray()) };
    } else if (hint === 'feet') {
      const heights = FEET.map((name, i) => {
        const foot = this.bodies.get(name);
        if (!foot) return 0;
        foot.updateMatrix();
        const lowest = this.feetPoints[i]!.map((p) => next.copy(p).applyMatrix4(foot.matrix).z);
        const height = Math.max(0, Math.min(...lowest));
        const ring = hints.rings[i]!;
        ring.visible = true;
        ring.material.color.set(height < GROUND ? ON_GROUND : ACTUAL);
        const middle = next.set(0, 0, 0);
        for (const point of this.feetPoints[i]!) middle.add(point);
        middle.divideScalar(this.feetPoints[i]!.length || 1).applyMatrix4(foot.matrix);
        ring.position.set(middle.x, middle.y, 0.003);
        return height;
      }) as [number, number];
      if (this.focus?.targetHeight) {
        hints.level.visible = true;
        hints.level.position.set(floor.x, floor.y, this.focus.targetHeight);
        hints.level.rotation.z = this.yaw;
      }
      reading = { hint, heights };
    }

    const push = motion?.push;
    if (push && playback) {
      const since = playback.position / motion.fps - push.start;
      if (since > -0.35 && since < push.seconds + 0.1) {
        const [x, y] = { front: [1, 0], back: [-1, 0], left: [0, 1], right: [0, -1] }[push.side] as [
          number,
          number,
        ];
        const tip = trunk.position.clone().add(this.ahead(x * 0.05, y * 0.05, 0.01));
        const reach = 0.04 + push.force * 0.04;
        hints.push.draw([tip.clone().add(this.ahead(x * reach, y * reach)), tip], 0.004);
      }
    }
    this.read(reading);
  }

  private read(reading: Reading | null) {
    const rounded = JSON.stringify(reading, (_, v) => (typeof v === 'number' ? +v.toFixed(3) : v));
    if (rounded === this.lastReading) return;
    this.lastReading = rounded;
    this.onReading(reading);
  }

  private tint(seconds: number) {
    const k = this.calm ? 1 : 1 - Math.exp(-seconds * 12);
    const lit = this.focus?.place.parts;
    for (const part of this.parts) {
      const hit = !lit || lit.includes(part.body);
      part.fade += ((hit ? 1 : 0.16) - part.fade) * k;
      part.glow += ((lit && hit ? 0.38 : 0) - part.glow) * k;
      part.material.opacity = part.fade;
      part.material.depthWrite = part.fade > 0.6;
      if (this.focus) part.material.emissive.set(this.focus.color);
      part.material.emissiveIntensity = part.glow;
    }
  }

  /**
   * Every term has a dot on the robot. Only the marked one has its label, beside its row in the
   * list, and a line between the two.
   */
  private placePins() {
    const { left, top } = this.insets;
    // There is only room for a label beside a panel, not above one.
    const compact = left === 0;
    const picture = this.canvas.getBoundingClientRect();
    this.pins.forEach((pin, i) => {
      const { label, line, dot } = pin;
      const { x, y } = this.onScreen(pin.place);
      const mode = !this.marked ? '' : this.marked === pin.id ? 'on' : 'off';
      const row = pin.row();
      if (row) {
        const box = row.getBoundingClientRect();
        const list = row.closest('.run-panel')!.getBoundingClientRect();
        const middle = (box.top + box.bottom) / 2;
        this.rows.set(pin.id, { middle: middle - picture.top, inView: middle > list.top && middle < list.bottom });
      }
      // While one term is explained the list is gone, so the labels stay where they were.
      const { middle, inView } = this.rows.get(pin.id) ?? { middle: top + 28 + i * 34, inView: true };
      const shown = mode === 'on' && (compact || inView);
      const labelX = compact ? 8 : left + 16;
      const labelY = compact ? top + 8 : middle - label.offsetHeight / 2;
      label.style.transform = `translate(${labelX}px, ${labelY}px)`;
      for (const element of [label, line]) element.style.visibility = shown ? '' : 'hidden';
      for (const element of [label, line, dot]) element.dataset.mode = mode;
      line.setAttribute('x1', String(labelX + label.offsetWidth));
      line.setAttribute('y1', String(labelY + label.offsetHeight / 2));
      line.setAttribute('x2', String(x));
      line.setAttribute('y2', String(y));
      dot.setAttribute('cx', String(x));
      dot.setAttribute('cy', String(y));
    });
    if (!this.robot) return;
    for (const { body, element } of this.jointMarks) {
      const { x, y } = this.onScreen({ body, offset: [0, 0, 0], parts: null });
      element.style.transform = `translate(${x}px, ${y}px)`;
    }
  }

  private onScreen(place: Place) {
    const spot = this.anchor(place).project(this.camera);
    return {
      x: ((spot.x + 1) / 2) * this.size.width,
      y: ((1 - spot.y) / 2) * this.size.height,
    };
  }

  private listenForClicks() {
    let pressed: [number, number] | null = null;
    this.canvas.addEventListener('pointerdown', (event) => {
      pressed = [event.clientX, event.clientY];
    });
    this.canvas.addEventListener('pointerup', (event) => {
      const moved = pressed && Math.hypot(event.clientX - pressed[0], event.clientY - pressed[1]);
      if (moved === null || moved > 5 || !this.robot) return;
      const box = this.canvas.getBoundingClientRect();
      const ray = new THREE.Raycaster();
      const x = ((event.clientX - box.left) / box.width) * 2 - 1;
      const y = 1 - ((event.clientY - box.top) / box.height) * 2;
      ray.setFromCamera(new THREE.Vector2(x, y), this.camera);
      const hit = ray.intersectObject(this.robot, true)[0];
      const near = hit
        ? this.pins
            .map((pin) => ({ id: pin.id, distance: this.anchor(pin.place).distanceTo(hit.point) }))
            .sort((a, b) => a.distance - b.distance)[0]
        : undefined;
      this.onPick(near?.id ?? null);
    });
  }
}

const next = new THREE.Vector3();
const turn = new THREE.Quaternion();

/** Direction on the floor that a body faces, or null when it points up or down. */
function heading(quaternion: THREE.Quaternion): number | null {
  next.set(1, 0, 0).applyQuaternion(quaternion);
  return Math.hypot(next.x, next.y) > 0.3 ? Math.atan2(next.y, next.x) : null;
}

const isInside = (object: THREE.Object3D, group: THREE.Object3D): boolean =>
  object === group || (object.parent !== null && isInside(object.parent, group));

/** The lowest points of a foot, in the foot's own frame. Enough to tell how high it is. */
function solePoints(foot: THREE.Object3D | undefined): THREE.Vector3[] {
  if (!foot) return [];
  const points: THREE.Vector3[] = [];
  for (const mesh of foot.children) {
    const position = (mesh as THREE.Mesh).geometry?.getAttribute('position');
    for (let i = 0; i < (position?.count ?? 0); i++) {
      points.push(new THREE.Vector3().fromBufferAttribute(position!, i).applyMatrix4(mesh.matrix));
    }
  }
  const height = (point: THREE.Vector3) => next.copy(point).applyMatrix4(foot.matrix).z;
  const floor = Math.min(...points.map(height));
  return points.filter((point) => height(point) < floor + 0.004);
}

class Arrow {
  readonly mesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshBasicMaterial>;

  constructor(color: number) {
    const material = new THREE.MeshBasicMaterial({ color, depthTest: false, transparent: true });
    this.mesh = new THREE.Mesh(new THREE.BufferGeometry(), material);
    this.mesh.renderOrder = 5;
    this.mesh.frustumCulled = false;
  }

  /** Along a path of points. Too short a path is not drawn. */
  draw(points: THREE.Vector3[], radius = 0.0016) {
    const end = points.at(-1)!;
    this.mesh.visible = points[0]!.distanceTo(end) > 0.004;
    if (!this.mesh.visible) return;
    const curve = new THREE.CatmullRomCurve3(points);
    const tube = new THREE.TubeGeometry(curve, points.length > 2 ? 24 : 2, radius, 8);
    const tip = new THREE.ConeGeometry(radius * 3.2, Math.min(0.018, curve.getLength() / 2), 14);
    tip.applyQuaternion(turn.setFromUnitVectors(next.set(0, 1, 0), curve.getTangentAt(1)));
    tip.translate(end.x, end.y, end.z);
    const corners = [tube, tip].flatMap((g) => [...g.toNonIndexed().getAttribute('position').array]);
    this.mesh.geometry.dispose();
    this.mesh.geometry = new THREE.BufferGeometry();
    this.mesh.geometry.setAttribute('position', new THREE.Float32BufferAttribute(corners, 3));
  }
}

function makeHints(world: THREE.Group) {
  const command = new Arrow(COMMAND);
  const actual = new Arrow(ACTUAL);
  const push = new Arrow(PUSH);
  const flat = { transparent: true, side: THREE.DoubleSide, depthWrite: false };
  const level = new THREE.Mesh(
    new THREE.PlaneGeometry(0.17, 0.2),
    new THREE.MeshBasicMaterial({ color: COMMAND, opacity: 0.28, ...flat }),
  );
  const rings = FEET.map(
    () => new THREE.Mesh(new THREE.RingGeometry(0.03, 0.036, 40), new THREE.MeshBasicMaterial(flat)),
  );
  const all = [command.mesh, actual.mesh, push.mesh, level, ...rings];
  world.add(...all);
  const hide = () => all.forEach((mesh) => (mesh.visible = false));
  return { command, actual, push, level, rings, hide };
}
