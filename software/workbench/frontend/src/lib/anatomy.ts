/** Where on the robot each part of the training logic belongs. */

/** What the picture draws while a term is chosen. */
export type Hint = 'speed' | 'turn' | 'tilt' | 'feet';

export interface Place {
  body: string;
  /** From the body's origin [m]: forward, left, up. */
  offset: readonly [number, number, number];
  /** Bodies to light up. `null` is the whole robot. */
  parts: readonly string[] | null;
  hint?: Hint;
}

export const TRUNK = 'trunk_base';
export const FEET = ['ankle_left', 'ankle_right'] as const;
const LEFT_LEG = ['yaw2roll', 'hip_l', 'upper_leg_left', 'leg', 'ankle_left'];
const RIGHT_LEG = ['bearing_roll', 'hip_l_2', 'upper_leg_right', 'leg_2', 'ankle_right'];
const LEGS = [...LEFT_LEG, ...RIGHT_LEG];
const HEAD = ['neck', 'neck_pitch', 'yaw_roll_motion', 'jaw_soft'];
/** The policy controls one joint at the start of each of these. */
export const JOINTS = [...LEGS, ...HEAD];

const place = (
  body: string,
  offset: Place['offset'],
  parts: Place['parts'],
  hint?: Hint,
): Place => ({ body, offset, parts, hint });

// The first match wins. Both engines use mostly the same words in their names.
const PLACES: [RegExp, Place][] = [
  [/^track_lin/, place(TRUNK, [0.03, 0, -0.02], [TRUNK], 'speed')],
  [/^track_ang/, place(TRUNK, [0, 0.035, 0.01], [TRUNK], 'turn')],
  [/^upright/, place(TRUNK, [-0.03, 0, 0.02], [TRUNK], 'tilt')],
  [/^body_ang_vel/, place(TRUNK, [-0.05, 0, 0], [TRUNK], 'tilt')],
  [/^pose$/, place('leg', [0, 0, 0], LEGS)],
  [/air_time/, place('ankle_right', [0, 0, 0], FEET, 'feet')],
  [/swing_height/, place('ankle_left', [0.03, 0, -0.01], FEET, 'feet')],
  [/slip/, place('ankle_right', [0.03, 0, -0.015], FEET, 'feet')],
  [/foot|feet/, place('ankle_left', [0, 0, 0], FEET, 'feet')],
  [/head_pose_bias/, place('neck', [0, 0, 0.02], HEAD)],
  [/head/, place('jaw_soft', [0, 0, 0.02], HEAD)],
  [/^body_(pose|command)/, place(TRUNK, [0, 0, 0.03], [TRUNK], 'tilt')],
  [/hip/, place('hip_l_2', [0, 0, 0], ['yaw2roll', 'hip_l', 'bearing_roll', 'hip_l_2'])],
  [/angular_momentum/, place(TRUNK, [0, 0, -0.02], null)],
  [/dof_pos_limits/, place('hip_l', [0, 0, 0], LEGS)],
  [/self_collision/, place('upper_leg_left', [0, -0.01, 0], LEGS)],
  [/action/, place('upper_leg_right', [0, 0, 0], JOINTS)],
  [/joint_vel/, place('leg_2', [0, 0, 0], JOINTS)],
  [/friction|armature/, place('upper_leg_left', [0, 0, 0], JOINTS)],
  [/joint|encoder/, place('leg', [0, 0, 0], JOINTS)],
  [/imu|ang_vel/, place(TRUNK, [-0.02, 0, -0.015], [TRUNK])],
  [/gravity/, place(TRUNK, [0, 0, 0.02], [TRUNK], 'tilt')],
  [/mass/, place(TRUNK, [0.02, 0.03, 0.02], null)],
  [/push/, place(TRUNK, [-0.05, 0, 0.01], [TRUNK])],
  [/com$|com_range/, place(TRUNK, [0, 0, -0.01], [TRUNK])],
  [/reset/, place(TRUNK, [0, 0, 0.03], null)],
  [/command|velocity/, place(TRUNK, [0.04, 0, 0], [TRUNK], 'speed')],
];
const OTHER = place(TRUNK, [0, -0.03, 0], null);

export const placeOf = (term: string): Place =>
  PLACES.find(([pattern]) => pattern.test(term))?.[1] ?? OTHER;
