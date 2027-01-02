"""MuJoCo Warp's ``set_const_0`` with one kernel launch where the original needs hundreds.

Randomizing the mass centers and armatures of the robots that start a new episode makes Newton call
``set_const_0``, which with thousands of robots happens at almost every step. MuJoCo Warp 3.17 finds
the inverse weights by solving ``M x = b`` for one right-hand side after another: one per degree of
freedom, six per body, one per actuator, each with two or three launches ("TODO(team): more
efficient approach"). Launching costs more than computing here, so the GPU mostly waits.

This version inverts the small inertia matrix once, one thread per column, and reads every inverse
weight from it. The results are the same up to rounding; ``tests/test_inverse_weights.py`` compares
them with the original. It applies to models whose inertia is stored in dense blocks, as for this
robot, and hands every other model to the original.

The launches that are left are recorded once and replayed as a graph, as Isaac Lab does with the
physics step: otherwise Python prepares each of them again at every call.

``set_const_0`` follows mujoco_warp/_src/set_const.py (Apache-2.0, Copyright 2025 The Newton Developers).
"""

import contextlib
import gc
import hashlib
import inspect
import logging
import operator

import mujoco_warp
import numpy as np
import warp as wp
from mujoco_warp._src import set_const as original
from mujoco_warp._src import smooth, types

logger = logging.getLogger(__name__)

original_set_const_0 = original.set_const_0
# The version this replaces. Another one may compute more, so it is then left alone.
ORIGINAL_SHA256 = "abdb921f9856feb333d4e2bf06262ec9c87e6d99d3e8d07c17ece3d94ade2d37"
use_graph = True  # off only to look at the single kernels, which a graph hides


@wp.kernel(enable_backward=False)
def _invert_inertia(
    block_start: wp.array[int],
    block_size: wp.array[int],
    qLD_block_adr: wp.array[int],
    L_in: wp.array2d[float],
    D_in: wp.array2d[float],
    inverse_out: wp.array3d[float],
):
    """Solve ``U' U x = e`` for one column, with U the upper factor of the column's block."""
    world, column = wp.tid()
    for i in range(inverse_out.shape[2]):
        inverse_out[world, column, i] = 0.0
    start = block_start[column]
    size = block_size[column]
    adr = qLD_block_adr[start]
    if adr == wp.static(types.Q_LD_BLOCK_COMPACT):
        inverse_out[world, column, column] = D_in[world, column]
        return
    first = column - start  # x is zero before this row in the forward pass
    for i in range(first, size):
        value = wp.where(i == first, 1.0, 0.0)
        for k in range(first, i):
            value -= L_in[world, adr + k * size + i] * inverse_out[world, column, start + k]
        inverse_out[world, column, start + i] = value / L_in[world, adr + i * size + i]
    for reverse in range(size):
        i = size - 1 - reverse
        value = inverse_out[world, column, start + i]
        for k in range(i + 1, size):
            value -= L_in[world, adr + i * size + k] * inverse_out[world, column, start + k]
        inverse_out[world, column, start + i] = value / L_in[world, adr + i * size + i]


@wp.kernel(enable_backward=False)
def _dof_diagonal(inverse_in: wp.array3d[float], dof_A_diag_out: wp.array2d[float]):
    world, dof = wp.tid()
    dof_A_diag_out[world, dof] = inverse_in[world, dof, dof]


@wp.kernel(enable_backward=False)
def _body_diagonal(
    body_parentid: wp.array[int],
    body_rootid: wp.array[int],
    body_dofadr: wp.array[int],
    body_dofnum: wp.array[int],
    dof_parentid: wp.array[int],
    subtree_com_in: wp.array2d[wp.vec3],
    xipos_in: wp.array2d[wp.vec3],
    cdof_in: wp.array2d[wp.spatial_vector],
    inverse_in: wp.array3d[float],
    body_A_diag_out: wp.array3d[float],
):
    """Diagonal of ``J inv(M) J'``, with J the body's Jacobian: three rows linear, three angular."""
    world, body = wp.tid()
    moved = body
    while moved > 0 and body_dofnum[moved] == 0:
        moved = body_parentid[moved]
    linear = wp.vec3(0.0)
    angular = wp.vec3(0.0)
    if moved > 0:
        offset = xipos_in[world, body] - subtree_com_in[world, body_rootid[body]]
        last = body_dofadr[moved] + body_dofnum[moved] - 1
        i = last
        while i >= 0:
            cdof_i = cdof_in[world, i]
            angular_i = wp.spatial_top(cdof_i)
            linear_i = wp.spatial_bottom(cdof_i) + wp.cross(angular_i, offset)
            j = last
            while j >= 0:
                cdof_j = cdof_in[world, j]
                angular_j = wp.spatial_top(cdof_j)
                linear_j = wp.spatial_bottom(cdof_j) + wp.cross(angular_j, offset)
                weight = inverse_in[world, i, j]
                linear += weight * wp.cw_mul(linear_i, linear_j)
                angular += weight * wp.cw_mul(angular_i, angular_j)
                j = dof_parentid[j]
            i = dof_parentid[i]
    for axis in range(3):
        body_A_diag_out[world, body, axis] = linear[axis]
        body_A_diag_out[world, body, 3 + axis] = angular[axis]


@wp.kernel(enable_backward=False)
def _actuator_acceleration(
    moment_rownnz_in: wp.array2d[int],
    moment_rowadr_in: wp.array2d[int],
    moment_colind_in: wp.array2d[int],
    actuator_moment_in: wp.array2d[float],
    inverse_in: wp.array3d[float],
    actuator_acc0_out: wp.array2d[float],
):
    """Length of ``inv(M) moment``."""
    world, actuator = wp.tid()
    count = moment_rownnz_in[world, actuator]
    first = moment_rowadr_in[world, actuator]
    squared = float(0.0)
    for dof in range(inverse_in.shape[1]):
        value = float(0.0)
        for k in range(first, first + count):
            value += inverse_in[world, moment_colind_in[world, k], dof] * actuator_moment_in[world, k]
        squared += value * value
    actuator_acc0_out[world, actuator] = wp.sqrt(squared)


def _blocks(m: types.Model) -> tuple[wp.array, wp.array] | None:
    """First dof and size of the dense block of each dof, or None if a dof is outside of them."""
    found = getattr(m, "_dense_blocks", None)
    if found is None:
        start, size = np.full(m.nv, -1, dtype=np.int32), np.zeros(m.nv, dtype=np.int32)
        for tile in m.M_tiles:
            for first in tile.adr.numpy():
                start[first : first + tile.size], size[first : first + tile.size] = first, tile.size
        device = m.qLD_block_adr.device
        found = (start >= 0).all() and (wp.array(start, device=device), wp.array(size, device=device))
        m._dense_blocks = found
    return found or None


class _Recording:
    """The launches for one model and its data as a graph, and the arrays it was recorded with."""

    def __init__(self):
        self.parts = []  # also keeps the arrays alive that the graph points to
        self.graph = None


def set_const_0(m: types.Model, d: types.Data, restore: bool = True) -> None:
    """Compute what depends on ``qpos0``; same contract as ``mujoco_warp.set_const_0``."""
    # Tendons, mocap bodies and adhesion would only repeat the original here; this robot has none.
    blocks = None if m.ntendon or m.nmocap or m.nacttrnbody or not m.nv else _blocks(m)
    if blocks is None:
        original_set_const_0(m, d, restore)
        return
    device = d.qpos.device
    if not use_graph or device.is_capturing:
        _compute(m, d, restore, blocks)
        return
    recording = getattr(m, "_set_const_0_recording", None)
    if recording is None:
        recording = m._set_const_0_recording = _Recording()
    parts = [restore, *vars(m.opt).values(), *vars(m).values(), *vars(d).values()]
    if len(parts) != len(recording.parts) or not all(map(operator.is_, parts, recording.parts)):
        # Another array needs another graph. Setting up a simulation replaces a few, so record at the next call.
        recording.parts, recording.graph = parts, None
        _compute(m, d, restore, blocks)
        return
    if recording.graph is None:
        recording.graph = _record(device, lambda: _compute(m, d, restore, blocks))
    wp.capture_launch(recording.graph)


def _record(device: wp.Device, function) -> wp.Graph:
    """Like Isaac Lab's ``capture_graph``: on a stream of its own, and no garbage collection meanwhile."""
    stream = wp.ScopedStream(wp.Stream(device)) if device.is_cuda else contextlib.nullcontext()
    collecting = gc.isenabled()
    gc.disable()
    try:
        with stream, wp.ScopedCapture(device=device) as capture:
            function()
    finally:
        if collecting:
            gc.enable()
    return capture.graph


def _compute(m: types.Model, d: types.Data, restore: bool, blocks: tuple[wp.array, wp.array]) -> None:
    qpos = wp.clone(d.qpos)
    wp.launch(original._copy_qpos0_to_qpos, dim=(d.nworld, m.nq), inputs=[m.qpos0], outputs=[d.qpos])
    _update_position(m, d)

    if m.neq:
        wp.launch(
            original._compute_eq_data0,
            dim=(m.eq_data.shape[0], m.neq),
            inputs=[m.eq_type, m.eq_obj1id, m.eq_obj2id, m.eq_objtype, d.xpos, d.xquat, d.xmat],
            outputs=[m.eq_data],
        )

    inverse = wp.empty((d.nworld, m.nv, m.nv), dtype=float)
    dof_A_diag = wp.empty((d.nworld, m.nv), dtype=float)
    body_A_diag = wp.empty((d.nworld, m.nbody, 6), dtype=float)
    wp.launch(
        _invert_inertia,
        dim=(d.nworld, m.nv),
        inputs=[*blocks, m.qLD_block_adr, d.qLD, d.qLDiagInv],
        outputs=[inverse],
    )
    wp.launch(_dof_diagonal, dim=(d.nworld, m.nv), inputs=[inverse], outputs=[dof_A_diag])
    wp.launch(
        original._finalize_dof_invweight0,
        dim=(m.dof_invweight0.shape[0], m.nv),
        inputs=[m.dof_jntid, m.jnt_type, m.jnt_dofadr, dof_A_diag],
        outputs=[m.dof_invweight0],
    )
    wp.launch(
        _body_diagonal,
        dim=(d.nworld, m.nbody),
        inputs=[
            m.body_parentid,
            m.body_rootid,
            m.body_dofadr,
            m.body_dofnum,
            m.dof_parentid,
            d.subtree_com,
            d.xipos,
            d.cdof,
            inverse,
        ],
        outputs=[body_A_diag],
    )
    wp.launch(
        original._finalize_body_invweight0,
        dim=(m.body_invweight0.shape[0], m.nbody),
        inputs=[m.body_weldid, body_A_diag],
        outputs=[m.body_invweight0],
    )
    if m.nactuator:
        wp.launch(
            _actuator_acceleration,
            dim=(m.actuator_acc0.shape[0], m.nactuator),
            inputs=[d.moment_rownnz, d.moment_rowadr, d.moment_colind, d.actuator_moment, inverse],
            outputs=[m.actuator_acc0],
        )
    if m.ncam:
        wp.launch(
            original._compute_cam_pos0,
            dim=(max(m.cam_pos0.shape[0], m.cam_poscom0.shape[0], m.cam_mat0.shape[0]), m.ncam),
            inputs=[m.cam_bodyid, m.cam_targetbodyid, d.cam_xpos, d.cam_xmat, d.xpos, d.subtree_com],
            outputs=[m.cam_pos0, m.cam_poscom0, m.cam_mat0],
        )
    if m.nlight:
        wp.launch(
            original._compute_light_pos0,
            dim=(max(m.light_pos0.shape[0], m.light_poscom0.shape[0], m.light_dir0.shape[0]), m.nlight),
            inputs=[m.light_bodyid, m.light_targetbodyid, d.light_xpos, d.light_xdir, d.xpos, d.subtree_com],
            outputs=[m.light_pos0, m.light_poscom0, m.light_dir0],
        )

    wp.copy(d.qpos, qpos)
    if restore:
        _update_position(m, d)


def _update_position(m: types.Model, d: types.Data) -> None:
    """Everything that set_const_0 derives from ``d.qpos``."""
    smooth.kinematics(m, d)
    smooth.com_pos(m, d)
    smooth.camlight(m, d)
    smooth.flex(m, d)
    smooth.tendon(m, d)
    smooth.crb(m, d)
    smooth.tendon_armature(m, d)
    smooth.factor_m(m, d)
    smooth.transmission(m, d)


def original_sha256() -> str:
    return hashlib.sha256(inspect.getsource(original_set_const_0).encode()).hexdigest()


def install() -> bool:
    """Make Newton use the version above. Returns whether it does."""
    if original_sha256() != ORIGINAL_SHA256:
        logger.warning("MuJoCo Warp's set_const_0 has changed: training uses it as it is. Check if it is still slow.")
        return False
    mujoco_warp.set_const_0 = set_const_0
    return True
