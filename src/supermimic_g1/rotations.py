"""Rotation helpers for MuJoCo's quaternions (w, x, y, z) and 3x3 matrices, in PyTorch."""

import torch


def quat_to_matrix(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = (q / q.norm(dim=-1, keepdim=True)).unbind(-1)
    rows = [
        1 - 2 * (y * y + z * z),
        2 * (x * y - w * z),
        2 * (x * z + w * y),
        2 * (x * y + w * z),
        1 - 2 * (x * x + z * z),
        2 * (y * z - w * x),
        2 * (x * z - w * y),
        2 * (y * z + w * x),
        1 - 2 * (x * x + y * y),
    ]
    return torch.stack(rows, dim=-1).unflatten(-1, (3, 3))


def quat_multiply(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, av, bw, bv = a[..., :1], a[..., 1:], b[..., :1], b[..., 1:]
    w = aw * bw - (av * bv).sum(-1, keepdim=True)
    return torch.cat([w, aw * bv + bw * av + torch.linalg.cross(av, bv)], dim=-1)


def turn_to_quat(turn: torch.Tensor) -> torch.Tensor:
    """`turn` is an axis times an angle in radians."""
    angle = turn.norm(dim=-1, keepdim=True)
    scale = torch.where(angle > 1e-8, (angle / 2).sin() / angle.clamp(min=1e-8), 0.5)
    return torch.cat([(angle / 2).cos(), scale * turn], dim=-1)


def quat_to_turn(q: torch.Tensor) -> torch.Tensor:
    q = torch.where(q[..., :1] < 0, -q, q)  # the short way round
    length = q[..., 1:].norm(dim=-1, keepdim=True)
    angle = 2 * torch.atan2(length, q[..., :1])
    return torch.where(length > 1e-8, angle / length.clamp(min=1e-8), 2.0) * q[..., 1:]


def turn_to_matrix(turn: torch.Tensor) -> torch.Tensor:
    """For the small turns of one control step. A series, so gradients stay clean at zero."""
    x, y, z = turn.unbind(-1)
    square = x * x + y * y + z * z
    s = 1 - square / 6 * (1 - square / 20 * (1 - square / 42))
    c = 0.5 * (1 - square / 12 * (1 - square / 30))
    d = 1 - c * square
    rows = [
        d + c * x * x,
        c * x * y - s * z,
        c * x * z + s * y,
        c * x * y + s * z,
        d + c * y * y,
        c * y * z - s * x,
        c * x * z - s * y,
        c * y * z + s * x,
        d + c * z * z,
    ]
    return torch.stack(rows, dim=-1).unflatten(-1, (3, 3))


def rotate(matrix: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    return (matrix @ vector.unsqueeze(-1)).squeeze(-1)


def rotate_back(matrix: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    return (vector.unsqueeze(-2) @ matrix).squeeze(-2)
