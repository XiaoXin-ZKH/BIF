import torch


# DRUGS normalizer from the original DRUGSDataset.
DRUGS_NORMALIZER = torch.tensor(
    [-16.8567, 16.6408, -10.4640, 10.6586, -7.1461, 7.4427],
    dtype=torch.float32,
)


def safe_torch_load(path: str):
    """
    Compatible with torch versions where torch.load may default to weights_only=True.
    """
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def to_float_tensor(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().float()
    return torch.as_tensor(x, dtype=torch.float32)


def get_subdir(mode: str) -> str:
    if mode == "test":
        return "test_1000"
    return mode


def make_coord_from_item_qm9_aligned(
    item: dict,
    n_eigenfuncs: int,
    normalizer: torch.Tensor = DRUGS_NORMALIZER,
):
    """
    DRUGS preprocessing aligned with the provided QM9Dataset standard.

    The key alignment is eig_vals:
        eig_vals = item["eig_vals"][:n_eigenfuncs]
        if num_nodes <= n_eigenfuncs:
            zero_val = torch.zeros(n_eigenfuncs - num_nodes + 1)
            zero_val = torch.clamp(zero_val, min=1e-8)
            eig_vals = torch.cat((eig_vals, zero_val), dim=0)

    This intentionally does NOT silently replace missing eig_vals with zeros.
    If item["eig_vals"] is absent, it raises KeyError, because silently faking
    eig_vals can make training diverge or produce NaN.
    """
    min_x, max_x, min_y, max_y, min_z, max_z = normalizer

    x = to_float_tensor(item["x"])
    eig_vecs = to_float_tensor(item["eig_vecs"])[:, :n_eigenfuncs]
    eig_vals = to_float_tensor(item["eig_vals"])[:n_eigenfuncs]
    pos = to_float_tensor(item["pos"]).clone()

    # scale the coordinates to [0, 1]
    pos[:, 0] = (pos[:, 0] - min_x) / (max_x - min_x)
    pos[:, 1] = (pos[:, 1] - min_y) / (max_y - min_y)
    pos[:, 2] = (pos[:, 2] - min_z) / (max_z - min_z)

    # scale the coordinates to [-1, 1]
    pos = pos * 2 - 1

    # CoM
    pos = pos - pos.mean(dim=0, keepdim=True)

    num_nodes = x.shape[0]

    if num_nodes <= n_eigenfuncs:
        # Padding by zeros for graph Laplacian eigenvectors.
        zero_vec = torch.zeros(
            num_nodes,
            n_eigenfuncs - num_nodes + 1,
            dtype=eig_vecs.dtype,
        )
        zero_vec = torch.clamp(zero_vec, min=1e-8)
        eig_vecs = torch.cat((eig_vecs, zero_vec), dim=1)

        # Padding by zeros for graph Laplacian eigenvalues.
        # This exactly follows the QM9Dataset reference.
        zero_val = torch.zeros(
            n_eigenfuncs - num_nodes + 1,
            dtype=eig_vals.dtype,
        )
        zero_val = torch.clamp(zero_val, min=1e-8)
        eig_vals = torch.cat((eig_vals, zero_val), dim=0)

    coord = torch.cat([eig_vecs, x, pos], dim=1).float()
    eig_vals = eig_vals.float()

    return coord, eig_vals, int(num_nodes)


def assert_sample_finite(coord: torch.Tensor, eig_vals: torch.Tensor, filename: str = ""):
    if not torch.isfinite(coord).all():
        raise RuntimeError(f"Non-finite coord detected in {filename}")
    if not torch.isfinite(eig_vals).all():
        raise RuntimeError(f"Non-finite eig_vals detected in {filename}")
