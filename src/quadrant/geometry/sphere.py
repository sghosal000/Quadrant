import numpy as np


def radec_to_unit_vector(ra_rad: float, dec_rad: float) -> np.ndarray:
    """
    Convert RA and Dec in radians to a unit vector in Cartesian coordinates.
    Args:
        ra_rad (float): Right Ascension in radians
        dec_rad (float): Declination in radians
    Returns:
        ndarray: A numpy array representing the unit vector [x, y, z]
    """
    x = np.cos(dec_rad) * np.cos(ra_rad)
    y = np.cos(dec_rad) * np.sin(ra_rad)
    z = np.sin(dec_rad)

    # stack on the last axis: (3,) for scalar inputs, (N, 3) for array inputs
    return np.stack([x, y, z], axis=-1)

def unit_vector_to_radec(vec: np.ndarray) -> tuple[float, float]:
    """
    Convert a unit vector in Cartesian coordinates back to RA and DEC in radians.
    Args:
        vec (ndarray): A numpy array representing the unit vectors [x, y, z]
    Returns:
        tuple: A Tuple containing RA and DEC in radians
    """
    vec = np.asarray(vec)
    x, y, z = vec[..., 0], vec[..., 1], vec[..., 2]
    ra_rad = np.arctan2(y, x) % (2 * np.pi)
    # clip guards arcsin against float error nudging z just past ±1 (poles)
    dec_rad = np.arcsin(np.clip(z, -1.0, 1.0))

    return ra_rad, dec_rad

def angular_separation(v1: np.ndarray, v2: np.ndarray) -> float:
    """
    Calculate the angular separation between two unit vectors on the sphere.
    Args:
        v1 (ndarray): First unit vector [x, y, z]
        v2 (ndarray): Second unit vector [x, y, z]
    Returns:
        float | ndarray: Angular separation in radians, in [0, π]
    """
    v1 = np.asarray(v1)
    v2 = np.asarray(v2)
    cross_norm = np.linalg.norm(np.cross(v1, v2), axis=-1)
    dot = np.sum(v1 * v2, axis=-1)
    return np.arctan2(cross_norm, dot)


def cone_radius_to_chord(theta_rad: float) -> float:
    """
    Convert an angular cone radius to the 3-D chord radius for a ball query.
    Args:
        theta_rad (float): Angular radius in radians
    Returns:
        float | ndarray: Chord (straight-line) radius on the unit sphere
    """
    return 2 * np.sin(theta_rad / 2)