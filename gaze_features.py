import numpy as np
from scipy.spatial.transform import Rotation

FEATURE_NAMES = [f'{eye}_{name}' for eye in ('eye_a','eye_b') for name in ('iris_u','iris_v','aperture','iris_radius','width')] + ['eye_a_cx','eye_a_cy','eye_b_cx','eye_b_cy','face_cx','face_cy','interocular','rot_x','rot_y','rot_z']

def extract_features(result, width, height):
    if not result.face_landmarks or not result.facial_transformation_matrixes:
        return None
    lm = result.face_landmarks[0]
    if len(lm) != 478: return None
    xy = np.array([[p.x,p.y] for p in lm], dtype=np.float64)
    # Both axes in units of image width for Euclidean geometry.
    q = xy * [1., height/width]
    eyes = eye_geometry(xy, q)
    if eyes is None: return None
    vals, centers = eyes
    face_center = (xy[:468].min(axis=0)+xy[:468].max(axis=0))/2
    interocular = np.linalg.norm((centers[1]-centers[0])*[1.,height/width])
    matrix = np.asarray(result.facial_transformation_matrixes[0])[:3,:3]
    U, _, Vt = np.linalg.svd(matrix)
    R = U@Vt
    if np.linalg.det(R)<0:
        U[:,-1] *= -1; R = U@Vt
    angles = Rotation.from_matrix(R).as_euler('xyz')
    f = np.asarray([*vals,*centers[0],*centers[1],*face_center,interocular,*angles],dtype=np.float32)
    return f if np.isfinite(f).all() else None


def eye_geometry(xy, q):
    vals, centers = [], []
    for a,b,top,bottom,iris in [(33,133,159,145,468),(362,263,386,374,473)]:
        axis = q[b]-q[a]
        size = np.linalg.norm(axis)
        if size < 1e-6: return None
        u = axis/size; v = np.array([-u[1], u[0]])
        center = (q[a]+q[b])/2
        offset = q[iris]-center
        aperture = abs(np.dot(q[bottom]-q[top], v))/size
        radius = np.linalg.norm(q[iris+1:iris+5]-q[iris], axis=1).mean()/size
        vals.extend([offset@u/size, offset@v/size, aperture, radius, size])
        centers.append((xy[a]+xy[b])/2)
    return vals, centers


def eye_apertures(landmarks, width, height):
    if not landmarks or len(landmarks[0]) != 478:
        return None
    xy = np.asarray([(point.x, point.y) for point in landmarks[0]])
    eyes = eye_geometry(xy, xy * [1., height / width])
    if eyes is None:
        return None
    apertures = np.asarray([eyes[0][2], eyes[0][7]])
    return apertures if np.isfinite(apertures).all() else None
