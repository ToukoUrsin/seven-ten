"""okiagari.py: the daruma's motion, computed, never keyframed by hand.

A self-righting toy (okiagari-koboshi): a body of revolution whose bottom is a sphere of radius R and whose centre of
mass sits d below that sphere's centre (the clay weight). It rolls without slipping on a flat floor. Planar Lagrangian
in the tilt angle th (rolling plane at azimuth phi):
    M(th) th'' + m R d sin(th) th'^2 + m g d sin(th) = -c th' - mu sign(th') (rolling resistance)
    M(th) = m (R^2 + d^2 - 2 R d cos th) + I_G
Rolling: the sphere centre moves -R*th along the rolling direction. A slow yaw precession is added from the
off-plane spin a real toy picks up. Pure numpy (RK4 at 2400 Hz), deterministic: same keys on every machine.
"""
import math
import numpy as np

G = 9.81


class Daruma:
    def __init__(self, R=0.052, d=0.022, m=0.12, k_gyr=0.030, c=0.00050, mu=0.00010):
        self.R, self.d, self.m, self.I = R, d, m, m * k_gyr ** 2
        self.c, self.mu = c, mu

    def acc(self, th, w, ext=0.0):
        R, d, m = self.R, self.d, self.m
        M = m * (R * R + d * d - 2 * R * d * math.cos(th)) + self.I
        tq = -m * R * d * math.sin(th) * w * w - m * G * d * math.sin(th) - self.c * w - self.mu * math.tanh(w / 0.05) + ext
        return tq / M

    def simulate(self, th0, w0, seconds, fps=24, sub=100, release_t=0.0, kicks=(), drive=None):
        """Returns per-frame (t, th, w, x_roll). Before release_t the toy is held at th0 (pinned by a fallen slipper).
        kicks: [(t, impulse_w)] sudden changes of angular velocity (aftershock jolts through the floor).
        drive(t, th, w): an extra torque (N m), the toy's own effort when it acts; the rolling physics stays the same."""
        dt = 1.0 / (fps * sub)
        n = int(round(seconds * fps)) + 1
        th, w, x = th0, w0, 0.0
        out = []
        kicks = sorted(kicks)
        ki = 0
        t = 0.0
        for f in range(n):
            out.append((t, th, w, x))
            for _ in range(sub):
                while ki < len(kicks) and kicks[ki][0] <= t:
                    w += kicks[ki][1]; ki += 1
                if t < release_t:
                    t += dt; continue
                e = drive(t, th, w) if drive else 0.0
                a1 = self.acc(th, w, e); k1 = (w, a1)
                a2 = self.acc(th + 0.5 * dt * k1[0], w + 0.5 * dt * k1[1], e); k2 = (w + 0.5 * dt * k1[1], a2)
                a3 = self.acc(th + 0.5 * dt * k2[0], w + 0.5 * dt * k2[1], e); k3 = (w + 0.5 * dt * k2[1], a3)
                a4 = self.acc(th + dt * k3[0], w + dt * k3[1], e); k4 = (w + dt * k3[1], a4)
                dth = dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
                w += dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
                th += dth
                x += -self.R * dth
                t += dt
        return np.array(out)


def pose(daruma, track, phi0, yaw_rate=0.25, yaw_amp=0.18, base=(0.0, 0.0)):
    """World pose per frame from a simulated track: location of the body origin (bottom pole when upright) and a
    rotation matrix. Body frame: +Z up through the head, the face looks along body +X... the caller orients it.
    The rolling plane turns slowly (precession) so successive swings are not identical."""
    R = daruma.R
    poses = []
    for t, th, w, x in track:
        phi = phi0 + yaw_amp * math.sin(yaw_rate * 2 * math.pi * t)
        u = np.array([math.cos(phi), math.sin(phi), 0.0])          # rolling direction
        axis = np.array([-u[1], u[0], 0.0])                         # tilt axis (horizontal, perpendicular)
        # rotation by -th about axis: tilts the head toward +u for positive th
        c, s = math.cos(th), math.sin(th)
        K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        Rm = np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * (K @ K)
        # sphere centre: above the contact point; contact point moves with rolling
        centre = np.array([base[0], base[1], R]) + u * (-x)  # rolling moves the centre toward the tilt side
        # body origin = bottom pole = centre - Rm @ (0,0,R)
        origin = centre - Rm @ np.array([0.0, 0.0, R])
        poses.append((origin, Rm))
    return poses


if __name__ == "__main__":
    D = Daruma()
    tr = D.simulate(1.38, 0.0, 4.0, release_t=1.0, kicks=[(1.0, -1.5)])
    for f in list(range(0, 97, 3)):
        t, th, w, x = tr[f]
        print("f%3d t=%.2f th=%6.1f deg  w=%6.2f  x=%6.3f" % (f + 1, t, math.degrees(th), w, x))
