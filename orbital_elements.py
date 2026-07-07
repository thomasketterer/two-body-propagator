import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D


mu_can = 1 
DU_can = 1 
TU_can = 1 

DU = 6378.137    # km
mu = 398600.4418 # km³/s²
TU = np.sqrt(DU**3 / mu)  # seconds

I = np.array([1, 0, 0])
J = np.array([0, 1, 0])
K = np.array([0, 0, 1])

def find_orbit():# hard coded r and v for now, input later
    r = ((3*np.sqrt(3))/4)*I + (3*J)/4 # DU
    print(r)
    r_mag = np.linalg.norm(r)
    v = I/(-2*np.sqrt(2)) + (np.sqrt(3)/(2*np.sqrt(2)))*J + K/np.sqrt(2) # DU/TU
    print(v)
    v_mag = np.linalg.norm(v)

    h = np.cross(r, v)
    h_mag = np.linalg.norm(h)
    p = h_mag**2/mu_can # DU

    e = (1/mu_can)*((v_mag**2-(mu_can/r_mag))*r - np.dot(r, v)*v)
    e_mag = np.linalg.norm(e)

    n = np.cross(K, h)
    n_mag = np.linalg.norm(n)

    i = np.arccos(np.clip(np.dot(h, K)/h_mag, -1, 1))

    Omega = np.arccos(np.clip(np.dot(n, I)/n_mag, -1, 1))
    if np.dot(n, J) < 0:
        Omega = 2*np.pi - Omega

    omega = np.arccos(np.clip(np.dot(n, e)/(n_mag*e_mag), -1, 1))
    if np.dot(e, K) < 0:
        omega = 2*np.pi - omega

    Pi = np.arccos(np.clip(np.dot(e, I)/e_mag, -1, 1))

    nu_0 = np.arccos(np.clip(np.dot(e, r)/(e_mag*r_mag), -1, 1))
    if np.dot(r, v) < 0:
        nu_0 = 2*np.pi - nu_0

    a = p/(1-e_mag**2)

    print(f"p: {p:.4f} DU | e: {e_mag:.4f} | i: {np.degrees(i):.4f}° | Ω: {np.degrees(Omega):.4f}° | ω: {np.degrees(omega):.4f}° | ν₀: {np.degrees(nu_0):.4f}°")
    return p, e_mag, i, Omega, omega, nu_0, r, v, a


def propagate(t, p, e, i, Omega, omega, nu_0, mu=1.0):
    a = p/(1-e**2) # Semi-Major Axis
    n = np.sqrt(mu/a**3) # rad/TU | Mean Motion (Average Angular Rate)
    E_0 = 2*np.arctan(np.sqrt((1-e)/(1+e))*np.tan(nu_0/2)) # Initial Eccentric Anomaly 
    M_0 = E_0 - e*np.sin(E_0) # Initial Mean Anomaly
    M = M_0 + n*t # Mean Anomaly at any time t
    E = kepler(M, e) # Eccentric Anomaly at time t
    nu = 2*np.arctan2(np.sqrt(1+e)*np.sin(E/2), np.sqrt(1-e)*np.cos(E/2)) # True anomaly at time t
    r = p/(1+e*np.cos(nu)) # Scalar Radius at time t
    r_pqw = r*np.array([np.cos(nu), np.sin(nu), 0]) # Radius vector in PQW frame
    v_pqw = np.sqrt(mu/p)*np.array([-np.sin(nu), e + np.cos(nu), 0]) # Velocity vector in PQW frame
    Q = perifocal_to_eci(p, e, i, Omega, omega)  # Rotation Matrix
    r_eci = Q @ r_pqw
    v_eci = Q @ v_pqw
    return r_eci, v_eci

def kepler(M, e, tol=1e-10):
    E = M
    for _ in range(1000):
        dE = (M - E + e*np.sin(E))/(1 - e*np.cos(E))
        E += dE
        if abs(dE) < tol:
            break
    return E

def perifocal_to_eci(p, e, i, Omega, omega):
    R3_Omega = np.array([[ np.cos(Omega), np.sin(Omega), 0],
                          [-np.sin(Omega), np.cos(Omega), 0],
                          [ 0,             0,             1]])
    
    R1_i     = np.array([[1, 0,          0         ],
                          [0, np.cos(i), np.sin(i) ],
                          [0,-np.sin(i), np.cos(i) ]])
    
    R3_omega = np.array([[ np.cos(omega), np.sin(omega), 0],
                          [-np.sin(omega), np.cos(omega), 0],
                          [ 0,             0,             1]])
    
    return R3_Omega.T @ R1_i.T @ R3_omega.T

def validate(r, v, r_prop, v_prop):
    print(f"Initial  r: {r}  |  mag: {np.linalg.norm(r):.4f} DU")
    print(f"Prop     r: {r_prop}  |  mag: {np.linalg.norm(r_prop):.4f} DU")
    print(f"Initial  v: {v}  |  mag: {np.linalg.norm(v):.4f} DU/TU")
    print(f"Prop     v: {v_prop}  |  mag: {np.linalg.norm(v_prop):.4f} DU/TU")

def plot_orbit(p, e, i, Omega, omega, nu_0, mu=1.0, points=1000):
    nu = np.linspace(0, 2*np.pi, points)
    r = p / (1 + e * np.cos(nu))
    
    x_pqw = r * np.cos(nu)
    y_pqw = r * np.sin(nu)
    z_pqw = np.zeros(points)
    
    Q = perifocal_to_eci(p, e, i, Omega, omega)
    r_eci = Q @ np.array([x_pqw, y_pqw, z_pqw])
    
    u = np.linspace(0, 2*np.pi, 50)
    v = np.linspace(0, np.pi, 50)
    xe = np.outer(np.cos(u), np.sin(v))
    ye = np.outer(np.sin(u), np.sin(v))
    ze = np.outer(np.ones(50), np.cos(v))
    
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(r_eci[0], r_eci[1], r_eci[2], 'b-', linewidth=1.5, label='Orbit')
    ax.plot_surface(xe, ye, ze, color='dodgerblue', alpha=0.3)
    ax.set_xlabel('I (DU)')
    ax.set_ylabel('J (DU)')
    ax.set_zlabel('K (DU)')
    ax.legend()
    plt.tight_layout()
    sat, = ax.plot([], [], [], 'ro', markersize=6)

    def update(frame):
        r_sat, _ = propagate(frame, p, e, i, Omega, omega, nu_0)
        sat.set_data([r_sat[0]], [r_sat[1]])
        sat.set_3d_properties([r_sat[2]])
        return sat,

    T = 2 * np.pi * np.sqrt((p / (1 - e**2))**3 / mu)
    frames = np.linspace(0, T, 200)

    ani = FuncAnimation(fig, update, frames=frames, interval=1, blit=False)
    plt.show()

if __name__ == "__main__":
    p, e_mag, i, Omega, omega, nu_0, r, v, a = find_orbit()
    # T = 2 * np.pi * np.sqrt(a**3 / mu_can)
    # r_prop, v_prop = propagate(T, p, e_mag, i, Omega, omega, nu_0)
    # validate(r, v, r_prop, v_prop)
    plot_orbit(p, e_mag, i, Omega, omega, nu_0)
    # plot_orbit(p, e_mag, i, Omega, omega)