import numpy as np
from get_geom import get_geom
from vis import vis
from Build_A_RHS import Build_A_RHS
from Local_coord import Local_coord

airfoil = np.loadtxt("NACA2412.txt")  # (n_af, 2) x, y

span = 15
r_chord = 3
t_chord = 2
sweep = np.radians(15.0)
dihedral = np.radians(0.0)
n_spanwise = int(13)
n_chordwise = len(airfoil)
wake_panels = 5
V_inf = 50.0
alpha = np.radians(0.0)

# geom -> (Ns, Nc, 3), collocation_point -> (Ns-1, Nc-1, 3)
geom,TE,collocation_point,normals, wake_grid = get_geom(airfoil,span,n_spanwise,n_chordwise,sweep,r_chord,t_chord)
vis(geom,collocation_point,wake_grid)
r, S, Lc, sig = Local_coord(geom,collocation_point,V_inf,alpha)
A, RHS = Build_A_RHS(geom,Lc,r,collocation_point,wake_grid,wake_panels,source_s=sig)

# Solve the system of equation for doublet strength mu
mu1 = np.linalg.solve(A,RHS)

print("Ns =", n_spanwise, " Nc =", n_chordwise)
print("(Ns-1)*(Nc-1) =", (n_chordwise-1)*(n_spanwise-1))
print("A.shape =", A.shape)
print("RHS.shape =", RHS.shape)

# Reshape vector mu1 into matrix of panel
iB = n_chordwise - 1
jB = 2*(n_spanwise - 1)
mu = np.zeros((n_chordwise, 2*n_spanwise-2))
mu[0:iB, 0:jB] = np.reshape(mu1, (iB, jB))
