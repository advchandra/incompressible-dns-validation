import numpy
import math 
import matplotlib.pyplot as plt
from numba import njit

length = math.pi
height = math.pi
width = math.pi
M = 129
N = 129
O = 129
delta_x = length/(M-1)

m1 = M
n1 = N-1
o1 = O-1
m2 = M-1
n2 = N
o2 = O-1
m3 = M-1
n3 = N-1
o3 = O
u_nodes = m1*n1*o1
v_nodes = m2*n2*o2
w_nodes = m3*n3*o3
p_nodes = (N-1)*(M-1)*(O-1)

v1 = 5.0
v2 = 3.0
viscosity = 1.0/1600.0
density = 1.0
delta_t = 0.001 
t_end = 20.0
n_steps = int(round(t_end/delta_t))
k_viscosity = viscosity/density
F = (delta_t)/(delta_x)
coeff = (k_viscosity*delta_t)/(delta_x*delta_x)

# matrix arrays

u = numpy.zeros(u_nodes)
u_prev = numpy.zeros(u_nodes)
grad_px = numpy.zeros(u_nodes)

v = numpy.zeros(v_nodes)
v_prev = numpy.zeros(v_nodes)
grad_py = numpy.zeros(u_nodes)

w = numpy.zeros(w_nodes)
w_prev = numpy.zeros(w_nodes)
grad_pz = numpy.zeros(u_nodes)

Ap = numpy.zeros(p_nodes)
Ae = numpy.zeros(p_nodes)
Aw = numpy.zeros(p_nodes)
An = numpy.zeros(p_nodes)
As = numpy.zeros(p_nodes)
At = numpy.zeros(p_nodes)
Ab = numpy.zeros(p_nodes)

pressure = numpy.ones(p_nodes)
vel_div = numpy.zeros(p_nodes)

# fill the arrays

@njit
def obtain_x_velocity(u, u_prev, v, w):
    n = 0
    vel = numpy.zeros(u_nodes)
    for i in range(0,o1):
        for j in range(0,n1):
            for k in range(0,m1):
                if (k == 0 or k == m1-1):
                    vel[n] = 0.0
                else:
                    uN = u[n]
                    if (j < n1-1):
                        uN = u[n+m1]
                    uS = u[n]
                    if (j > 0):
                        uS = u[n-m1]
                    uT = u[n]    
                    if (i < o1-1):
                        uT = u[n+m1*n1]
                    uB = u[n]
                    if (i > 0):
                        uB = u[n-m1*n1]
                    vn = ((v[(i)*(m2*n2) + (j)*m2 + k-1 + m2] + v[(i)*(m2*n2) + (j)*m2 + k + m2])/2.0)
                    vs = ((v[(i)*(m2*n2) + (j)*m2 + k-1] + v[(i)*(m2*n2) + (j)*m2 + k])/2.0)
                    wt = ((w[(i)*(m3*n3) + (j)*m3 + k-1 + m3*n3] + w[(i)*(m3*n3) + (j)*m3 + k + m3*n3])/2.0)
                    wb = ((w[(i)*(m3*n3) + (j)*m3 + k-1] + w[(i)*(m3*n3) + (j)*m3 + k])/2.0)
                    diff_flux = coeff*(u[n+1] + u[n-1] + uN + uS + uT + uB - 6.0*u[n])
                    conv_flux = 0.25*F*(u[n+1]*u[n+1] - u[n-1]*u[n-1] + u[n]*(u[n+1] - u[n-1])) + 0.5*F*(vn*uN - vs*uS) + 0.5*F*(wt*uT - wb*uB)
                    vel[n] = u_prev[n] - conv_flux + diff_flux
                n = n + 1
    return vel

@njit
def obtain_y_velocity(u, v, v_prev, w):
    n = 0
    vel = numpy.zeros(v_nodes)
    for i in range(0,o2):
        for j in range(0,n2):
            for k in range(0,m2):
                if (j == 0 or j == n2-1):
                    vel[n] = 0.0
                else:
                    vE = v[n]
                    if (k < m2-1):
                        vE = v[n+1]
                    vW = v[n]
                    if (k > 0):
                        vW = v[n-1]
                    vT = v[n]
                    if (i < o2-1):
                        vT = v[n+m2*n2]
                    vB = v[n]
                    if (i > 0):
                        vB = v[n-m2*n2]
                    ue = ((u[i*m1*n1 + (j-1)*m1 + k+1] + u[i*m1*n1 + j*m1 + k+1])/2.0)
                    uw = ((u[i*m1*n1 + (j-1)*m1 + k] + u[i*m1*n1 + j*m1 + k])/2.0)
                    wt = ((w[i*m3*n3 + (j-1)*m3 + k + m3*n3] + w[i*m3*n3 + j*m3 + k + m3*n3])/2.0)
                    wb = ((w[i*m3*n3 + (j-1)*m3 + k] + w[i*m3*n3 + j*m3 + k])/2.0)
                    diff_flux = coeff*(vE + vW + v[n+m2] + v[n-m2] + vT + vB - 6.0*v[n])
                    conv_flux = 0.5*F*(ue*vE - uw*vW) + 0.25*F*(v[n+m2]*v[n+m2] - v[n-m2]*v[n-m2] + v[n]*(v[n+m2] - v[n-m2])) + 0.5*F*(wt*vT - wb*vB)
                    vel[n] = v_prev[n] - conv_flux + diff_flux
                n = n + 1
    return vel

@njit
def obtain_z_velocity(u, v, w, w_prev):
    n = 0
    vel = numpy.zeros(w_nodes)
    for i in range(0,o3):
        for j in range(0,n3):
            for k in range(0,m3):
                if (i == 0 or i == o3-1):
                    vel[n] = 0.0
                else:
                    wE = w[n]
                    if (k < m3-1):
                        wE = w[n+1]
                    wW = w[n]
                    if (k > 0):
                        wW = w[n-1]
                    wN = w[n]
                    if (j < n3-1):
                        wN = w[n+m3]
                    wS = w[n]
                    if (j > 0):
                        wS = w[n-m3]
                    ue = ((u[(i-1)*m1*n1 + j*m1 + k+1] + u[i*m1*n1 + j*m1 + k+1])/2.0)
                    uw = ((u[(i-1)*m1*n1 + j*m1 + k] + u[i*m1*n1 + j*m1 + k])/2.0)
                    vn = ((v[(i-1)*m2*n2 + j*m2 + k + m2] + v[i*m2*n2 + j*m2 + k + m2])/2.0)
                    vs = ((v[(i-1)*m2*n2 + j*m2 + k] + v[i*m2*n2 + j*m2 + k])/2.0)
                    diff_flux = coeff*(wE + wW + wN + wS + w[n+m3*n3] + w[n-m3*n3] - 6.0*w[n])
                    conv_flux = 0.5*F*(ue*wE - uw*wW) + 0.5*F*(vn*wN - vs*wS) + 0.25*F*(w[n+m3*n3]*w[n+m3*n3] - w[n-m3*n3]*w[n-m3*n3] + w[n]*(w[n+m3*n3] - w[n-m3*n3]))
                    vel[n] = w_prev[n] - conv_flux + diff_flux
                n = n + 1
    return vel

# pressure matrix

def pressure_field():
    n = 0
    for i in range(0,O-1):
        for j in range(0,N-1):
            for k in range(0,M-1):
                if (i > 0 and i < O-2):
                    Ap[n] = Ap[n] - 2.0
                    At[n] = 1.0
                    Ab[n] = 1.0
                if (j > 0 and j < N-2):
                    Ap[n] = Ap[n] - 2.0
                    An[n] = 1.0
                    As[n] = 1.0
                if (k > 0 and k < M-2):
                    Ap[n] = Ap[n] - 2.0
                    Ae[n] = 1.0
                    Aw[n] = 1.0
                if (i == 0):
                    Ap[n] = Ap[n] - 1.0
                    At[n] = 1.0
                    Ab[n] = 0.0
                if (i == O-2):
                    Ap[n] = Ap[n] - 1.0
                    At[n] = 0.0
                    Ab[n] = 1.0
                if (j == 0):
                    Ap[n] = Ap[n] - 1.0
                    An[n] = 1.0
                    As[n] = 0.0
                if (j == N-2):
                    Ap[n] = Ap[n] - 1.0
                    An[n] = 0.0
                    As[n] = 1.0
                if (k == 0):
                    Ap[n] = Ap[n] - 1.0
                    Ae[n] = 1.0
                    Aw[n] = 0.0
                if (k == M-2):
                    Ap[n] = Ap[n] - 1.0
                    Ae[n] = 0.0
                    Aw[n] = 1.0
                n = n + 1

# find the divergence of velocity

@njit
def velocity_divergence(u, v, w, vel_div):
    n = 0
    net_div = 0.0
    for i in range(0,O-1):
        for j in range(0,N-1):
            for k in range(0,M-1):
                i1 = i*m1*n1 + j*m1 + k
                i2 = i*m1*n1 + j*m1 + k+1
                i3 = i*m2*n2 + j*m2 + k
                i4 = i*m2*n2 + j*m2 + k + m2
                i5 = i*m3*n3 + j*m3 + k
                i6 = i*m3*n3 + j*m3 + k + m3*n3
                #print(n,i1,i2,i3,i4,i5,i6)
                vel_div[n] = u[i2] - u[i1] + v[i4] - v[i3] + w[i6] - w[i5]
                n = n + 1
    net_div = numpy.linalg.norm(vel_div)
    return net_div

# obtain the pressure gradients

@njit
def pressure_gradient(arg, pressure, grad_px, grad_py, grad_pz):
    if ( arg == 1 ):
        n = 0
        for i in range(0,o1):
            for j in range(0,n1):
                for k in range(0,m1):
                    if ( k != 0 and k != m1-1 ):
                        #print(n, i*(N-1)*(M-1) + j*(M-1) + k, i*(N-1)*(M-1) + j*(M-1) + k-1)
                        grad_px[n] = pressure[i*(N-1)*(M-1) + j*(M-1) + k] - pressure[i*(N-1)*(M-1) + j*(M-1) + k-1]
                    n = n + 1
    if ( arg == 2 ):
        n = 0
        for i in range(0,o2):
            for j in range(0,n2):
                for k in range(0,m2):
                    if ( j != 0 and j != n2-1 ):
                        #print(n, i*(N-1)*(M-1) + (j-1)*(M-1) + k, i*(N-1)*(M-1) + (j-1)*(M-1) + k + M-1)
                        grad_py[n] = pressure[i*(N-1)*(M-1) + (j-1)*(M-1) + k + M-1] - pressure[i*(N-1)*(M-1) + (j-1)*(M-1) + k]
                    n = n + 1
    if ( arg == 3 ):
        n = 0
        for i in range(0,o3):
            for j in range(0,n3):
                for k in range(0,m3):
                    if ( i != 0 and i != o3-1 ):
                        #print(n, i*(N-1)*(M-1) + j*(M-1) + k - (M-1)*(N-1), i*(N-1)*(M-1) + j*(M-1) + k)
                        grad_pz[n] = pressure[i*(N-1)*(M-1) + j*(M-1) + k] - pressure[i*(N-1)*(M-1) + j*(M-1) + k - (M-1)*(N-1)]
                    n = n + 1

# kinetic energy and energy dissipation rate
#   cell_velocities: u, v, w averaged to the cell centres
#   kinetic_energy: 1/2 (u^2 + v^2 + w^2), averaged over all cells
#   energy_dissipation rate: 2 nu S_ij S_ij at the cell centres, as calculated in the cough DNS code - similar to the vorticity magnitude kernel 

@njit
def cell_velocities(u, v, w, uc, vc, wc):
    c = 0
    for i in range(0,O-1):
        for j in range(0,N-1):
            for k in range(0,M-1):
                uc[c] = 0.5*(u[i*m1*n1 + j*m1 + k] + u[i*m1*n1 + j*m1 + k+1])
                vc[c] = 0.5*(v[i*m2*n2 + j*m2 + k] + v[i*m2*n2 + (j+1)*m2 + k])
                wc[c] = 0.5*(w[i*m3*n3 + j*m3 + k] + w[(i+1)*m3*n3 + j*m3 + k])
                c = c + 1

@njit
def kinetic_energy(uc, vc, wc):
    return 0.5*numpy.mean(uc*uc + vc*vc + wc*wc)

@njit
def energy_dissipation(u, v, w, uc, vc, wc):
    eps = 0.0
    count = 0
    for i in range(0,O-1):
        for j in range(0,N-1):
            for k in range(0,M-1):
                c = i*(N-1)*(M-1) + j*(M-1) + k
                cE = c
                if (k < M-2):
                    cE = c+1
                cW = c
                if (k > 0):
                    cW = c-1
                cN = c
                if (j < N-2):
                    cN = c+(M-1)
                cS = c
                if (j > 0):
                    cS = c-(M-1)
                cT = c
                if (i < O-2):
                    cT = c+(M-1)*(N-1)
                cB = c
                if (i > 0):
                    cB = c-(M-1)*(N-1)
                dudx = (u[i*m1*n1 + j*m1 + k+1] - u[i*m1*n1 + j*m1 + k])/delta_x
                dvdy = (v[i*m2*n2 + (j+1)*m2 + k] - v[i*m2*n2 + j*m2 + k])/delta_x
                dwdz = (w[(i+1)*m3*n3 + j*m3 + k] - w[i*m3*n3 + j*m3 + k])/delta_x
                dvdx = (vc[cE] - vc[cW])/(2.0*delta_x)
                dwdx = (wc[cE] - wc[cW])/(2.0*delta_x)
                dudy = (uc[cN] - uc[cS])/(2.0*delta_x)
                dwdy = (wc[cN] - wc[cS])/(2.0*delta_x)
                dudz = (uc[cT] - uc[cB])/(2.0*delta_x)
                dvdz = (vc[cT] - vc[cB])/(2.0*delta_x)
                eps = eps + k_viscosity*(2.0*(dudx*dudx + dvdy*dvdy + dwdz*dwdz) + (dvdx + dudy)**2 + (dwdy + dvdz)**2 + (dudz + dwdx)**2)
                count = count + 1
    return eps/count

# plot the graphs

def plot_graphs(arg):
    	u_vel = numpy.zeros((n1,m1))
    	n = index*(n1*m1)
    	for i in range(0,n1):
    	    for j in range(0,m1):
    	        u_vel[i,j] = u[n]
    	        n = n+1
    	x = numpy.linspace(0.0,length,m1)
    	y = numpy.linspace(delta_x/2.0,height-delta_x/2.0,n1)
    	X,Y = numpy.meshgrid(x,y)
    	fig1,ax = plt.subplots(1,1)
    	cp1 = ax.contourf(X,Y,u_vel)
    	fig1.colorbar(cp1)
    	ax.set_title('x-velocity contour plot')
    	char = 'u_vel'+str(arg)+'.jpg'
    	plt.savefig(char)
    	v_vel = numpy.zeros((n2,m2))
    	n = index*(n2*m2)
    	for i in range(0,n2):
    	    for j in range(0,m2):
    	        v_vel[i,j] = v[n]
    	        n = n+1
    	x = numpy.linspace(delta_x/2.0,length-delta_x/2.0,m2)
    	y = numpy.linspace(0.0,height,n2)
    	X,Y = numpy.meshgrid(x,y)
    	fig2,ax = plt.subplots(1,1)
    	cp2 = ax.contourf(X,Y,v_vel)
    	fig2.colorbar(cp2)
    	ax.set_title('y-velocity contour plot')
    	char = 'v_vel'+str(arg)+'.jpg'
    	plt.savefig(char)
    	w_vel = numpy.zeros((o3,m3))
    	n = index*m3
    	for i in range(0,o3):
    	    for j in range(0,m3):
    	        w_vel[i,j] = w[n]
    	        n = n+1
    	    n = n + m3*(n3-1)
    	x = numpy.linspace(delta_x/2.0,length-delta_x/2.0,m3)
    	z = numpy.linspace(0.0,width,o3)
    	X,Z = numpy.meshgrid(x,z)
    	fig1,ax = plt.subplots(1,1)
    	cp1 = ax.contourf(X,Z,w_vel)
    	fig1.colorbar(cp1) # Add a colorbar to a plot
    	ax.set_title('z-velocity contour plot')
    	char = 'w_vel'+str(arg)+'.jpg'
    	plt.savefig(char)
    	char = "simulation_"+str(arg)+"_velocity.npz"
    	numpy.savez(char, u = u, v = v, w = w, p = pressure)
    	numpy.savez("TGV_history.npz", t = t_hist, E = E_hist, eps = eps_hist)

# set up the simulation

ctr = 0
index = (O-1)//2
error = 10000.0
net_vel_div = 0.0
pressure_field()

omega = 1.95
tol_p = 1.0e-5
offset = (M-1)*(N-1)

@njit
def iterations_p(Ap, Ae, Aw, An, As, At, Ab, B, X, red_black, omega):
    for i in range(0, O-1):
        for j in range(0, N-1):
            for k in range(0, M-1):
                if ((i+j+k)%2 != red_black):
                    continue
                n = i*(N-1)*(M-1) + j*(M-1) + k
                p = n + offset
                X[p] = (1.0-omega)*X[p] + omega*(1.0/Ap[n])*(B[n] - Ae[n]*X[p+1] - Aw[n]*X[p-1] - An[n]*X[p+(M-1)] - As[n]*X[p-(M-1)] - At[n]*X[p+(M-1)*(N-1)]  - Ab[n]*X[p-(M-1)*(N-1)])

def red_black_solver_p(B, X):
    Xp = numpy.zeros(p_nodes + 2*offset)
    Xp[offset:offset+p_nodes] = X
    ctr = 0
    err_diff = 100.0
    X_ans = Xp.copy()
    while (err_diff > tol_p):
        iterations_p(Ap, Ae, Aw, An, As, At, Ab, B, Xp, 0, omega)      # Red
        iterations_p(Ap, Ae, Aw, An, As, At, Ab, B, Xp, 1, omega)      # Black
        err_diff = numpy.linalg.norm(Xp - X_ans)/max(numpy.linalg.norm(X_ans), 1.0e-30)
        X_ans[:] = Xp
        ctr = ctr + 1
    X[:] = Xp[offset:offset+p_nodes]

# Initial conditions of the Taylor-Green field

xu = numpy.zeros(u_nodes)
yu = numpy.zeros(u_nodes)
zu = numpy.zeros(u_nodes)
n = 0
for i in range(0,o1):
    for j in range(0,n1):
        for k in range(0,m1):
            xu[n] = k*delta_x
            yu[n] = (j+0.5)*delta_x
            zu[n] = (i+0.5)*delta_x
            n = n + 1

xv = numpy.zeros(v_nodes)
yv = numpy.zeros(v_nodes)
zv = numpy.zeros(v_nodes)
n = 0
for i in range(0,o2):
    for j in range(0,n2):
        for k in range(0,m2):
            xv[n] = (k+0.5)*delta_x
            yv[n] = j*delta_x
            zv[n] = (i+0.5)*delta_x
            n = n + 1

u = numpy.sin(xu)*numpy.cos(yu)*numpy.cos(zu)
v = - numpy.cos(xv)*numpy.sin(yv)*numpy.cos(zv)
w = numpy.zeros(w_nodes)
u_prev = u.copy()
v_prev = v.copy()
w_prev = w.copy()

# load data from save files

start_step = 0
'''
start_step = 10000
data_vel = numpy.load("simulation_10000_velocity.npz")
u = numpy.array(data_vel['u'])
v = numpy.array(data_vel['v'])
w = numpy.array(data_vel['w'])
pressure = numpy.array(data_vel['p'])
del data_vel
u_prev = u.copy()
v_prev = v.copy()
w_prev = w.copy()
'''

# set up simulation

uc = numpy.zeros(p_nodes)
vc = numpy.zeros(p_nodes)
wc = numpy.zeros(p_nodes)
cell_velocities(u, v, w, uc, vc, wc)
t_hist = [start_step*delta_t]
E_hist = [kinetic_energy(uc, vc, wc)]
eps_hist = [energy_dissipation(u, v, w, uc, vc, wc)]
if (start_step == 0):
    numpy.savez("simulation_0_velocity.npz", u = u, v = v, w = w, p = pressure)
    numpy.savez("TGV_history.npz", t = t_hist, E = E_hist, eps = eps_hist)

# iterate in time to t_end

for i in range(start_step,n_steps):
    t_new = (i+1)*delta_t
    u = obtain_x_velocity(u, u_prev, v, w)
    v = obtain_y_velocity(u, v, v_prev, w)
    w = obtain_z_velocity(u, v, w, w_prev)
    net_vel_div = velocity_divergence(u, v, w, vel_div)
    itr_p = red_black_solver_p(vel_div, pressure)
    pressure_gradient(1, pressure, grad_px, grad_py, grad_pz)
    pressure_gradient(2, pressure, grad_px, grad_py, grad_pz)
    pressure_gradient(3, pressure, grad_px, grad_py, grad_pz)
    u = u - grad_px
    v = v - grad_py
    w = w - grad_pz
    net_vel_div = velocity_divergence(u, v, w, vel_div)
    cell_velocities(u, v, w, uc, vc, wc)
    t_hist.append(t_new)
    E_hist.append(kinetic_energy(uc, vc, wc))
    eps_hist.append(energy_dissipation(u, v, w, uc, vc, wc))
    if ((i+1)%250 == 0):
        plot_graphs(i+1)
        plt.close('all')
    u_prev = u
    v_prev = v
    w_prev = w

# dissipation against time

fig4,ax = plt.subplots(1,1)
dEdt_all = -numpy.gradient(numpy.array(E_hist), delta_t)
ax.plot(t_hist, dEdt_all, 'k-', label='-dE/dt')
ax.plot(t_hist, eps_hist, 'k--', label='eps = <2 nu S S>')
ax.set_xlabel('t')
ax.set_ylabel('dissipation rate')
ax.legend()
plt.savefig('TGV_dissipation.png')

# post-processing (added 2 Dec 2026): checks against numbers printed in Brachet et al. (1983), J. Fluid Mech. 

t_all = numpy.array(t_hist)
E_all = numpy.array(E_hist)
eps_all = numpy.array(eps_hist)
j = numpy.argmax(dEdt_all)                                       # peak of the energy loss
gap_peak = (dEdt_all[j] - eps_all[j])/dEdt_all[j]
eps_int = numpy.sum(0.5*(eps_all[1:] + eps_all[:-1])*(t_all[1:] - t_all[:-1]))
gap_run = 1.0 - eps_int/(E_all[0] - E_all[-1])
eta = (k_viscosity**3/dEdt_all[j])**0.25                        # Kolmogorov length at the peak
Re = int(round(1.0/k_viscosity))
print('')
print('R =', Re, ', delta_t =', delta_t, ',', M-1, 'cells per side')
print('eps(0) =', eps_all[0], ' exact 3 nu/4 =', 0.75*k_viscosity)
print('peak of -dE/dt', dEdt_all[j], 'at t =', t_all[j], '  peak of eps', numpy.max(eps_all), 'at t =', t_all[numpy.argmax(eps_all)])
print('Brachet et al. (1983): t_max ~ 7 for R = 200, ~ 9 for R = 3000, eps(t_max) ~ 1e-2')
print('part of the loss the grid does not resolve: at the peak', 100.0*gap_peak, '%,  over the whole run', 100.0*gap_run, '%')
print('h/eta at the peak', delta_x/eta)
