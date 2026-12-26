import numpy
import matplotlib.pyplot as plt
import scipy
import math
import sys

# define variables

length = 1.0
height = 1.0
M = 40
N = 40
m1 = M
n1 = N-1
m2 = M-1
n2 = N

density = 7.5
viscosity = 0.075
k_viscosity = viscosity/density
delta_x = length/(M-1)
delta_y = height/(N-1)

y = numpy.linspace(delta_y/2.0,height-delta_y/2.0,n1)
u_wall = 0.0
delta_t = 0.01
tol = 1.0e-5                      # iteration tolerance of the momentum equations

t = 0.0
nodes = M*N
alpha_x = (k_viscosity*delta_t)/delta_x**2
alpha_y = (k_viscosity*delta_t)/delta_y**2
beta_x = (delta_t)/delta_x
beta_y = (delta_t)/delta_y
p_coeff = delta_t/(density*delta_x*delta_x)

# construct arrays

Ap = numpy.zeros(nodes)
Ae = numpy.zeros(nodes)
Aw = numpy.zeros(nodes)
An = numpy.zeros(nodes)
As = numpy.zeros(nodes)

u_source = numpy.zeros(m1*n1)
grad_px = numpy.zeros(m1*n1)
u = numpy.zeros(m1*n1)
A = scipy.sparse.dia_matrix((m1*n1,m1*n1))

v_source = numpy.zeros(m2*n2)
grad_py = numpy.zeros(m2*n2)
v = numpy.zeros(m2*n2)
B = scipy.sparse.dia_matrix((m2*n2,m2*n2))

p_nodes = (N-1)*(M-1)
pressure = numpy.zeros(p_nodes)
vel_div = numpy.zeros(p_nodes)
vec_B = numpy.zeros(p_nodes)
P = scipy.sparse.dia_matrix((p_nodes,p_nodes))
PP = scipy.sparse.csr_matrix((p_nodes,p_nodes))

#fill the neighboring coefficients

def fill_coefficients_x():
    n = 0
    for i in range(0,n1):
        for j in range(0,m1):
            if (j == 0):
                Ap[n] = 2.0
                u_source[n] = 0.0
            elif (j == m1-1):
                Ap[n] = 2.0
                u_source[n] = 0.0
            elif (i == 0):
                Ap[n] = 1.0 + 2.0*alpha_x + 3.0*alpha_y
                Ae[n] = - alpha_x
                Aw[n] = - alpha_x
                u_source[n] = 2.0*alpha_y*0.0
                An[n] = - alpha_y 
            elif (i == n1-1):
                Ap[n] = 1.0 + 2.0*alpha_x + 3.0*alpha_y
                Ae[n] = - alpha_x
                Aw[n] = - alpha_x
                u_source[n] = 2.0*alpha_y*1.0
                As[n] = - alpha_y
            elif ( i != 0 and i != n1-1 and j != 0 and j != m1-1 ):
                vn = (v[i*m2 + j-1 + m2] + v[i*m2 + j + m2])/2.0
                vs = (v[i*m2 + j-1] + v[i*m2 + j])/2.0
                Ap[n] = 1.0 + alpha_x + alpha_y + 0.5*0.25*beta_x*(u[n+1] - u[n-1])
                Ae[n] = - 0.5*alpha_x + 0.5*0.5*beta_x*u[n+1]
                Aw[n] = - 0.5*alpha_x - 0.5*0.5*beta_x*u[n-1]
                An[n] = - 0.5*alpha_y + 0.5*0.5*beta_y*vn
                As[n] = - 0.5*alpha_y - 0.5*0.5*beta_y*vs
                u_source[n] = (0.5*0.25*beta_x*(u[n+1]*u[n+1] - u[n-1]*u[n-1]) + 0.5*alpha_x*(u_prev[n+1] - 2.0*u_prev[n] + u_prev[n-1]) + 0.5*alpha_y*(u_prev[n+m1] - 2.0*u_prev[n] + u_prev[n-m1]) - 0.5*(0.25*beta_x*(u_prev[n+1]*u_prev[n+1] - u_prev[n-1]*u_prev[n-1]) + 0.25*beta_x*(u_prev[n+1] - u_prev[n-1])*u_prev[n] + 0.5*beta_y*(vn*u_prev[n+m1] - vs*u_prev[n-m1])))
            n = n + 1

def fill_coefficients_y():
    n = 0
    for i in range(0,n2):
        for j in range(0,m2):
            if (i == 0):
                Ap[n] = 2.0
                v_source[n] = 0.0
            elif (i == n2-1):
                Ap[n] = 2.0
                v_source[n] = 0.0
            elif (j == 0):
                Ap[n] = 1.0 + 3.0*alpha_x + 2.0*alpha_y
                An[n] = - alpha_y
                As[n] = - alpha_y
                v_source[n] = 2.0*alpha_x*0.0
                Ae[n] = - alpha_x
            elif (j == m2-1):
                Ap[n] = 1.0 + 3.0*alpha_x + 2.0*alpha_y
                An[n] = - alpha_y
                As[n] = - alpha_y
                v_source[n] = 2.0*alpha_x*0.0
                Aw[n] = - alpha_x
            elif ( i != 0 and i != n2-1 and j != 0 and j != m2-1 ):
                ue = (u[(i-1)*m1 + j+1] + u[i*m1 + j+1])/2.0
                uw = (u[(i-1)*m1 + j] + u[i*m1 + j])/2.0
                Ap[n] = 1.0 + alpha_x + alpha_y + 0.5*0.25*beta_y*(v[n+m2] - v[n-m2])
                An[n] = - 0.5*alpha_y + 0.5*0.5*beta_y*v[n+m2]
                As[n] = - 0.5*alpha_y - 0.5*0.5*beta_y*v[n-m2]
                Ae[n] = - 0.5*alpha_x + 0.5*0.5*beta_x*ue
                Aw[n] = - 0.5*alpha_x - 0.5*0.5*beta_x*uw
                v_source[n] = (0.5*0.25*beta_y*(v[n+m2]*v[n+m2] - v[n-m2]*v[n-m2]) + 0.5*alpha_x*(v_prev[n+1] - 2.0*v_prev[n] + v_prev[n-1]) + 0.5*alpha_y*(v_prev[n+m2] - 2.0*v_prev[n] + v_prev[n-m2]) - 0.5*(0.25*beta_y*(v_prev[n+m2]*v_prev[n+m2] - v_prev[n-m2]*v_prev[n-m2]) + 0.25*beta_y*(v_prev[n+m2] - v_prev[n-m2])*v_prev[n] + 0.5*beta_x*(ue*v_prev[n+1] - uw*v_prev[n-1])))
            n = n + 1

# construct matrices

def fill_matrix_X():
	grid_array = numpy.zeros(m1*n1)
	A.setdiag(Ap,k=0)
	A.setdiag(Ae,k=1)
	grid_array = Aw[1:m1*n1]
	A.setdiag(grid_array,k=-1)
	A.setdiag(An,k=m1)
	grid_array = As[m1:m1*n1]
	A.setdiag(grid_array,k=-m1)

def fill_matrix_Y():
	grid_array = numpy.zeros(m2*n2)
	B.setdiag(Ap,k=0)
	B.setdiag(Ae,k=1)
	grid_array = Aw[1:m2*n2]
	B.setdiag(grid_array,k=-1)
	B.setdiag(An,k=m2)
	grid_array = As[m2:m2*n2]
	B.setdiag(grid_array,k=-m2)

# set arrays to zero

def clear_arrays():
    for i in range(0,nodes):
        Ap[i] = 0.0
        Ae[i] = 0.0
        Aw[i] = 0.0
        An[i] = 0.0
        As[i] = 0.0

# finding the pressure field

def pressure_field():
	n = 0
	for i in range(0,N-1):
		for j in range(0,M-1):
		    if (j > 0 and j < M-2):
		        Ap[n] = Ap[n] - 2.0
		        Ae[n] = 1.0
		        Aw[n] = 1.0
		    if (i > 0 and i < N-2):
		        Ap[n] = Ap[n] - 2.0
		        An[n] = 1.0
		        As[n] = 1.0
		    if (j == 0):
		        Ap[n] = Ap[n] - 1.0
		        Ae[n] = 1.0
		        Aw[n] = 0.0
		    if (j == M-2):	
		        Ap[n] = Ap[n] - 1.0
		        Ae[n] = 0.0
		        Aw[n] = 1.0
		    if (i == 0):
		        Ap[n] = Ap[n] - 1.0
		        An[n] = 1.0
		        As[n] = 0.0
		    if (i == N-2):
		        Ap[n] = Ap[n] - 1.0
		        An[n] = 0.0
		        As[n] = 1.0
		    n = n + 1

def fill_matrix_P():
	grid_array = numpy.zeros(p_nodes)
	P.setdiag(Ap,k=0)
	P.setdiag(Ae,k=1)
	grid_array = Aw[1:p_nodes]
	P.setdiag(grid_array,k=-1)
	P.setdiag(An,k=(M-1))
	grid_array = As[(M-1):p_nodes]
	P.setdiag(grid_array,k=-(M-1))

# set up the pressure matrix

pressure_field()
fill_matrix_P()
PP = scipy.sparse.csr_matrix.dot(P,P)

# find the velocity divergence

def velocity_divergence():
    n = 0
    net_div = 0.0
    for i in range(0,N-1):
        for j in range(0,M-1):
            vel_div[n] = ((u[i*m1+j+1] - u[i*m1+j] + v[i*m2+j+m2] - v[i*m2+j]))*(1.0/(p_coeff*delta_x))
            n = n +  1
    net_div = numpy.linalg.norm(vel_div)
    return net_div

# obtain the pressure gradients

def pressure_gradient(arg):
    if ( arg == 1 ):
        n = 0
        for i in range(0,n1):
            for j in range(0,m1):
                if ( j != 0 and j != m1-1 ):
                    grad_px[n] = (pressure[i*(M-1)+j] - pressure[i*(M-1)+j-1])*(delta_t/(density*delta_x))
                    #print(n,i*(M-1) + j,i*(M-1) + j-1)
                n = n + 1
    if ( arg == 2 ):
        n = 0
        for i in range(0,n2):
            for j in range(0,m2):
                if ( i != 0 and i != n2-1 ):
                    grad_py[n] = (pressure[(i-1)*(M-1)+j+M-1] - pressure[(i-1)*(M-1)+j])*(delta_t/(density*delta_x))
                    #print(n,(i-1)*(M-1) + j + M-1,(i-1)*(M-1) + j)
                n = n + 1

# set up the initial velocity field

u_prev = numpy.zeros(m1*n1)
v_prev = numpy.zeros(m2*n2)
net_vel_div = 0.0
ctr = 0
time_steps = 100
simulation_diverge = False
clear_arrays()
fill_coefficients_x()
fill_coefficients_y()
clear_arrays()
gpx_old = numpy.zeros(m1*n1)
gpy_old = numpy.zeros(m2*n2)

# find solution

for i in range(1,2501):
    # x-momentum, iterated with v of the previous step
    itr_u = 0
    err = 100.0
    while (err > tol):
        X = u.copy()
        clear_arrays()
        fill_coefficients_x()
        fill_matrix_X()
        u = scipy.sparse.linalg.spsolve(A,u_prev+u_source-gpx_old)
        err = numpy.linalg.norm(u - X)/max(numpy.linalg.norm(u),1.0e-30)
        itr_u = itr_u + 1
    # y-momentum, iterated with the new u
    itr_v = 0
    err = 100.0
    while (err > tol):
        X = v.copy()
        clear_arrays()
        fill_coefficients_y()
        fill_matrix_Y()
        v = scipy.sparse.linalg.spsolve(B,v_prev+v_source-gpy_old)
        err = numpy.linalg.norm(v - X)/max(numpy.linalg.norm(v),1.0e-30)
        itr_v = itr_v + 1
    clear_arrays()
    net_vel_div = velocity_divergence()
    print('time-step',i,'x-momentum iterations',itr_u,'y-momentum iterations',itr_v,'initial net velocity divergence',net_vel_div)
    vec_B = scipy.sparse.csr_matrix.dot(P,vel_div)
    pressure = scipy.sparse.linalg.spsolve(PP,vec_B)
    pressure_gradient(1)
    pressure_gradient(2)
    u = u - grad_px
    v = v - grad_py
    gpx_old = gpx_old + grad_px
    gpy_old = gpy_old + grad_py
    net_vel_div = velocity_divergence()
    print('net velocity divergence after pressure projection',net_vel_div)
    print('maximum velocity divergence in flow field',numpy.max(numpy.fabs(vel_div)))
    #print(numpy.min(numpy.fabs(vel_div)))
    print('\n')
    u_prev = u
    v_prev = v
    print(numpy.linalg.norm(u_prev),numpy.linalg.norm(v_prev))

# solution matrix

u_vel = numpy.zeros((n1,m1))
n = 0 
for i in range(0,n1):
	for j in range(0,m1):
		u_vel[i,j] = u[n]
		n = n+1

v_vel = numpy.zeros((n2,m2))
n = 0
for i in range(0,n2):
	for j in range(0,m2):
		v_vel[i,j] = v[n]
		n = n+1

# plotting the graphs

x = numpy.linspace(0.0,length,m1)
y = numpy.linspace(delta_y/2.0,height-delta_y/2.0,n1)
X,Y = numpy.meshgrid(x,y)
fig1,ax = plt.subplots(1,1)
cp1 = ax.contourf(X,Y,u_vel)
fig1.colorbar(cp1) # Add a colorbar to a plot
ax.set_title('x-velocity contour plot')
plt.savefig('u-velocity.jpg')

x = numpy.linspace(delta_x/2.0,length-delta_x/2.0,m2)
y = numpy.linspace(0.0,height,n2)
X,Y = numpy.meshgrid(x,y)
fig2,ax = plt.subplots(1,1)
cp2 = ax.contourf(X,Y,v_vel)
fig2.colorbar(cp2) # Add a colorbar to a plot
ax.set_title('y-velocity contour plot')
plt.savefig('y-velocity.jpg')

# compare with Ghia & Shin (1982), J. Comput. Phys. 48, 387-411, Tables I and II
# u on the vertical line x = 1/2 and v on the horizontal line y = 1/2, interpolated linearly to Ghia's points

Ghia_y = [1.0000, 0.9766, 0.9688, 0.9609, 0.9531, 0.8516, 0.7344, 0.6172, 0.5000, 0.4531, 0.2813, 0.1719, 0.1016, 0.0703, 0.0625, 0.0547, 0.0000]
Ghia_u = {100:  [1.00000, 0.84123, 0.78871, 0.73722, 0.68717, 0.23151, 0.00332, -0.13641, -0.20581, -0.21090, -0.15662, -0.10150, -0.06434, -0.04775, -0.04192, -0.03717, 0.00000],
          400:  [1.00000, 0.75837, 0.68439, 0.61756, 0.55892, 0.29093, 0.16256, 0.02135, -0.11477, -0.17119, -0.32726, -0.24299, -0.14612, -0.10338, -0.09266, -0.08186, 0.00000],
          1000: [1.00000, 0.65928, 0.57492, 0.51117, 0.46604, 0.33304, 0.18719, 0.05702, -0.06080, -0.10648, -0.27805, -0.38289, -0.29730, -0.22220, -0.20196, -0.18109, 0.00000]}
Ghia_x = [1.0000, 0.9688, 0.9609, 0.9531, 0.9453, 0.9063, 0.8594, 0.8047, 0.5000, 0.2344, 0.2266, 0.1563, 0.0938, 0.0781, 0.0703, 0.0625, 0.0000]
Ghia_v = {100:  [0.00000, -0.05906, -0.07391, -0.08864, -0.10313, -0.16914, -0.22445, -0.24533, 0.05454, 0.17527, 0.17507, 0.16077, 0.12317, 0.10890, 0.10091, 0.09233, 0.00000],
          400:  [0.00000, -0.12146, -0.15663, -0.19254, -0.22847, -0.23827, -0.44993, -0.38598, 0.05188, 0.30174, 0.30203, 0.28124, 0.22965, 0.20920, 0.19713, 0.18360, 0.00000],
          1000: [0.00000, -0.21388, -0.27669, -0.33714, -0.39188, -0.51550, -0.42665, -0.31966, 0.02526, 0.32235, 0.33075, 0.37095, 0.32627, 0.30353, 0.29012, 0.27485, 0.00000]}

Re = int(round(1.0*length/k_viscosity)) 

x_u = numpy.linspace(0.0, length, m1)                       # u: on the cell faces in x, at the cell centres in y
y_u = numpy.concatenate(([0.0], numpy.linspace(delta_y/2.0, height-delta_y/2.0, n1), [height]))
u_line = numpy.array([numpy.interp(0.5*length, x_u, u_vel[i,:]) for i in range(n1)])
u_line = numpy.concatenate(([0.0], u_line, [1.0]))          # bottom wall and lid

x_v = numpy.concatenate(([0.0], numpy.linspace(delta_x/2.0, length-delta_x/2.0, m2), [length]))
y_v = numpy.linspace(0.0, height, n2)                       # v: at the cell centres in x, on the cell faces in y
v_line = numpy.array([numpy.interp(0.5*height, y_v, v_vel[:,j]) for j in range(m2)])
v_line = numpy.concatenate(([0.0], v_line, [0.0]))          # side walls

du = numpy.interp(Ghia_y, y_u, u_line) - numpy.array(Ghia_u[Re])
dv = numpy.interp(Ghia_x, x_v, v_line) - numpy.array(Ghia_v[Re])
print('Re =', Re, ' grid', M, 'x', N)
print('u on x = 1/2 against Ghia: max |difference| = %.4f, rms = %.4f' % (numpy.max(numpy.fabs(du)), numpy.sqrt(numpy.mean(du*du))))
print('v on y = 1/2 against Ghia: max |difference| = %.4f, rms = %.4f' % (numpy.max(numpy.fabs(dv)), numpy.sqrt(numpy.mean(dv*dv))))

fig3,ax = plt.subplots(1,2,figsize=(10,4.5))
ax[0].plot(u_line, y_u, 'k-', label='this code')
ax[0].plot(Ghia_u[Re], Ghia_y, 'ko', mfc='none', label='Ghia et al. (1982)')
ax[0].set_xlabel('u on x = 1/2')
ax[0].set_ylabel('y')
ax[0].legend(loc=4)
ax[1].plot(x_v, v_line, 'k-')
ax[1].plot(Ghia_x, Ghia_v[Re], 'ko', mfc='none')
ax[1].set_xlabel('x')
ax[1].set_ylabel('v on y = 1/2')
fig3.suptitle('Re = %d, %d x %d' % (Re, M, N))
plt.savefig('Ghia_check.png')
