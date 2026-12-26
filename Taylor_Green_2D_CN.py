import numpy
import matplotlib.pyplot as plt
import scipy
import math
import sys

# define variables

length = 1.5*math.pi
height = 1.5*math.pi
M = 40
N = M                                                   
m1 = M
n1 = N-1
m2 = M-1
n2 = N

density = 1.0                                    
viscosity = 0.1
k_viscosity = viscosity/density
delta_x = length/(M-1)
delta_y = height/(N-1)

y = numpy.linspace(delta_y/2.0,height-delta_y/2.0,n1)
u_wall = 0.0
delta_t = 0.01
t_end = 1.0                                                                
time_steps = int(round(t_end/delta_t))                 
t_old = 0.0                                           
t_new = 0.0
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

# exact solution (TGV)

def u_exact(x,y,t):
    return - math.cos(x)*math.sin(y)*math.exp(-2.0*k_viscosity*t)

def v_exact(x,y,t):
    return math.sin(x)*math.cos(y)*math.exp(-2.0*k_viscosity*t)

def p_exact(x,y,t):
    return - 0.25*density*(math.cos(2.0*x) + math.cos(2.0*y))*math.exp(-4.0*k_viscosity*t)

x_u = numpy.linspace(0.0,length,m1)                         
y_u = numpy.linspace(delta_y/2.0,height-delta_y/2.0,n1)     
x_v = numpy.linspace(delta_x/2.0,length-delta_x/2.0,m2)
y_v = numpy.linspace(0.0,height,n2)
n = 0                              

for i in range(0,n1):
    for j in range(0,m1):
        u[n] = u_exact(x_u[j],y_u[i],0.0)
        n = n + 1
n = 0
for i in range(0,n2):
    for j in range(0,m2):
        v[n] = v_exact(x_v[j],y_v[i],0.0)
        n = n + 1

#fill the neighboring coefficients

def fill_coefficients_x():
    n = 0
    for i in range(0,n1):
        for j in range(0,m1):
            if (j == 0):
                Ap[n] = 2.0
                u_source[n] = 2.0*u_exact(0.0,y_u[i],t_new) - u_prev[n]    
            elif (j == m1-1):
                Ap[n] = 2.0
                u_source[n] = 2.0*u_exact(length,y_u[i],t_new) - u_prev[n] 
            elif (i == 0):
                Ap[n] = 1.0 + 2.0*alpha_x + 3.0*alpha_y
                Ae[n] = - alpha_x
                Aw[n] = - alpha_x
                u_source[n] = 2.0*alpha_y*u_exact(x_u[j],0.0,t_new)
                An[n] = - alpha_y 
            elif (i == n1-1):
                Ap[n] = 1.0 + 2.0*alpha_x + 3.0*alpha_y
                Ae[n] = - alpha_x
                Aw[n] = - alpha_x
                u_source[n] = 2.0*alpha_y*u_exact(x_u[j],height,t_new)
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
                v_source[n] = 2.0*v_exact(x_v[j],0.0,t_new) - v_prev[n]
            elif (i == n2-1):
                Ap[n] = 2.0
                v_source[n] = 2.0*v_exact(x_v[j],height,t_new) - v_prev[n]
            elif (j == 0):
                Ap[n] = 1.0 + 3.0*alpha_x + 2.0*alpha_y
                An[n] = - alpha_y
                As[n] = - alpha_y         
                Ae[n] = - alpha_x
                v_source[n] = 2.0*alpha_x*v_exact(0.0,y_v[i],t_new) 
            elif (j == m2-1):
                Ap[n] = 1.0 + 3.0*alpha_x + 2.0*alpha_y
                An[n] = - alpha_y
                As[n] = - alpha_y
                Aw[n] = - alpha_x
                v_source[n] = 2.0*alpha_x*v_exact(length,y_v[i],t_new)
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

u_prev = u.copy()                                         
v_prev = v.copy() 
net_vel_div = 0.0
ctr = 0
#time_steps = 100   
simulation_diverge = False
clear_arrays()
fill_coefficients_x()
fill_coefficients_y()
clear_arrays()

n = 0
for i in range(0,N-1):
    for j in range(0,M-1):
        pressure[n] = p_exact(x_v[j],y_u[i],0.0)
        n = n + 1
pressure_gradient(1)
pressure_gradient(2)
gpx_old = grad_px.copy()
gpy_old = grad_py.copy()

# find solution

for i in range(1,time_steps+1):
    t_old = (i-1)*delta_t
    t_new = i*delta_t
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

# error against the exact solution (TGV)

u_ex = numpy.zeros(m1*n1)
n = 0
for i in range(0,n1):
    for j in range(0,m1):
        u_ex[n] = u_exact(x_u[j],y_u[i],t_new)
        n = n + 1
v_ex = numpy.zeros(m2*n2)
n = 0
for i in range(0,n2):
    for j in range(0,m2):
        v_ex[n] = v_exact(x_v[j],y_v[i],t_new)
        n = n + 1
print('M =',M,'delta_t =',delta_t,'t =',t_new)
print('u error: rms',numpy.sqrt(numpy.mean((u - u_ex)**2)),'max',numpy.max(numpy.fabs(u - u_ex)))
print('v error: rms',numpy.sqrt(numpy.mean((v - v_ex)**2)),'max',numpy.max(numpy.fabs(v - v_ex)))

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

# comparison plot with the exact solution (added 25 Dec 2026)
# u along the vertical line x = pi and v along the horizontal line y = pi (nearest grid lines), at t_new

j_line = int(round(math.pi/delta_x))
i_line = int(round(math.pi/delta_y))
y_fine = numpy.linspace(0.0,height,201)
x_fine = numpy.linspace(0.0,length,201)
fig3,ax = plt.subplots(1,2,figsize=(10,4.5))
ax[0].plot([u_exact(x_u[j_line],y,t_new) for y in y_fine], y_fine, 'k-', label='exact')
ax[0].plot(u_vel[:,j_line], y_u, 'ko', mfc='none', label='this code')
ax[0].set_xlabel('u on x = %.3f' % x_u[j_line])
ax[0].set_ylabel('y')
ax[0].legend()
ax[1].plot(x_fine, [v_exact(x,y_v[i_line],t_new) for x in x_fine], 'k-')
ax[1].plot(x_v, v_vel[i_line,:], 'ko', mfc='none')
ax[1].set_xlabel('x')
ax[1].set_ylabel('v on y = %.3f' % y_v[i_line])
fig3.suptitle('Taylor-Green vortex, %d x %d, t = %.2f' % (M, N, t_new))
fig3.tight_layout()
plt.savefig('TGV_2D_check.png')
