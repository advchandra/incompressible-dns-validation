import numpy
import scipy
import math 
import matplotlib.pyplot as plt

length = 0.25
height = 0.25
width = 0.25
M = 26
N = 26
O = 26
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
viscosity = 0.002
density = 1.0
delta_t = 0.001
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
P = scipy.sparse.dia_matrix((p_nodes,p_nodes))

# fill the arrays

def obtain_x_velocity():
    n = 0
    vel = numpy.zeros(u_nodes)
    for i in range(0,o1):
        for j in range(0,n1):
            for k in range(0,m1):
                if(k == 0):
                    vel[n] = 0.0
                elif(k == m1-1):
                    vel[n] = 0.0
                elif (j == 0):
                    vel[n] = u_prev[n] - 3.0*coeff*u[n] + coeff*u[n+m1] + 2.0*coeff*0.0
                elif (j == n1-1):
                    vel[n] = u_prev[n] - 3.0*coeff*u[n] + coeff*u[n-m1] + 2.0*coeff*1.0
                elif (i == 0):
                    vel[n] = u_prev[n] - 3.0*coeff*u[n] + coeff*u[n+m1*n1] + 2.0*coeff*0.0
                elif (i == o1-1):
                    vel[n] = u_prev[n] - 3.0*coeff*u[n] + coeff*u[n-m1*n1] + 2.0*coeff*0.0
                else:
                    vn = ((v[(i)*(m2*n2) + (j)*m2 + k-1 + m2] + v[(i)*(m2*n2) + (j)*m2 + k + m2])/2.0)
                    vs = ((v[(i)*(m2*n2) + (j)*m2 + k-1] + v[(i)*(m2*n2) + (j)*m2 + k])/2.0)
                    wt = ((w[(i)*(m3*n3) + (j)*m3 + k-1 + m3*n3] + w[(i)*(m3*n3) + (j)*m3 + k + m3*n3])/2.0)
                    wb = ((w[(i)*(m3*n3) + (j)*m3 + k-1] + w[(i)*(m3*n3) + (j)*m3 + k])/2.0)
                    diff_flux = coeff*(u[n+1] + u[n-1] + u[n+m1] + u[n-m1] + u[n+m1*n1] + u[n-m1*n1] - 6.0*u[n])
                    conv_flux = 0.25*F*(u[n+1]*u[n+1] - u[n-1]*u[n-1] + u[n]*(u[n+1] - u[n-1])) + 0.5*F*(vn*u[n+m1] - vs*u[n-m1]) + 0.5*F*(wt*u[n+m1*n1] - wb*u[n-m1*n1])
                    vel[n] = u_prev[n] - conv_flux + diff_flux
                n = n + 1
    return vel

def obtain_y_velocity():
    n = 0
    vel = numpy.zeros(v_nodes)
    for i in range(0,o2):
        for j in range(0,n2):
            for k in range(0,m2):
                if(k == 0):
                    vel[n] = v_prev[n] - 3.0*coeff*v[n] + coeff*v[n+1] + 2.0*coeff*0.0
                elif(k == m2-1):
                    vel[n] = v_prev[n] - 3.0*coeff*v[n] + coeff*v[n-1] + 2.0*coeff*0.0
                elif (j == 0):
                    vel[n] = 0.0
                elif (j == n2-1):
                    vel[n] = 0.0
                elif (i == 0):
                    vel[n] = v_prev[n] - 3.0*coeff*v[n] + coeff*v[n+m2*n2] + 2.0*coeff*0.0
                elif (i == o2-1):
                    vel[n] = v_prev[n] - 3.0*coeff*v[n] + coeff*v[n-m2*n2] + 2.0*coeff*0.0
                else:
                    ue = ((u[i*m1*n1 + (j-1)*m1 + k+1] + u[i*m1*n1 + j*m1 + k+1])/2.0)
                    uw = ((u[i*m1*n1 + (j-1)*m1 + k] + u[i*m1*n1 + j*m1 + k])/2.0)
                    wt = ((w[i*m3*n3 + (j-1)*m3 + k + m3*n3] + w[i*m3*n3 + j*m3 + k + m3*n3])/2.0)
                    wb = ((w[i*m3*n3 + (j-1)*m3 + k] + w[i*m3*n3 + j*m3 + k])/2.0)
                    diff_flux = coeff*(v[n+1] + v[n-1] + v[n+m2] + v[n-m2] + v[n+m2*n2] + v[n-m2*n2] - 6.0*v[n])
                    conv_flux = 0.5*F*(ue*v[n+1] - uw*v[n-1]) + 0.25*F*(v[n+m2]*v[n+m2] - v[n-m2]*v[n-m2] + v[n]*(v[n+m2] - v[n-m2])) + 0.5*F*(wt*v[n+m2*n2] - wb*v[n-m2*n2])
                    vel[n] = v_prev[n] - conv_flux + diff_flux
                n = n + 1
    return vel

def obtain_z_velocity():
    n = 0
    vel = numpy.zeros(w_nodes)
    for i in range(0,o3):
        for j in range(0,n3):
            for k in range(0,m3):
                if(k == 0):
                    vel[n] = w_prev[n] - 3.0*coeff*w[n] + coeff*w[n+1] + 2.0*coeff*0.0
                elif(k == m3-1):
                    vel[n] = w_prev[n] - 3.0*coeff*w[n] + coeff*w[n-1] + 2.0*coeff*0.0
                elif (j == 0):
                    vel[n] = w_prev[n] - 3.0*coeff*w[n] + coeff*w[n+m3] + 2.0*coeff*0.0
                elif (j == n3-1):
                    vel[n] = w_prev[n] - 3.0*coeff*w[n] + coeff*w[n-m3] + 2.0*coeff*0.0
                elif (i == 0):
                    vel[n] = 0.0
                elif (i == o3-1):
                    vel[n] = 0.0
                else:
                    ue = ((u[(i-1)*m1*n1 + j*m1 + k+1] + u[i*m1*n1 + j*m1 + k+1])/2.0)
                    uw = ((u[(i-1)*m1*n1 + j*m1 + k] + u[i*m1*n1 + j*m1 + k])/2.0)
                    vn = ((v[(i-1)*m2*n2 + j*m2 + k + m2] + v[i*m2*n2 + j*m2 + k + m2])/2.0)
                    vs = ((v[(i-1)*m2*n2 + j*m2 + k] + v[i*m2*n2 + j*m2 + k])/2.0)
                    diff_flux = coeff*(w[n+1] + w[n-1] + w[n+m3] + w[n-m3] + w[n+m3*n3] + w[n-m3*n3] - 6.0*w[n])
                    conv_flux = 0.5*F*(ue*w[n+1] - uw*w[n-1]) + 0.5*F*(vn*w[n+m3] - vs*w[n-m3]) + 0.25*F*(w[n+m3*n3]*w[n+m3*n3] - w[n-m3*n3]*w[n-m3*n3] + w[n]*(w[n+m3*n3] - w[n-m3*n3]))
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

def fill_matrix_P():
    grid_array = numpy.zeros(p_nodes)
    P.setdiag(Ap,k=0)
    P.setdiag(Ae,k=1)
    grid_array = Aw[1:p_nodes]
    P.setdiag(grid_array,k=-1)
    P.setdiag(An,k=(M-1))
    grid_array = As[(M-1):p_nodes]
    P.setdiag(grid_array,k=-(M-1))
    P.setdiag(At,k=(M-1)*(N-1))
    grid_array = Ab[(M-1)*(N-1):p_nodes]
    P.setdiag(grid_array,k=-((M-1)*(N-1)))

# find the divergence of velocity

def velocity_divergence():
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

def pressure_gradient(arg):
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

# set up the simulation

ctr = 0
index = 12
error = 10000.0
net_vel_div = 0.0
pressure_field()
fill_matrix_P()
solve = scipy.sparse.linalg.factorized(P)

# iterate in time to find steady state solution

for i in range(0,1001):
    u = obtain_x_velocity()
    v = obtain_y_velocity()
    w = obtain_z_velocity()
    net_vel_div = velocity_divergence()
    print('time step',i,'with net velocity divergence',net_vel_div)
    #pressure = scipy.sparse.linalg.spsolve(P,vel_div)
    pressure = solve(vel_div) 
    pressure_gradient(1)
    pressure_gradient(2)
    pressure_gradient(3)
    u = u - grad_px
    v = v - grad_py
    w = w - grad_pz
    net_vel_div = velocity_divergence()
    print('net velocity divergence after pressure projection',net_vel_div,'\n')
    if (i%25 == 0):
        plot_graphs(i)
    u_prev = u
    v_prev = v
    w_prev = w

# verification against literature
# Albensoeder & Kuhlmann (2005), J. Comput. Phys. 206, Tables 5 and 6: cubic cavity, rigid end walls, Re = 1000

AK_y = [1.0000, 0.9766, 0.9688, 0.9609, 0.9531, 0.8516, 0.7344, 0.6172, 0.5000, 0.4531, 0.2813, 0.1719, 0.1016, 0.0703, 0.0625, 0.0547, 0.0000]
AK_u = [1.0000000, 0.5896414, 0.4844275, 0.3982086, 0.3317110, 0.1218293, 0.0733444, 0.0390483, 0.0080177, -0.0061192, -0.1099894, -0.2516006, -0.2729293, -0.2369550, -0.2228255, -0.2062332, 0.0000000]
AK_x = [1.0000, 0.9688, 0.9609, 0.9531, 0.9453, 0.9063, 0.8594, 0.8047, 0.5000, 0.2344, 0.2266, 0.1563, 0.0938, 0.0781, 0.0703, 0.0625, 0.0000]
AK_v = [0.0000000, -0.1886420, -0.2409470, -0.2903172, -0.3351117, -0.4342302, -0.3111715, -0.1522299, 0.0367355, 0.1698661, 0.1758025, 0.2292360, 0.2440743, 0.2350273, 0.2274623, 0.2173841, 0.0000000]

u3 = u.reshape(o1,n1,m1)
v3 = v.reshape(o2,n2,m2)
w3 = w.reshape(o3,n3,m3)
U_lid = 1.0
Re = U_lid*length/k_viscosity

# 1. centrelines through the middle of the cavity 
iz1 = (o1-1)//2
iz2 = o1//2
y_c = numpy.concatenate(([0.0], (numpy.arange(n1) + 0.5)*delta_x, [height]))/length
u_c = numpy.concatenate(([0.0], 0.25*(u3[iz1,:,(m1-1)//2] + u3[iz1,:,m1//2] + u3[iz2,:,(m1-1)//2] + u3[iz2,:,m1//2]), [U_lid]))/U_lid
x_c = numpy.concatenate(([0.0], (numpy.arange(m2) + 0.5)*delta_x, [length]))/length
v_c = numpy.concatenate(([0.0], 0.25*(v3[iz1,(n2-1)//2,:] + v3[iz1,n2//2,:] + v3[iz2,(n2-1)//2,:] + v3[iz2,n2//2,:]), [0.0]))/U_lid
du = numpy.interp(AK_y, y_c, u_c) - numpy.array(AK_u)
dv = numpy.interp(AK_x, x_c, v_c) - numpy.array(AK_v)
print('')
print('Re =', Re, ' grid', M-1, 'cells per side')
print('u on the vertical centreline against Albensoeder & Kuhlmann (Re = 1000): max |difference| = %.4f, rms = %.4f' % (numpy.max(numpy.fabs(du)), numpy.sqrt(numpy.mean(du*du))))
print('v on the horizontal centreline against Albensoeder & Kuhlmann (Re = 1000): max |difference| = %.4f, rms = %.4f' % (numpy.max(numpy.fabs(dv)), numpy.sqrt(numpy.mean(dv*dv))))
print('min of u: here %.4f, Albensoeder & Kuhlmann -0.2729' % numpy.min(u_c))

# 2. symmetry about z = 1/2
print('symmetry: max |u(z) - u(1-z)| = %e, max |v(z) - v(1-z)| = %e, max |w(z) + w(1-z)| = %e' % (numpy.max(numpy.fabs(u3 - u3[::-1,:,:])), numpy.max(numpy.fabs(v3 - v3[::-1,:,:])), numpy.max(numpy.fabs(w3 + w3[::-1,:,:]))))

# comparison plot with Albensoeder & Kuhlmann (added 25 Dec 2026)

fig4,ax = plt.subplots(1,2,figsize=(10,4.5))
ax[0].plot(u_c, y_c, 'k-', label='this code')
ax[0].plot(AK_u, AK_y, 'ko', mfc='none', label='Albensoeder & Kuhlmann (2005)')
ax[0].set_xlabel('u on the vertical centreline')
ax[0].set_ylabel('y')
ax[0].legend(loc=4)
ax[1].plot(x_c, v_c, 'k-')
ax[1].plot(AK_x, AK_v, 'ko', mfc='none')
ax[1].set_xlabel('x')
ax[1].set_ylabel('v on the horizontal centreline')
fig4.suptitle('mid-span plane z = 1/2, Re = %d, %d cells per side' % (int(round(Re)), M-1))
fig4.tight_layout()
plt.savefig('AK_check.png')
