import numpy
import cupy
import numba
import scipy
import math
import sys
from time import time
from numba import cuda
import matplotlib.pyplot as plt
numpy.set_printoptions(threshold=sys.maxsize)

# channel parameters

viscosity = 1.e-2
density = 1.0
delta_t = 0.0002
k_viscosity = viscosity/density
t = 5.0
time_steps = int(t/delta_t)
inlet_vel = numpy.ones(time_steps+1)

c_dia = 0.2
c_len = 1.0
ml = 201
nl = 41
ol = 41
delta_x = c_len/(ml-1)
mid = nl//2
F = (delta_t)/(delta_x)
alpha_x = (k_viscosity*delta_t)/(delta_x*delta_x)

cu_nodes = ml*(nl-1)*(ol-1)
cv_nodes = (ml-1)*nl*(ol-1)
cw_nodes = (ml-1)*(nl-1)*ol

cu = numpy.zeros(cu_nodes)
cu_prev = numpy.zeros(cu_nodes)
c_gpx = numpy.zeros(cu_nodes)
cv = numpy.zeros(cv_nodes)
cv_prev = numpy.zeros(cv_nodes)
c_gpy = numpy.zeros(cv_nodes)
cw = numpy.zeros(cw_nodes)
cw_prev = numpy.zeros(cw_nodes)
c_gpz = numpy.zeros(cw_nodes)

# fill the channel velocity arrays

@numba.njit
def x_channel(t_step,cu,cv,cw,cu_prev):
    n = 0
    conv_x = 0.0
    conv_y = 0.0
    conv_z = 0.0
    diff_x = 0.0
    diff_y = 0.0
    diff_z = 0.0
    for i in range(0,ol-1):
        for j in range(0,nl-1):
            for k in range(0,ml):
                if (k == 0):
                    cu[n] = inlet_vel[t_step]
                elif (k == ml-1):
                    conv_x = 0.5*(cu[n]*cu[n] - cu[n-1]*cu[n-1])
                    diff_x = 2.0*(cu[n-1] - cu[n])
                    if (j != 0 and j != nl-2 and i != 0 and i != ol-2):
                        diff_y = (cu[n+ml] - 2.0*cu[n] + cu[n-ml])
                        diff_z = (cu[n+(ml*(nl-1))] - 2.0*cu[n] + cu[n-(ml*(nl-1))])
                    cu[n] = cu_prev[n] - F*conv_x + alpha_x*(diff_x + diff_y + diff_z)
                elif (j == 0):
                    conv_x = cu[n+1]*cu[n+1] - cu[n-1]*cu[n-1]
                    conv_y = 0.0
                    conv_z = 0.0
                    diff_x = (cu[n+1] - 2.0*cu[n] + cu[n-1])
                    diff_y = (cu[n+ml] - 3.0*cu[n])
                    if (i == 0):
                        diff_z = (cu[n+(ml*(nl-1))] - 3.0*cu[n])
                    elif (i == ol-2):
                        diff_z = (-3.0*cu[n] + cu[n-(ml*(nl-1))])
                    else:
                        diff_z = (cu[n+(ml*(nl-1))] - 2.0*cu[n] + cu[n-(ml*(nl-1))])
                    cu[n] = cu_prev[n] - F*conv_x + alpha_x*(diff_x + diff_y + diff_z)
                elif (j == nl-2):
                    conv_x = cu[n+1]*cu[n+1] - cu[n-1]*cu[n-1]
                    conv_y = 0.0
                    conv_z = 0.0
                    diff_x = (cu[n+1] - 2.0*cu[n] + cu[n-1])
                    diff_y = (-3.0*cu[n] + cu[n-ml])
                    if (i == 0):
                        diff_z = (cu[n+(ml*(nl-1))] - 3.0*cu[n])
                    elif (i == ol-2):
                        diff_z = (cu[n-(ml*(nl-1))] - 3.0*cu[n])
                    else:
                        diff_z = (cu[n+(ml*(nl-1))] - 2.0*cu[n] + cu[n-(ml*(nl-1))])
                    cu[n] = cu_prev[n] - F*conv_x + alpha_x*(diff_x + diff_y + diff_z)
                elif (i == 0):
                    conv_x = cu[n+1]*cu[n+1] - cu[n-1]*cu[n-1]
                    conv_y = 0.0
                    conv_z = 0.0
                    diff_x = (cu[n+1] - 2.0*cu[n] + cu[n-1])
                    diff_y = (cu[n+ml] - 2.0*cu[n] + cu[n-ml])
                    diff_z = (cu[n+(ml*(nl-1))] - 3.0*cu[n])
                    cu[n] = cu_prev[n] - F*conv_x + alpha_x*(diff_x + diff_y + diff_z)
                elif (i == ol-2):
                    conv_x = cu[n+1]*cu[n+1] - cu[n-1]*cu[n-1]
                    conv_y = 0.0
                    conv_z = 0.0
                    diff_x = (cu[n+1] - 2.0*cu[n] + cu[n-1])
                    diff_y = (cu[n+ml] - 2.0*cu[n] + cu[n-ml])
                    diff_z = (-3.0*cu[n] + cu[n-(ml*(nl-1))])
                    cu[n] = cu_prev[n] - F*conv_x + alpha_x*(diff_x + diff_y + diff_z)
                elif ( i != 0 and i != ol-2 and j != 0 and j != nl-2 and k != 0 and k != ml-1 ):
                    uN = cu[n+ml]
                    uS = cu[n-ml]
                    uT = cu[n+ml*(nl-1)]
                    uB = cu[n-ml*(nl-1)]
                    vn = ((cv[i*(ml-1)*nl + j*(ml-1) + k-1 + (ml-1)] + cv[i*(ml-1)*nl + j*(ml-1) + k + (ml-1)])/2.0)
                    vs = ((cv[i*(ml-1)*nl + j*(ml-1) + k-1] + cv[i*(ml-1)*nl + j*(ml-1) + k])/2.0)
                    wt = ((cw[i*(ml-1)*(nl-1) + j*(ml-1) + k-1 + (ml-1)*(nl-1)] + cw[i*(ml-1)*(nl-1) + j*(ml-1) + k + (ml-1)*(nl-1)])/2.0)
                    wb = ((cw[i*(ml-1)*(nl-1) + j*(ml-1) + k-1] + cw[i*(ml-1)*(nl-1) + j*(ml-1) + k])/2.0)
                    diff_flux = alpha_x*(cu[n+1] + cu[n-1] + uN + uS + uT + uB - 6.0*cu[n])
                    conv_flux = 0.25*F*(cu[n+1]*cu[n+1] - cu[n-1]*cu[n-1] + cu[n]*(cu[n+1] - cu[n-1])) + 0.5*F*(vn*uN - vs*uS) + 0.5*F*(wt*uT - wb*uB)
                    cu[n] = cu_prev[n] - conv_flux + diff_flux
                n = n + 1

@numba.njit
def y_channel(cu,cv,cw,cv_prev):
    n = 0
    conv_x = 0.0
    conv_y = 0.0
    conv_z = 0.0
    diff_x = 0.0
    diff_y = 0.0
    diff_z = 0.0
    for i in range(0,ol-1):
        for j in range(0,nl):
            for k in range(0,ml-1):
                if (j == 0):
                    cv[n] = 0.0
                elif (j == nl-1):
                    cv[n] = 0.0
                elif (k == 0):
                    conv_x = 0.0
                    conv_y = (cv[n+ml-1]*cv[n+ml-1] - cv[n-ml+1]*cv[n-ml+1])
                    conv_z = 0.0
                    diff_x = (cv[n+1] - 3.0*cv[n])
                    diff_y = (cv[n+ml-1] - 2.0*cv[n] + cv[n-ml+1])
                    if (i == 0):
                        diff_z = (cv[n+(nl*(ml-1))] - 3.0*cv[n])
                    elif (i == ol-2):
                        diff_z = (-3.0*cv[n] + cv[n-(nl*(ml-1))])
                    else:
                        diff_z = (cv[n+(nl*(ml-1))] - 2.0*cv[n] + cv[n-(nl*(ml-1))])
                    cv[n] = cv_prev[n] - F*conv_x + alpha_x*(diff_x + diff_y + diff_z)
                elif (k == ml-2):
                    conv_x = 0.0
                    conv_y = (cv[n+ml-1]*cv[n+ml-1] - cv[n-ml+1]*cv[n-ml+1])
                    conv_z = 0.0
                    diff_x = (cv[n-1] - cv[n])
                    diff_y = (cv[n+ml-1] - 2.0*cv[n] + cv[n-ml+1])
                    if (i == 0):
                        diff_z = (cv[n+(nl*(ml-1))] - 3.0*cv[n])
                    elif (i == ol-2):
                        diff_z = (-3.0*cv[n] + cv[n-(nl*(ml-1))])
                    else:
                        diff_z = (cv[n+(nl*(ml-1))] - 2.0*cv[n] + cv[n-(nl*(ml-1))])
                    cv[n] = cv_prev[n] - F*conv_x + alpha_x*(diff_x + diff_y + diff_z)
                elif (i == 0):
                    conv_x = 0.0
                    conv_y = (cv[n+ml-1]*cv[n+ml-1] - cv[n-ml+1]*cv[n-ml+1])
                    conv_z = 0.0
                    diff_x = (cv[n+1] - 2.0*cv[n] + cv[n-1])
                    diff_y = (cv[n+ml-1] - 2.0*cv[n] + cv[n-ml+1])
                    diff_z = (cv[n+(nl*(ml-1))] - 3.0*cv[n])
                    cv[n] = cv_prev[n] - F*conv_x + alpha_x*(diff_x + diff_y + diff_z)
                elif (i == ol-2):
                    conv_x = 0.0
                    conv_y = 0.0
                    conv_z = 0.0
                    diff_x = (cv[n+1] - 2.0*cv[n] + cv[n-1])
                    diff_y = (cv[n+ml-1] - 2.0*cv[n] + cv[n-ml+1])
                    diff_z = (-3.0*cv[n] + cv[n-(nl*(ml-1))])
                    cv[n] = cv_prev[n] - F*conv_x + alpha_x*(diff_x + diff_y + diff_z)
                elif ( i != 0 and i != ol-2 and j != 0 and j != nl-1 and k != 0 and k != ml-2 ):
                    vE = cv[n+1]
                    vW = cv[n-1]
                    vN = cv[n+(ml-1)]
                    vS = cv[n-(ml-1)]
                    vT = cv[n+(ml-1)*nl]
                    vB = cv[n-(ml-1)*nl]
                    ue = ((cu[i*ml*(nl-1) + (j-1)*ml + k+1] + cu[i*ml*(nl-1) + j*ml + k+1])/2.0)
                    uw = ((cu[i*ml*(nl-1) + (j-1)*ml + k] + cu[i*ml*(nl-1) + j*ml + k])/2.0)
                    wt = ((cw[i*(ml-1)*(nl-1) + (j-1)*(ml-1) + k + (ml-1)*(nl-1)] + cw[i*(ml-1)*(nl-1) + j*(ml-1) + k + (ml-1)*(nl-1)])/2.0)
                    wb = ((cw[i*(ml-1)*(nl-1) + (j-1)*(ml-1) + k] + cw[i*(ml-1)*(nl-1) + j*(ml-1) + k])/2.0)
                    diff_flux = alpha_x*(vE + vW + vN + vS + vT + vB - 6.0*cv[n])
                    conv_flux = 0.5*F*(ue*vE - uw*vW) + 0.25*F*(vN*vN - vS*vS + cv[n]*(vN - vS)) + 0.5*F*(wt*vT - wb*vB)
                    cv[n] = cv_prev[n] - conv_flux + diff_flux
                n = n + 1

@numba.njit
def z_channel(cu,cv,cw,cw_prev):
    n = 0
    conv_x = 0.0
    conv_y = 0.0
    conv_z = 0.0
    diff_x = 0.0
    diff_y = 0.0
    diff_z = 0.0
    for i in range(0,ol):
        for j in range(0,nl-1):
            for k in range(0,ml-1):
                if (i == 0):
                    cw[n] = 0.0
                elif (i == ol-1):
                    cw[n] = 0.0
                elif (k == 0):
                    conv_x = 0.0
                    conv_y = 0.0
                    conv_z = cw[n+((ml-1)*(nl-1))]*cw[n+((ml-1)*(nl-1))] - cw[n-((ml-1)*(nl-1))]*cw[n-((ml-1)*(nl-1))]
                    diff_x = (cw[n+1] - 3.0*cw[n])
                    diff_z = (cw[n+((nl-1)*(ml-1))] - 2.0*cw[n] + cw[n-((nl-1)*(ml-1))])
                    if (j == 0):
                        diff_y = (cw[n+ml-1] - 3.0*cw[n])
                    elif (j == nl-2):
                        diff_y = (-3.0*cw[n] + cw[n-ml+1])
                    else:
                        diff_y = (cw[n+ml-1] - 2.0*cw[n] + cw[n-ml+1])
                    cw[n] = cw_prev[n] - F*conv_x + alpha_x*(diff_x + diff_y + diff_z)
                elif (k == ml-2):
                    conv_x = 0.0
                    conv_y = 0.0
                    conv_z = cw[n+((ml-1)*(nl-1))]*cw[n+((ml-1)*(nl-1))] - cw[n-((ml-1)*(nl-1))]*cw[n-((ml-1)*(nl-1))]
                    diff_x = (cw[n-1] - cw[n])
                    diff_z = (cw[n+((nl-1)*(ml-1))] - 2.0*cw[n] + cw[n-((nl-1)*(ml-1))])
                    if (j == 0):
                        diff_y = (cw[n+ml-1] - 3.0*cw[n])
                    elif (j == nl-2):
                        diff_y = (-3.0*cw[n] + cw[n-ml+1])
                    else:
                        diff_y = (cw[n+ml-1] - 2.0*cw[n] + cw[n-ml+1])
                    cw[n] = cw_prev[n] - F*conv_x + alpha_x*(diff_x + diff_y + diff_z)
                elif (j == 0):
                    conv_x = 0.0
                    conv_y = 0.0
                    conv_z = cw[n+((ml-1)*(nl-1))]*cw[n+((ml-1)*(nl-1))] - cw[n-((ml-1)*(nl-1))]*cw[n-((ml-1)*(nl-1))]
                    diff_x = (cw[n+1] - 2.0*cw[n] + cw[n-1])
                    diff_y = (cw[n+ml-1] - 3.0*cw[n])
                    diff_z = (cw[n+((nl-1)*(ml-1))] - 2.0*cw[n] + cw[n-((nl-1)*(ml-1))])
                    cw[n] = cw_prev[n] - F*conv_x + alpha_x*(diff_x + diff_y + diff_z)
                elif (j == nl-2):
                    conv_x = 0.0
                    conv_y = 0.0
                    conv_z = cw[n+((ml-1)*(nl-1))]*cw[n+((ml-1)*(nl-1))] - cw[n-((ml-1)*(nl-1))]*cw[n-((ml-1)*(nl-1))]
                    diff_x = (cw[n+1] - 2.0*cw[n] + cw[n-1])
                    diff_y = (-3.0*cw[n] + cw[n-ml+1])
                    diff_z = (cw[n+((nl-1)*(ml-1))] - 2.0*cw[n] + cw[n-((nl-1)*(ml-1))])
                    cw[n] = cw_prev[n] - F*conv_x + alpha_x*(diff_x + diff_y + diff_z)
                elif ( i != 0 and i != ol-1 and j != 0 and j != nl-2 and k != 0 and k != ml-2 ):
                    wE = cw[n+1]
                    wW = cw[n-1]
                    wN = cw[n+(ml-1)]
                    wS = cw[n-(ml-1)]
                    wT = cw[n+(ml-1)*(nl-1)]
                    wB = cw[n-(ml-1)*(nl-1)]
                    ue = ((cu[(i-1)*ml*(nl-1) + j*ml + k+1] + cu[i*ml*(nl-1) + j*ml + k+1])/2.0)
                    uw = ((cu[(i-1)*ml*(nl-1) + j*ml + k] + cu[i*ml*(nl-1) + j*ml + k])/2.0)
                    vn = ((cv[(i-1)*(ml-1)*nl + j*(ml-1) + k + (ml-1)] + cv[i*(ml-1)*nl + j*(ml-1) + k + (ml-1)])/2.0)
                    vs = ((cv[(i-1)*(ml-1)*nl + j*(ml-1) + k] + cv[i*(ml-1)*nl + j*(ml-1) + k])/2.0)
                    diff_flux = alpha_x*(wE + wW + wN + wS + wT + wB - 6.0*cw[n])
                    conv_flux = 0.5*F*(ue*wE - uw*wW) + 0.5*F*(vn*wN - vs*wS) + 0.25*F*(wT*wT - wB*wB + cw[n]*(wT - wB))
                    cw[n] = cw_prev[n] - conv_flux + diff_flux
                n = n + 1

# plot the graphs

def plot_graphs(arg):
	u_vel = numpy.zeros((nl-1,ml))
	p_f = numpy.zeros((nl-1,ml))
	v_vel = numpy.zeros((nl,ml-1))
	w_vel = numpy.zeros((nl-1,ml-1))
	v_mag = numpy.zeros((nl-1,ml-1))
	n = mid*((nl-1)*ml)
	for i in range(0,nl-1):
		for j in range(0,ml):
			u_vel[i,j] = cu[n]
			p_f[i,j] = channel_p[n]
			n = n+1
	n = mid*(nl*(ml-1))
	for i in range(0,nl):
	    for j in range(0,ml-1):
	        v_vel[i,j] = cv[n]
	        n = n + 1
	n = mid*((nl-1)*(ml-1))
	for j in range(0,nl-1):
	    for k in range(0,ml-1):
	        w_vel[j,k] = cw[n]
	        v_mag[j,k] = p_mag[n]
	        n = n + 1
	x = numpy.linspace(0.0,c_len,ml)
	y = numpy.linspace(delta_x/2.0,c_dia-delta_x/2.0,nl-1)
	X,Y = numpy.meshgrid(x,y)
	fig1,ax = plt.subplots(1,1)
	cp1 = ax.contourf(X,Y,u_vel)
	fig1.colorbar(cp1)
	ax.set_title('x-velocity contour plot')
	ax.set_xlabel('distance along x')
	char = 'u_vel'+str(arg)+'.jpg'
	plt.savefig(char)
	fig5,ax = plt.subplots(1,1)
	cp5 = ax.contourf(X,Y,p_f)
	fig5.colorbar(cp5)
	ax.set_title('pressure contour plot')
	ax.set_xlabel('distance along x')
	char = 'p'+str(arg)+'.jpg'
	plt.savefig(char)
	x = numpy.linspace(delta_x/2.0,c_len-delta_x/2.0,ml-1)
	y = numpy.linspace(0.0,c_dia,nl)
	X,Y = numpy.meshgrid(x,y)
	fig2,ax = plt.subplots(1,1)
	cp2 = ax.contourf(X,Y,v_vel)
	fig2.colorbar(cp2)
	ax.set_title('y-velocity contour plot')
	ax.set_xlabel('distance along x')
	char = 'v_vel'+str(arg)+'.jpg'
	plt.savefig(char)
	x = numpy.linspace(delta_x/2.0,c_len-delta_x/2.0,ml-1)
	y = numpy.linspace(delta_x/2.0,c_dia-delta_x/2.0,nl-1)
	X,Y = numpy.meshgrid(x,y)
	fig3,ax = plt.subplots(1,1)
	cp3 = ax.contourf(X,Y,w_vel)
	fig3.colorbar(cp3)
	ax.set_title('z-velocity contour plot')
	ax.set_xlabel('distance along x')
	char = 'w_vel'+str(arg)+'.jpg'
	plt.savefig(char)
	fig4,ax = plt.subplots(1,1)
	cp4 = ax.contourf(X,Y,v_mag)
	fig4.colorbar(cp4)
	ax.set_title('velocity magnitude contour plot')
	ax.set_xlabel('distance along x')
	char = 'vel_mag'+str(arg)+'.jpg'
	plt.savefig(char)

# channel velocity divergence/pressure

p_div = numpy.zeros((ml-1)*(nl-1)*(ol-1))
p_mag = numpy.zeros((ml-1)*(nl-1)*(ol-1))
p_cen = numpy.zeros(ml*(nl-1)*(ol-1))
pe = numpy.zeros(ml*(nl-1)*(ol-1))
pw = numpy.zeros(ml*(nl-1)*(ol-1))
pn = numpy.zeros(ml*(nl-1)*(ol-1))
ps = numpy.zeros(ml*(nl-1)*(ol-1))
pt = numpy.zeros(ml*(nl-1)*(ol-1))
pb = numpy.zeros(ml*(nl-1)*(ol-1))
channel_p = numpy.zeros(ml*(nl-1)*(ol-1))
p_b = numpy.zeros(ml*(nl-1)*(ol-1))

def channel_pressure():
    n = 0
    for i in range(0,ol-1):
        for j in range(0,nl-1):
            for k in range(0,ml):
                if (k == ml-1):
                    p_cen[n] = 1.0
                else:
                    if (i == 0):
                        p_cen[n] = p_cen[n] + 1.0
                        pt[n] = -1.0
                    if (j == 0):
                        p_cen[n] = p_cen[n] + 1.0
                        pn[n] = -1.0
                    if (k == 0):
                        p_cen[n] = p_cen[n] + 1.0
                        pe[n] = -1.0
                    if (i == ol-2):
                        p_cen[n] = p_cen[n] + 1.0
                        pb[n] = -1.0
                    if (j == nl-2):
                        p_cen[n] = p_cen[n] + 1.0
                        ps[n] = - 1.0
                    if (i != 0 and i != ol-2):
                        p_cen[n] = p_cen[n] + 2.0
                        pt[n] = -1.0
                        pb[n] = -1.0
                    if (j != 0 and j != nl-2):
                        p_cen[n] = p_cen[n] + 2.0
                        pn[n] = -1.0
                        ps[n] = -1.0
                    if (k != 0 and k != ml-1):
                        p_cen[n] = p_cen[n] + 2.0
                        pe[n] = -1.0
                        pw[n] = -1.0 
                n = n + 1

def fill_matrix_P():
	P.setdiag(p_cen,k=0)
	P.setdiag(pe,k=1)
	P.setdiag(pw[1:],k=-1)
	P.setdiag(pn,k=ml)
	P.setdiag(ps[ml:],k=-ml)
	P.setdiag(pt,k=(ml)*(nl-1))
	P.setdiag(pb[(ml)*(nl-1):],k=-((ml)*(nl-1)))

P = scipy.sparse.dia_matrix((ml*(nl-1)*(ol-1),ml*(nl-1)*(ol-1)))
channel_pressure()
fill_matrix_P()
solve = scipy.sparse.linalg.factorized(P)

@numba.njit
def velocity_divergence(cu,cv,cw,p_div,p_mag):
    n = 0
    for i in range(0,ol-1):
        for j in range(0,nl-1):
            for k in range(0,ml-1):
                i1 = i*ml*(nl-1) + j*ml + k
                i2 = i*ml*(nl-1) + j*ml + k+1
                i3 = i*(ml-1)*nl + j*(ml-1) + k
                i4 = i*(ml-1)*nl + j*(ml-1) + k + ml-1
                i5 = i*(ml-1)*(nl-1) + j*(ml-1) + k
                i6 = i*(ml-1)*(nl-1) + j*(ml-1) + k + (ml-1)*(nl-1)
                p_div[n] = cu[i2] - cu[i1] + cv[i4] - cv[i3] + cw[i6] - cw[i5]
                p_mag[n] = math.sqrt(((cu[i2]+cu[i1])*(cu[i2]+cu[i1]))/4.0 + ((cv[i4]+cv[i3])*(cv[i4]+cv[i3]))/4.0 + ((cw[i6]+cw[i5])*(cw[i6]+cw[i5]))/4.0)
                n = n + 1

@numba.njit
def obtain_b(p_div,p_b):
    m = 0
    n = 0
    for i in range(0,ol-1):
        for j in range(0,nl-1):
            for k in range(0,ml):
                if (k != ml-1):
                    p_b[m] = p_div[n]
                    n = n + 1
                m = m + 1

def channel_pressure_gradient(arg):
    if ( arg == 1 ):
        n = 0
        for i in range(0,ol-1):
            for j in range(0,nl-1):
                for k in range(0,ml):
                    if ( k != 0 ):
                        c_gpx[n] = channel_p[i*(nl-1)*ml + j*ml + k] - channel_p[i*(nl-1)*ml + j*ml + k-1]
                    n = n + 1
    if ( arg == 2 ):
        n = 0
        for i in range(0,ol-1):
            for j in range(0,nl):
                for k in range(0,ml-1):
                    if (j != 0 and j != nl-1):
                        c_gpy[n] = channel_p[i*(nl-1)*ml + j*ml + k] - channel_p[i*(nl-1)*ml + (j-1)*ml + k]
                    n = n + 1
    if ( arg == 3 ):
        n = 0
        for i in range(0,ol):
            for j in range(0,nl-1):
                for k in range(0,ml-1):
                    if (i != 0 and i != ol-1):
                        c_gpz[n] = channel_p[i*(nl-1)*ml + j*ml + k] - channel_p[(i-1)*(nl-1)*ml + j*ml + k]
                    n = n + 1

for i in range(1,time_steps+1):
    x_channel(i,cu,cv,cw,cu_prev)
    y_channel(cu,cv,cw,cv_prev)
    z_channel(cu,cv,cw,cw_prev)
    velocity_divergence(cu,cv,cw,p_div,p_mag)
    obtain_b(p_div,p_b)
    print('time step',i,'initial net velocity divergence',numpy.linalg.norm(p_div))
    channel_p = solve(p_b)
    channel_pressure_gradient(1)
    channel_pressure_gradient(2)
    channel_pressure_gradient(3)
    cu = cu + c_gpx
    cv = cv + c_gpy
    cw = cw + c_gpz
    velocity_divergence(cu,cv,cw,p_div,p_mag)
    print(numpy.max(cu),inlet_vel[i])
    print('net velocity divergence after projection',numpy.linalg.norm(p_div),'\n')
    if (i%10000 == 0):
        plot_graphs(i)
    cu_prev = cu
    cv_prev = cv
    cw_prev = cw

# compare with the fully developed square duct solution - can be found in Shah and London book

def w_exact(y,z):
    w = 1.0 - y*y
    for n in range(0,50):
        a = (2*n+1)*math.pi/2.0
        w = w - (32.0/(math.pi**3))*((-1)**n)*math.cosh(a*z)*math.cos(a*y)/(((2*n+1)**3)*math.cosh(a))
    return w

# mean of w over the cross-section
w_mean = 2.0/3.0
for n in range(0,50):
    a = (2*n+1)*math.pi/2.0
    w_mean = w_mean - (32.0/(math.pi**3))*math.tanh(a)/((a*a)*((2*n+1)**3))

u_in = cu[0]                     # inlet face velocity (uniform inlet)
k_check = 3*(ml-1)//4            # x-station to compare, should be in the developed part

# cross-section at k_check (cell centres in y and z)
u_num = numpy.zeros((ol-1,nl-1))
u_ex = numpy.zeros((ol-1,nl-1))
for i in range(0,ol-1):
    for j in range(0,nl-1):
        n = i*ml*(nl-1) + j*ml + k_check
        y = 2.0*(j+0.5)/(nl-1) - 1.0
        z = 2.0*(i+0.5)/(ol-1) - 1.0
        u_num[i,j] = cu[n]/u_in
        u_ex[i,j] = w_exact(y,z)/w_mean

err = u_num - u_ex
print('x/L at the check station', k_check/(ml-1))
print('u_max/u_mean   DNS', numpy.max(u_num), '  exact (same cells)', numpy.max(u_ex), '  exact (continuous) 2.0963')
print('max |error|', numpy.max(abs(err)), '  rms error', math.sqrt(numpy.mean(err*err)))
print('symmetry: max |u(y) - u(-y)|', numpy.max(abs(u_num - u_num[:,::-1])), '  max |u(z) - u(-z)|', numpy.max(abs(u_num - u_num[::-1,:])))

# centreline velocity along the duct (mean of the four cells around the centre; nl-1 and ol-1 even)
i1 = (ol-1)//2 - 1
i2 = (ol-1)//2
j1 = (nl-1)//2 - 1
j2 = (nl-1)//2
u_c = numpy.zeros(ml)
x_c = numpy.zeros(ml)
for k in range(0,ml):
    u_c[k] = (cu[i1*ml*(nl-1) + j1*ml + k] + cu[i1*ml*(nl-1) + j2*ml + k] + cu[i2*ml*(nl-1) + j1*ml + k] + cu[i2*ml*(nl-1) + j2*ml + k])/(4.0*u_in)
    x_c[k] = k*c_len/(ml-1)
u_c_exact = w_exact(2.0*(j2+0.5)/(nl-1) - 1.0, 2.0*(i2+0.5)/(ol-1) - 1.0)/w_mean

# plots: profile across y next to the centre plane, and centreline velocity along x
y_fine = numpy.linspace(-1.0,1.0,201)
z_plane = 2.0*(i2+0.5)/(ol-1) - 1.0
u_fine = numpy.zeros(201)
for j in range(0,201):
    u_fine[j] = w_exact(y_fine[j],z_plane)/w_mean
y_cells = numpy.zeros(nl-1)
for j in range(0,nl-1):
    y_cells[j] = 2.0*(j+0.5)/(nl-1) - 1.0
fig1,ax = plt.subplots(1,1)
ax.plot(y_fine,u_fine,'k-',label='exact, Shah & London (1978)')
ax.plot(y_cells,u_num[i2,:],'ro',label='DNS')
ax.set_xlabel('y / half-width')
ax.set_ylabel('u / u_mean')
ax.set_title('profile at x/L = '+str(round(k_check/(ml-1),2)))
ax.legend()
plt.savefig('duct_profile.png')
fig2,ax = plt.subplots(1,1)
ax.plot(x_c,u_c,'r-',label='DNS')
ax.axhline(u_c_exact,color='k',linestyle='--',label='exact, fully developed')
ax.set_xlabel('x')
ax.set_ylabel('u_centre / u_mean')
ax.legend()
plt.savefig('duct_centreline.png')

