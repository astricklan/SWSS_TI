import numpy as np


class TImodes:
	def __init__(self,params,DEBUG=False):
		self.g = params['gamma']
		self.k = params['k']
		self.N_p = params['N_p']
		self.N_rho = params['N_rho']
		# add thermal conduction:
		self.N_p += (self.k*params['lambdaF']/(2.*np.pi))**2.
		self.N_rho += (self.k*params['lambdaF']/(2.*np.pi))**2.
		self.DEBUG = DEBUG
	def prepareCubic(self):
		self.R = (2.*self.a**3 + -9.*self.a*self.b + 27.*self.c)/54.
		self.Q = (self.a**2 - 3.*self.b)/9.
		if self.DEBUG:
			print("R={}".format(self.R))
			print("Q={}".format(self.Q))
		RisReal = False
		QisReal = False
		if self.R == np.conjugate(self.R):
			RisReal = True
		if self.Q == np.conjugate(self.Q):
			QisReal = True
		if RisReal and QisReal and self.R.real**2-self.Q.real**3 < 0.:
			self.allRealRoots = True
			self.T = np.arccos(self.R/self.Q**1.5)
			if self.DEBUG:
				print("T = {}".format(self.T))
		else:
			self.allRealRoots = False
			discrim = np.sqrt(self.R**2-self.Q**3)
			D = complex(discrim.real,discrim.imag)
			R = complex(self.R.real,self.R.imag)
			test = R.real*D.real + R.imag*D.imag # same as Re(conjugate(R)*D)
			if self.DEBUG:
				print("discrim = {}, test = {}".format(discrim,test))
			if test < 0.:
				D *= -1.
			self.A = -(R + D)**(1./3.)
			if self.A == complex(0.,0.):
				self.B = complex(0.,0.)
			else:
				self.B = self.Q/self.A
		if self.DEBUG:
			print("(A,B)={},{}".format(self.A,self.B))

	def setCubicField(self):
		if self.DEBUG:
			print("======================")
			print("    Field's cubic     ")
			print("======================")
		self.a = self.N_rho
		self.b = self.k**2 
		self.c = self.N_p*self.k**2/self.g 
		#print "a = {}, b = {}, c = {}".format(self.a,self.b,self.c)
		self.prepareCubic()
	def pressureAmplitudes(self,p0,nR,nI):
		Preal = self.g*(nI**2 - nR**2)/self.k**2
		Pimag = -2.*self.g*nR*nI/self.k**2
		return Preal,Pimag
	def cubicFunc(self,x):
# 		x = n+self.n0
		return x**3 + self.a*x**2 + self.b*x + self.c
	def rootFinder(self,choice="Field",params=None):
		if choice == "Field":
			self.setCubicField()
		#Numerically solve for the thermal mode using Brent's method
		#return brentq(self.cubicFunc,1e-5,1e5,rtol=1e-28,maxiter=200,full_output=True,disp=True)
		root = newton(self.cubicFunc, 0.5, fprime=None, args=(), tol=1e-13, maxiter=50,fprime2=None)
		if self.DEBUG:
			print("Newton's method found root = {}".format(root))
		return root
	def getRoots(self,choice="Field"):
		if choice == "Field":
			self.setCubicField()
		if not(self.allRealRoots): #then either 1 real, 2 complex roots or all complex roots
			i = complex(0.,1.)
			x1 = self.A + self.B - self.a/3.
			x2 = -0.5*(self.A+self.B) - self.a/3. - i*0.5*np.sqrt(3.)*(self.A-self.B)
			x3 = -0.5*(self.A+self.B) - self.a/3. + i*0.5*np.sqrt(3.)*(self.A-self.B)
		else: #three real roots
			x1 = -2.*np.sqrt(self.Q)*np.cos(self.T/3.) - self.a/3.
			x2 = -2.*np.sqrt(self.Q)*np.cos((self.T + 2.*np.pi)/3.) - self.a/3.
			x3 = -2.*np.sqrt(self.Q)*np.cos((self.T - 2.*np.pi)/3.) - self.a/3.
		roots = []; errors = []
		root1 = x1; roots.append(root1); errors.append(self.cubicFunc(root1))
		root2 = x2; roots.append(root2); errors.append(self.cubicFunc(root2))
		root3 = x3; roots.append(root3); errors.append(self.cubicFunc(root3))
		return roots,errors
