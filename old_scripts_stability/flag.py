import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as colors

#plt.switch_backend('Qtagg')


def create_colorbar(ax,norm,where='top',cax=None,cmap='viridis',**kargs):
    import matplotlib
    import matplotlib.cm
    from mpl_toolkits.axes_grid1 import make_axes_locatable


    labelsize = kargs.pop('labelsize',14)
    labelsize = kargs.pop('fontsize',14)

    if cax is None:
        divider = make_axes_locatable(ax)
        cax = divider.append_axes(where,size='3%',pad=.05)

    cmap = matplotlib.cm.get_cmap(cmap)
    cb = matplotlib.colorbar.ColorbarBase(ax=cax,cmap=cmap,norm=norm,orientation='horizontal',**kargs)
    cb.ax.xaxis.set_ticks_position(where)
    cb.ax.xaxis.set_label_position(where)
    cb.ax.tick_params(labelsize=labelsize)

    return cb
def read_gnuplot_file(fname):
	variables = []
	data = []
	dat=[]
	with open(fname,'r') as f:
		count = 0
		for line in f.readlines():
			if len(line.strip()) > 0:
				if line.strip()[0] == '#':
					if count == 0:
						time = float(line.strip().split('=')[1])
						count += 1
					else:
						variables.append(line.strip()[1:].strip())
						data.append(np.array(dat))
						dat = []
				else:
					if (len(line.strip()) > 0):
						dat.append([float(_) for  _ in line.strip().split()])
		data.append(np.array(dat))
	return time,variables,data

def read_ultra_file(fname):
	variables = []
	data = []
	dat=[]
	with open(fname,'r') as f:
		count = 0
		for line in f.readlines():
			if len(line.strip()) > 0:
				if line.strip()[0] == '#':
					variables.append(line.strip()[1:].strip())
					data.append(np.array(dat))
					dat = []
				else:
					if (len(line.strip()) > 0):
						dat.append([float(_) for  _ in line.strip().split()])
		data.append(np.array(dat))
	return variables,data
class Gnuplot:
	def __init__(self,n,base,procs=1):
		fname = '{}.{:05d}.{:05d}'.format(base,n,0)
		self.variables = []
		with open(fname,'r') as f:
			count = 0
			for line in f.readlines():
				print(line)
				if len(line.strip()) > 0:
					if line.strip()[0] == '#':
						if count == 0:
							self.time = float(line.strip().split('=')[1])
						else:
							print(line.strip()[1].strip())
							self.variables.append(line.strip()[1].strip())
						count += 1
		
		self.nv = len(self.variables)
		count=0
		for p in range(procs):
			fname = '{}.{:05d}.{:05d}'.format(base,n,p)
			dat  = np.loadtxt(fname)
			nd = dat.shape[0]
			dat = dat.reshape(self.nv,nd//self.nv,2)
			if count == 0:
				self.data = dat.copy()
			else:
				self.data = np.vstack((self.data,dat))
		for i in range(self.nv):
			setattr(self,self.variables[i], self.data[i,:,:])

	def plot(self,q,ax=None,**kargs):
		q = getattr(self,q)
		if ax is None:
			fig,ax=plt.subplots(figsize=(8,6))
		fig = ax.get_figure()
		ax.plot(q[:,0],q[:,1],**kargs)
		ax.tick_params(labelsize=16)
		ax.minorticks_on()
		fig.tight_layout()
		return fig,ax
			
class Ultra:
	def __init__(self,n,base,procs=1,suff=''):
		if n is None:
			fname = '{}.ult{}'.format(base,suff)
		else:
			fname = '{}.ult.{:05d}{}'.format(base,n,suff)
		self.variables = []
		with open(fname,'r') as f:
			count = 0
			for line in f.readlines():
				if len(line.strip()) > 0:
					if line.strip()[0] == '#':
						vname = line.strip()[1:].strip()
						vname = '_'.join( vname.split())
						self.variables.append(vname)
						count += 1
		
		self.nv = len(self.variables)
		count=0
		for p in range(procs):
			if n is None:
				fname = '{}.ult{}'.format(base,suff)
			else:
				fname = '{}.ult.{:05d}{}'.format(base,n,suff)
			dat  = np.loadtxt(fname)
			nd = dat.shape[0]
			dat = dat.reshape(self.nv,nd//self.nv,2)
			if count == 0:
				self.data = dat.copy()
			else:
				self.data = np.vstack((self.data,dat))
		self.map = {}
		for i in range(self.nv):
			self.map[self.variables[i]] = i

	def plot(self,q,ax=None,**kargs):
		q = self.data[ self.map[q],:].copy()
		if ax is None:
			fig,ax=plt.subplots(figsize=(8,6))
		fig = ax.get_figure()
		ax.plot(q[:,0],q[:,1],**kargs)
		ax.tick_params(labelsize=16)
		ax.minorticks_on()
		fig.tight_layout()
		return fig,ax

class VarDump:
	def __init__(self,n,base,var,procs=1, index=0, proc=None):
		self.q = []
		self.x=[]
		self.y=[]
		self.z=[]
		self.xm=[]
		self.ym=[]
		self.zm=[]
		for p in range(procs):
			fname = '{}_VarDump.{:05d}.{:05d}.{}'.format(base,p if proc is None else proc,n,var)
			dat  = np.loadtxt(fname)
			nd = dat.shape[1]	
		
			if nd == 3 or nd == 5:
				self.x.append(dat[:,1])
				self.q.append(dat[:,2])
			else:
				x = dat[:,1]
				y = dat[:,2]
				z = dat[:,3]
				xc = np.unique(x)
				yc = np.unique(y)
				zc = np.unique(z)
				xm = (xc[1:] + xc[:-1])*.5
				ym = (yc[1:] + yc[:-1])*.5
				zm = (zc[1:] + zc[:-1])*.5
				xm = np.hstack((xc[0] - (xc[1]-xc[0]), xm, xc[-1] + (xc[-1]-xc[-2])))
				ym = np.hstack((yc[0] - (yc[1]-yc[0]), ym, yc[-1] + (yc[-1]-yc[-2])))
				zm = np.hstack((zc[0] - (zc[1]-zc[0]), zm, zc[-1] + (zc[-1]-zc[-2])))
				nx = len(xc)
				ny = len(yc)
				nz = len(zc)
				self.x.append(xc)
				self.y.append(yc)
				self.z.append(zc)
				self.xm.append(xm)
				self.ym.append(ym)
				self.zm.append(zm)
				self.q.append(dat[:,4+index].reshape(nz,ny,nx))

		if nd == 1:
			self.x = np.hstack(self.x)
			self.q = np.hstack(self.q)
		else:
			self.x = np.array(self.x)
			self.y = np.array(self.y)
			self.z = np.array(self.z)
			self.xm = np.array(self.xm)
			self.ym = np.array(self.ym)
			self.zm = np.array(self.zm)
			self.q = np.array(self.q)

 
	def plot(self,ax=None,**kargs):
		if ax is None:
			fig,ax=plt.subplots(figsize=(8,6))
		fig = ax.get_figure()
		ax.plot(self.x,self.q,**kargs)
		return fig,ax

	def pcolormesh(self,vmin=None,vmax=None,log=False,cmap='viridis',**kargs):
		import matplotlib.colors as colors
		fig,ax=plt.subplots(figsize=(8,6))
		if vmin == None:
			vmin = self.q.min()
		if vmax == None:
			vmax = self.q.max()
		if log:
			norm = colors.LogNorm(vmin=vmin,vmax=vmax)
		else:
			norm = colors.Normalize(vmin=vmin,vmax=vmax)
		for x,y,q in zip(self.xm,self.ym,self.q):
			ax.pcolormesh(x,y,q,norm=norm,cmap=cmap,**kargs)
		create_colorbar(ax,norm,cmap=cmap)

		return fig,ax
