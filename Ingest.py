import os
import numpy as np
import pickle as pkl
import matplotlib.pyplot as  plt
import astropy.units as u
from astropy.table import Table, join
from astropy.utils.exceptions import AstropyWarning
from astropy.convolution import convolve, Gaussian1DKernel, Box1DKernel
from scipy.stats import sigmaclip
from dust_extinction.parameter_averages import G23

import warnings

from .plots.SpecPlots import PlotSpectra

class IngestSpecPhot:
    def __init__(self, name, redshift, ebv=0, Rv=3.1,
                 spec_tab=None, spec_wavecol='wave', spec_fvalcol = 'fval', spec_funccol='func', 
                 spec_functype='ivar', spec_skycol=None, spec_maskcol=None,
                 spec_fluxscale=1, spec_wmin=3500, spec_wmax=11000,
                 spec_smooth_func='gauss', spec_smooth_width=5, spec_linemask=None,
                 spec_sn_center=[4800, 7000, 9000], spec_sn_width=1000,
                 phot_tab=None, phot_bandcol='band', phot_wavecol='wave', 
                 phot_magcol = 'mag_val', phot_unccol='mag_unc', ):

        # spec meta data
        self.name = name
        self.redshift=redshift
        self.ebv=ebv
        self.Rv=Rv

        # spec stuff
        self.spec_tab=spec_tab
        self.spec_wavecol= spec_wavecol
        self.spec_fvalcol= spec_fvalcol
        self.spec_funccol= spec_funccol
        self.spec_functype= spec_functype

        self.spec_skycol= spec_skycol
        self.spec_maskcol= spec_maskcol

        # spec processing parameters
        self.spec_fluxscale=spec_fluxscale
        self.spec_wmin=spec_wmin
        self.spec_wmax=spec_wmax

        self.spec_smooth_func=spec_smooth_func
        self.spec_smooth_width=spec_smooth_width

        self.spec_sn_center=spec_sn_center
        self.spec_sn_width=spec_sn_width

        # photometry stuff
        self.phot_tab=phot_tab
        self.phot_bandcol=phot_bandcol
        self.phot_wavecol=phot_wavecol
        self.phot_magcol=phot_magcol
        self.phot_unccol=phot_unccol
        

        # processing
        if self.spec_tab is None:
            self.spec_dict={}
        else:
            self.spec_dict=self._IngestSpec()

        if self.phot_tab is None:
            self.phot_dict={}
        else:
            self.phot_dict=self._IngestPhoto()


        self.datadict={'name': self.name,
                       'redshift': self.redshift,
                       'ebv':self.ebv, 'Rv': self.Rv,
                       'phot_data': self.phot_dict,
                       'spec_data': self.spec_dict}

    def _get_extmod(self):
        # Get extinction, for now stick to Gordon+23
        extmod = G23(Rv=self.Rv)
        return extmod

    def _IngestPhoto(self):

        extmod=self._get_extmod()
        
        t_ptab=Table()        
        t_ptab['band']=self.phot_tab[self.phot_bandcol]
        t_ptab['wave']=self.phot_tab[self.phot_wavecol]
        t_ptab['mag_val']=self.phot_tab[self.phot_magcol]
        t_ptab['mag_unc']=self.phot_tab[self.phot_unccol]
        t_ptab['ALambda']=extmod(t_ptab['wave']*u.AA)*self.ebv*self.Rv
        
        
        outdict= {'phot_table': t_ptab}
    
        return outdict


    def _InitSpecTab(self):
        extmod=self._get_extmod()

        t_stab=Table()
        t_stab['wave']=self.spec_tab[self.spec_wavecol]
        t_stab['flux']=self.spec_tab[self.spec_fvalcol]*self.spec_fluxscale

        iunc=self.spec_tab[self.spec_funccol]
        if self.spec_functype=='unc':
            t_stab['func']=iunc*self.spec_fluxscale            
        elif self.spec_functype=='ivar':
            t_stab['func']=self.spec_fluxscale/np.sqrt(iunc)
        elif self.spec_functype=='var':
            t_stab['func']=self.spec_fluxscale*np.sqrt(iunc)
        else:
            raise AssertionError('Unknown Spectral Uncertainty type')
            
        # init masking
        if self.spec_maskcol is None:
            t_stab['mask']=np.zeros(len(t_stab), dtype=int)
        else:
            t_stab['mask']=t_stab[self.spec_maskcol]

        t_stab['mask'][t_stab['func'] < 0 ]=1    
        t_stab['mask'][np.isnan(t_stab['func'])==True]=1    
        t_stab['mask'][np.isinf(t_stab['func'])==True]=1    
        t_stab['extcorr']=1/extmod.extinguish(t_stab['wave']*u.AA, Ebv=self.ebv)

    
        return t_stab

    def _trim_spectra(self, itab):

        wmin=-np.inf if self.spec_wmin is None else self.spec_wmin
        wmax=np.inf if self.spec_wmax is None else self.spec_wmax
        
        otab=itab[(itab['wave']>wmin) & 
                  (itab['wave']<wmax)]

        return otab

    def _create_smooth_specta(self,itab):
        
        if self.spec_smooth_func=='gauss':
            sfunc=Gaussian1DKernel(self.spec_smooth_width)
        elif self.spec_smooth_func=='box':
            sfunc=Box1DKernel(self.spec_smooth_width)
        else:
            raise AssertionError('Unknown smoothing function')
            
        smoothed=convolve(itab['flux'], sfunc)
        return smoothed

    def _calc_sn(self, itab):
        window=self.spec_sn_width/2
        if isinstance(self.spec_sn_center, list):
            wcen_list=self.spec_sn_center
        else:
            wcen_list=list(self.spec_sn_center)

        sig_list, rms_list=[],[]
        for wcen in wcen_list:
            wslice=(itab['wave'] > wcen-window) & (itab['wave'] < wcen+window)
            farr=itab['flux'][wslice]
            narr=itab['noise'][wslice]

            # need to do sigma clip
            sig=np.median(farr)
            rms=np.sqrt(np.nanmedian(narr*narr))
            sig_list.append(sig)
            rms_list.append(rms)

        sig_list=np.array(sig_list)
        rms_list=np.array(rms_list)
        sn_list=sig_list/rms_list
            
        return sig_list,rms_list,sn_list


    def _calc_specmag(self, itab):

        flux=np.median(itab['flux'])
        wave=np.median(itab['wave'])


        # always adopt ab mag
        fnu_jy=(flux*wave*1e-17)*(wave*1e-10)/3e8/1e-23

        
        mag=-2.5*np.log10(fnu_jy/3631)
        
        return mag
            
    def _IngestSpec(self):
        # init table
        t_stab=self._InitSpecTab()
        # smoothed spectra
        t_stab['smoothed']=self._create_smooth_specta(t_stab)
        t_stab['noise']=t_stab['flux']-t_stab['smoothed']
        
        # trim spectra
        t_stab=self._trim_spectra(t_stab)

        # calculate signal to noise
        sn_set=self._calc_sn(t_stab)
        sn_mean=np.sqrt(np.mean(sn_set[2]**2))

        # spec_mag mean 
        spec_mag=self._calc_specmag(t_stab)

        outdict={'spectra_table': t_stab,
                 'spec_abmag': spec_mag,
                 'sn_mean': sn_mean,  
                 'sn_dict' : {'wave': self.spec_sn_center,
                              'width': [self.spec_sn_width for i in self.spec_sn_center],
                              'signal':sn_set[0],
                              'rms':sn_set[1],
                              'sn':sn_set[2] }}

        return  outdict


    def export_pkl(self, outpkl):
        dirname=os.path.dirname(outpkl)
        os.makedirs(dirname, exist_ok=True)
        with open(outpkl, "wb") as f:
            pkl.dump(self.datadict, f)

    def plot_spectra(self, fontsize=15, labelsize=12, plot_noise=True, plot_smoothed=True, 
                     savefig=True, plotfile='./spec.pdf', showplot=True):
        fig=PlotSpectra(self.datadict, 
                        plot_noise=plot_noise, 
                        plot_smoothed=plot_smoothed, 
                        savefig=savefig, plotfile=plotfile, showplot=showplot)
        
        

        