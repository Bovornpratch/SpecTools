import os
import numpy as np
import matplotlib.pyplot as plt

def PlotSpectra(ddict, fontsize=15, labelsize=12, 
                plot_smoothed=True, plot_noise=True, qval=[0.1, 99.9], lfac=1, ufac=5, 
                savefig=False, plotfile='./spec.pdf', showplot=True):

    # unpack and maks
    name=ddict['name']
    z=np.round(ddict['redshift'],3)
    
    sdict=ddict['spec_data']
    spec_mag=np.round(sdict['spec_abmag'],2)
    spec_sn=np.round(sdict['sn_mean'],2)
    stab=sdict['spectra_table']
    wave, flux, func=stab['wave'], stab['flux'], stab['func']

    med, pval=np.median(flux), np.nanpercentile(flux,qval)
    p_llim, p_ulim= med-pval[0], pval[1]-med
    
    
    # try plotting
    fig=plt.figure(figsize=(16,4), dpi=100)
    ax1=fig.add_subplot(111)
    ax1.set_title('{}  z={:.3f}  $mag_{{Spec}}$={:.2f}  $S/N_{{Mean}}$={:.2f}'.format(name, z, spec_mag, spec_sn), fontsize=15)

    ax1.step(stab['wave'], stab['flux'], where='mid', color='k', linewidth=1, label='Flux')
    if plot_smoothed:
        ax1.step(stab['wave'], stab['smoothed'], where='mid', color='cyan', linewidth=1, label='Smoothed')
    if plot_noise:
        ax1.step(stab['wave'], stab['noise'], where='mid', color='gray', linewidth=1, label='Noise')

    ax1.legend(fontsize=15)
    ax1.set_ylim(med-lfac*p_llim)
        
    ax1.minorticks_on()
    ax1.tick_params(labelsize=labelsize)
    ax1.set_xlabel('Wavelength ($\AA$)', fontsize=fontsize)
    ax1.set_ylabel('Flux ($10^{-17}$ $\mathrm{erg/s/cm^{-2}/\AA}$)', fontsize=fontsize)

    fig.tight_layout()

    if savefig:
        odir=os.path.dirname(plotfile)
        os.makedirs(odir, exist_ok=True)
        fig.savefig(plotfile, bbox_inches='tight')

    
    if showplot:
        plt.show()
    else:
        plt.close()

    
    