import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize


def histo_plotter(ax,util, alpha, loc, sq, xleft, xright, ytop, binsize, stack):

    """
    Plot a histogram of utility values. Histogram is colored according to alpha value. Accepts one alpha and one set of utility values.

    :param alpha: defines the alpha-superquantile. Used for coloring the histogram. If alpha = -1, plots the entire distribution
    :param d: design variable. Used in titling the histogram
    :param sq: superquantile
    :param util: utility values. Should be sorted and NON NEGATIVE
    :return: the figure
    """

    
    util = np.sort(util)
    
    title = r'$\xi $= '
    if len(loc) == 1:
        title = title + f"{loc[0]}"
    else:
        title = title + '('
        for i in np.arange(len(loc)-1):  
            title = title + f"{loc[i]},"
        title = title + f"{loc[-1]})"

    if alpha == -1:
        ax.hist(util, bins=np.arange(xleft, xright, binsize), color='#00B2A9', alpha=1,density = True)
        if not stack:
            ax.set_title(title)
        lines = [0,0,0]

    else:
        start = round(len(util)*(1-alpha))
        startval = util[start]
        print("startval: ", startval)
        print("xleft: ", xleft)
        leftbin = np.arange(-startval, -xleft, binsize)
        leftbin = -np.flip(leftbin)
        xleftnew = leftbin[0]
        num_bins = int(np.floor((xright - xleftnew) / binsize))
        #ax.hist(util[start:], bins=np.arange(startval, xright, binsize), color = '#2F65A7', alpha = 1,density= True, label = 'Portion of distribution considered for superquantile')
        #ax.hist(util[:start], leftbin, color='#D86018', alpha=1, density=True, label='Remaining portion of distribution')

        hist, bin_edges = np.histogram(util, num_bins, (xleftnew, num_bins*binsize+xleftnew),density = True)
        #colors = []
        #for bin_edge in bin_edges:
            #if bin_edge >= startval:
                #colors.append('#2F65A7')
            #else:
                #colors.append('#D86018')
        ind = np.where(np.isclose(bin_edges,startval))[0][0]
        bin_edges = bin_edges + binsize/2
        #ax.bar(bin_edges[:-1],hist,width=binsize,color=colors,edgecolor='none')
        l1 = ax.bar(bin_edges[0:ind], hist[0:ind], width=binsize, color='#2F65A7', edgecolor='none',label = r'Left $(1-\alpha)$-tail')
        ax.bar(bin_edges[ind:-1], hist[ind:], width=binsize, color='#D86018', edgecolor='none')#,label='Remaining portion of distribution')

        #redspt1 = util[:start]
        #bluespt1 = util[start:]
        #reds = np.concatenate((redspt1,np.zeros(len(bluespt1))))
        #blues = np.concatenate((bluespt1, np.zeros(len(redspt1))))
        #vals = np.vstack((reds, blues))
        #ax.hist(np.transpose(vals),bins=np.arange(xleft, xright, binsize), color = ['red','blue'], label = ['Remaining portion of distribution','Portion of distribution considered for superquantile'],alpha = 1, density = True, stacked= True)
        if not stack:
            ax.set_title(title)

        l2 = ax.vlines(sq,0,ytop*.95, linestyle = '--', color = '#00B2A9',lw = 2, label = r'$U_{\alpha}$')
        l3 = ax.vlines(np.average(util),0,ytop*.95,color = '#A5A508',lw = 2, label='EIG')
        if not stack: 
            ax.legend()
        lines = [l1,l2,l3]

    ax.set_xlim([xleft,xright])
    ax.set_ylim([0,ytop])
    if not stack: 
        ax.set_ylabel("Density")
        ax.set_xlabel(r'$u(y,\xi)$')
    else: 
        ax.text(4.3,ytop/2,title)
        
    

    return lines, ax