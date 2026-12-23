"""Importancia LOOCV: tres radios superpuestos, datos sin fragmentación."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

P=['min_a_c','max_a_c','min_b_d','max_b_d']
LABELS=['min(a,c)','max(a,c)','min(b,d)','max(b,d)']


def error(g,target,features):
    X=np.column_stack([np.ones(len(g)),g[features].to_numpy()])
    y=np.log10(g[target].to_numpy())
    beta,_,rank,_=np.linalg.lstsq(X,y,rcond=None)
    assert rank==X.shape[1]
    inv=np.linalg.inv(X.T@X)
    h=np.sum((X@inv)*X,axis=1)
    assert np.all(h<1-1e-10)
    e=(y-X@beta)/(1-h)
    direct=np.linalg.lstsq(X[1:],y[1:],rcond=None)[0]
    assert np.isclose(e[0],y[0]-X[0]@direct,atol=1e-9)
    return np.sqrt(np.mean(e**2))


def main():
    data=pd.read_csv('correlacion_umbrales/datos_por_regla.csv')
    for mode in ['min','max']:
        data[f'{mode}_a_c']=getattr(data[['a','c']],mode)(axis=1)
        data[f'{mode}_b_d']=getattr(data[['b','d']],mode)(axis=1)
    out=Path('figuras/importancia_predictiva_tres_radios')
    out.mkdir(exist_ok=True)
    colors=['#0072B2','#D55E00','#009E73','#CC79A7']
    styles={1:('-', 'o'),2:('--','s'),3:(':','^')}
    for side,target in [('izquierdo','umbral_izquierdo'),('derecho','umbral_derecho')]:
        wide=data.pivot(index=['reference_rule','L','r'],columns='condicion',values=target)
        eligible=wide.notna().all(axis=1)&((wide>.01).all(axis=1) if side=='izquierdo' else (wide<.99).all(axis=1))
        keys=wide[eligible].reset_index()[['reference_rule','L','r']]
        selected=data[data.condicion.eq('sin_fragmentacion')].merge(keys,on=['reference_rule','L','r'],validate='one_to_one')
        rows=[]
        for (L,r),g in selected.groupby(['L','r']):
            full=error(g,target,P)
            for predictor,label in zip(P,LABELS):
                reduced=error(g,target,[v for v in P if v!=predictor])
                single=error(g,target,[predictor])
                rows.append(dict(L=L,r=r,predictor=label,n=len(g),rmse_completo=full,
                                 rmse_sin_variable=reduced,delta_rmse=reduced-full,rmse_solo_variable=single))
        values=pd.DataFrame(rows)
        assert len(values)==84
        values.to_csv(out/f'importancia_{side}_datos.csv',index=False)
        with plt.rc_context({'font.size':15,'axes.labelsize':18,'axes.titlesize':20,'axes.titlepad':14,'axes.labelpad':10,'xtick.labelsize':15,'ytick.labelsize':15,'pdf.fonttype':42}):
            fig,axes=plt.subplots(2,1,figsize=(11,12))
            for label,color in zip(LABELS,colors):
                for r,(style,marker) in styles.items():
                    part=values[values.predictor.eq(label)&values.r.eq(r)].sort_values('L')
                    for ax,metric in zip(axes,['delta_rmse','rmse_solo_variable']):
                        ax.plot(part.L,part[metric],color=color,ls=style,marker=marker,lw=2.4,markersize=6)
            axes[0].axhline(0,color='black',ls='--',lw=.8)
            axes[0].set(title='Aporte adicional',ylabel='Δ RMSE al quitar la variable')
            axes[1].set(title='Predicción con una variable',ylabel='RMSE LOOCV')
            for ax in axes:
                ax.set_xlabel('L');ax.set_xticks(sorted(values.L.unique()));ax.grid(alpha=.2)
            fig.suptitle(f'Importancia predictiva · Umbral {side}',fontsize=24,fontweight='semibold',y=.975)
            handles=[Line2D([0],[0],color=c,lw=2.5,label=l) for l,c in zip(LABELS,colors)]
            handles += [Line2D([0],[0],color='#444444',ls=s,marker=m,lw=2,label=f'Radio {r}') for r,(s,m) in styles.items()]
            fig.legend(handles=handles[:4],loc='lower center',ncol=4,fontsize=15,bbox_to_anchor=(.5,.055),frameon=False,handlelength=2.5,columnspacing=1.5)
            fig.legend(handles=handles[4:],loc='lower center',ncol=3,fontsize=15,bbox_to_anchor=(.5,.018),frameon=False,handlelength=3,columnspacing=2)
            fig.subplots_adjust(left=.15,right=.97,bottom=.17,top=.90,hspace=.38)
            for ext in ['png','pdf']:
                fig.savefig(out/f'importancia_{side}.{ext}',dpi=220)
            plt.close(fig)
    (out/'metodologia.json').write_text(json.dumps(dict(
        condicion='Solo sin fragmentación.',
        seleccion='Por L/r, reglas con umbral interior en ambas condiciones: izquierdo >0.01; derecho <0.99; excluye ausentes. Misma selección que los análisis previos.',
        respuesta='log10 del umbral observado; primera/última densidad con persistencia positiva.',
        metodo='OLS y LOOCV analítico, modelo completo, cuatro modelos quitando una variable y cuatro modelos univariados.',
        graficos='Colores por predictor y estilos/marcadores por radio. Arriba: mayor delta RMSE implica mayor aporte adicional. Abajo: menor RMSE implica mejor predicción individual.',
        verificacion='LOOCV comprobado con una exclusión directa por ajuste; sin dependencia de resultados previos.',
        alcance='Descriptivo, sin intervalos ni pruebas de diferencias de error. No implica causalidad.'
    ),ensure_ascii=False,indent=2))
    print(out)


if __name__=='__main__':
    main()
