"""Reajusta las bandas originales con min(a,c) como único predictor."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def main():
    root=Path('figuras/umbrales_3d')
    data=pd.read_csv(root/'separacion_umbral_inferior/interior.csv')
    pairs=pd.read_csv(root/'separacion_umbral_inferior/clasificacion_pareada.csv')
    keys=pairs.loc[pairs.interior_en_ambas,['reference_rule','L','r']]
    data=data.merge(keys,on=['reference_rule','L','r'],validate='many_to_one')
    out=root/'proyeccion_min_log_izquierdo/solo_min_a_c'
    (out/'separados').mkdir(parents=True,exist_ok=True)
    if data.duplicated(['reference_rule','L','r','condicion']).any():
        raise ValueError('Observaciones duplicadas')
    if not data.umbral_izquierdo.gt(.01).all():
        raise ValueError('La muestra debe conservar los umbrales interiores originales')
    fits=[]; predictions=[]
    for (L,r,condition),g in data.groupby(['L','r','condicion']):
        x=g.min_a_c.to_numpy(dtype=float)
        y=np.log10(g.umbral_izquierdo.to_numpy(dtype=float))
        X=np.column_stack([np.ones(len(x)),x])
        beta,_,rank,_=np.linalg.lstsq(X,y,rcond=None)
        if rank!=2: raise ValueError('Predictor constante')
        # Verificación independiente con las ecuaciones de regresión simple.
        slope=np.sum((x-x.mean())*(y-y.mean()))/np.sum((x-x.mean())**2)
        if not np.allclose(beta,[y.mean()-slope*x.mean(),slope],atol=1e-12):
            raise ValueError('Verificación del ajuste fallida')
        residual=y-X@beta
        sse=float(residual@residual); sst=float(np.sum((y-y.mean())**2))
        fits.append(dict(L=L,r=r,condicion=condition,n_reglas=len(g),intercepto=beta[0],
                         pendiente=beta[1],r2=1-sse/sst,rmse_ajuste=np.sqrt(sse/len(g)),
                         min_x=x.min(),max_x=x.max()))
        xx=np.linspace(x.min(),x.max(),301)
        predictions.append(pd.DataFrame(dict(L=L,r=r,condicion=condition,min_a_c=xx,
                                             log10_umbral_ajustado=beta[0]+beta[1]*xx)))
    fits=pd.DataFrame(fits); pred=pd.concat(predictions,ignore_index=True)
    if len(fits)!=42: raise ValueError('Se esperaban 42 ajustes')
    # Igual muestra de reglas entre condiciones, en cada combinación L/r.
    for _,g in data.groupby(['L','r']):
        sets=[set(q.reference_rule) for _,q in g.groupby('condicion')]
        if len(sets)!=2 or sets[0]!=sets[1]: raise ValueError('Muestras no pareadas')
    sizes=sorted(data.L.unique())
    colors=dict(zip(sizes,plt.cm.viridis(np.linspace(.05,.9,len(sizes)))))
    styles=dict(zip(sizes,['-','--','-.',':','-','--','-.']))
    low,high=pred.log10_umbral_ajustado.min(),pred.log10_umbral_ajustado.max()
    pad=(high-low)*.07
    xmin,xmax=pred.min_a_c.min(),pred.min_a_c.max()
    conditions=[('sin_fragmentacion','Sin fragmentación'),('con_fragmentacion','Con fragmentación')]
    def draw(ax,condition,r):
        sub=pred[pred.condicion.eq(condition)&pred.r.eq(r)]
        for L,g in sub.groupby('L'):
            ax.plot(g.min_a_c,g.log10_umbral_ajustado,color=colors[L],ls=styles[L],lw=2.3,label=f'L = {L}')
        ax.set(xlim=(xmin-.15,xmax+.15),ylim=(low-pad,high+pad))
        ax.set_xticks(np.arange(np.ceil(xmin),np.floor(xmax)+1))
        ax.grid(alpha=.2)
    with plt.rc_context({'font.size':12,'axes.titlesize':14,'axes.labelsize':14,'pdf.fonttype':42}):
        fig,axes=plt.subplots(2,3,figsize=(14,8),sharex=True,sharey=True)
        for row,(cond,title) in enumerate(conditions):
            for col,r in enumerate([1,2,3]):
                ax=axes[row,col]; draw(ax,cond,r)
                ax.set_title(f'{title} · radio {r}')
                if row==1: ax.set_xlabel('min(a,c)')
                if col==0: ax.set_ylabel(r'$\log_{10}(u_{\mathrm{izq}})$ ajustado')
        fig.suptitle(r'Modelo univariado: $\log_{10}(u_{\mathrm{izq}})=\beta_0+\beta_1\min(a,c)$',fontsize=18,y=.98)
        handles=[Line2D([],[],color=colors[L],ls=styles[L],lw=2.3,label=f'L = {L}') for L in sizes]
        fig.legend(handles=handles,loc='lower center',ncol=7,bbox_to_anchor=(.5,.025),frameon=False)
        fig.text(.5,.012,'Mismas reglas que las bandas originales · Dominio observado · Rectas ajustadas, sin bandas de incertidumbre',ha='center',fontsize=10)
        fig.tight_layout(rect=(0,.09,1,.94))
        for ext in ['pdf','png']: fig.savefig(out/f'bandas.{ext}',dpi=220)
        plt.close(fig)
    with plt.rc_context({'font.size':17,'axes.labelsize':20,'axes.titlesize':21,
                         'xtick.labelsize':16,'ytick.labelsize':16,'pdf.fonttype':42}):
        for cond,title in conditions:
            for r in [1,2,3]:
                fig,ax=plt.subplots(figsize=(8,7),layout='constrained')
                draw(ax,cond,r)
                ax.set(xlabel='min(a,c)',ylabel=r'$\log_{10}(u_{\mathrm{izq}})$',
                       title=f'Radio {r} · {title.lower()}')
                ax.legend(loc='best',fontsize=13,ncol=2,framealpha=.95)
                for ext in ['pdf','png']:
                    fig.savefig(out/'separados'/f'bandas_{cond}_r{r}.{ext}',dpi=220)
                plt.close(fig)
    fits.to_csv(out/'parametros.csv',index=False)
    pred.to_csv(out/'bandas.csv',index=False)
    data.to_csv(out/'datos_utilizados.csv',index=False)
    order=[(cond,r) for cond,_ in conditions for r in [1,2,3]]
    wide=fits.pivot(index='L',columns=['condicion','r'],values='pendiente').reindex(columns=pd.MultiIndex.from_tuples(order))
    wide.columns=[f'{c}_r{r}' for c,r in order]
    wide.to_csv(out/'pendientes.csv')
    headings=['L','Sin frag. r=1','Sin frag. r=2','Sin frag. r=3','Con frag. r=1','Con frag. r=2','Con frag. r=3']
    md=['# Pendientes del modelo con min(a,c)', '',
        'Modelo: log10(u_izq) = beta0 + beta1 min(a,c), con intercepto y reajustado por L/r/condición.', '',
        '| '+' | '.join(headings)+' |','| '+' | '.join(['---']*7)+' |']
    tex=[r'\begin{tabular}{rrrrrrr}',r'\hline',
         r' & \multicolumn{3}{c}{Sin fragmentación} & \multicolumn{3}{c}{Con fragmentación} \\',
         r'$L$ & $r=1$ & $r=2$ & $r=3$ & $r=1$ & $r=2$ & $r=3$ \\',r'\hline']
    for L,values in wide.iterrows():
        row=[str(L),*[f'{v:.6f}' for v in values]]
        md.append('| '+' | '.join(row)+' |')
        tex.append(' & '.join(row)+r' \\')
    tex += [r'\hline',r'\end{tabular}']
    (out/'pendientes.md').write_text('\n'.join(md)+'\n')
    (out/'pendientes.tex').write_text('\n'.join(tex)+'\n')
    notes=dict(modelo='log10(u_izq)=beta0+beta1*min(a,c); OLS con intercepto.',
        seleccion='Misma muestra pareada de las bandas originales: umbral izquierdo >0.01 en ambas condiciones; puede variar entre L/r.',
        bandas='La banda geométrica original por variación de max(b,d) colapsa a una recta al retirar ese predictor. No se añadieron intervalos de confianza.',
        interpretacion='La pendiente es el cambio ajustado en log10(u_izq) por unidad de min(a,c); en escala original el factor es 10**pendiente.',
        dominio='Predicción limitada al rango de min(a,c) observado para cada ajuste.',
        validacion='42 ajustes; muestras pareadas; coeficientes verificados mediante la fórmula cerrada de regresión simple.',
        fuentes=['figuras/umbrales_3d/separacion_umbral_inferior/interior.csv','figuras/umbrales_3d/separacion_umbral_inferior/clasificacion_pareada.csv'])
    (out/'metodologia.json').write_text(json.dumps(notes,ensure_ascii=False,indent=2)+'\n')
    print(wide.round(6).to_string());print(out)


if __name__=='__main__':
    main()
