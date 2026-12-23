"""Efecto empírico pareado de fragmentación sobre el umbral izquierdo."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    out=Path('efecto_fragmentacion_umbral_izquierdo')
    out.mkdir(exist_ok=True)
    source='umbrales_persistencia_positiva/por_regla_L_radio_condicion.csv'
    raw=pd.read_csv(source)
    df=raw.pivot(index=['reference_rule','L','r'],columns='condicion',values='umbral_izquierdo').reset_index()
    df.columns.name=None
    assert len(df)==1620*7*3
    states=['interior','limite_001','sin_umbral']
    for condition in ['sin_fragmentacion','con_fragmentacion']:
        u=df[condition]
        df['estado_'+condition]=np.select([u.isna(),np.isclose(u,.01)],['sin_umbral','limite_001'],default='interior')
    df['transicion']=df.estado_sin_fragmentacion+' -> '+df.estado_con_fragmentacion
    df['interior_en_ambas']=df.estado_sin_fragmentacion.eq('interior')&df.estado_con_fragmentacion.eq('interior')
    df['delta_observado']=df.con_fragmentacion-df.sin_fragmentacion
    steps=df.delta_observado/.02
    assert np.allclose(steps.dropna(),np.round(steps.dropna()))
    df['delta_pasos_observado']=steps.round().astype('Int64')
    df['delta_interior']=df.delta_observado.where(df.interior_en_ambas)
    df['delta_pasos_interior']=df.delta_pasos_observado.where(df.interior_en_ambas)
    df.to_csv(out/'por_regla_L_radio.csv',index=False)
    summaries=[]
    transition_rows=[]
    distributions=[]
    for (L,r),part in df.groupby(['L','r']):
        p=part[part.interior_en_ambas]
        k=p.delta_pasos_interior.astype(int)
        n=len(p)
        row=dict(L=L,r=r,total_reglas=len(part),n_interiores=n,
                 aumenta=int((k>0).sum()),disminuye=int((k<0).sum()),igual=int((k==0).sum()),
                 delta_media=float(k.mean()*.02),delta_mediana=float(k.median()*.02),
                 delta_absoluta_media=float(k.abs().mean()*.02))
        for direction in ['aumenta','disminuye','igual']:
            row['porcentaje_'+direction]=100*row[direction]/n if n else np.nan
        assert row['aumenta']+row['disminuye']+row['igual']==n
        summaries.append(row)
        for a in states:
            for b in states:
                count=int(((part.estado_sin_fragmentacion==a)&(part.estado_con_fragmentacion==b)).sum())
                transition_rows.append(dict(L=L,r=r,estado_sin=a,estado_con=b,n_reglas=count,porcentaje_total=100*count/len(part)))
        for step in range(-49,50):
            distributions.append(dict(L=L,r=r,delta_pasos=step,delta_rho=step*.02,n_reglas=int((k==step).sum()),
                                      porcentaje_interiores=100*int((k==step).sum())/n if n else np.nan))
    summary=pd.DataFrame(summaries)
    transitions=pd.DataFrame(transition_rows)
    assert transitions.groupby(['L','r']).n_reglas.sum().eq(1620).all()
    dist=pd.DataFrame(distributions)
    summary.to_csv(out/'resumen_por_L_radio.csv',index=False)
    transitions.to_csv(out/'transiciones_limites_y_ausencias.csv',index=False)
    dist.to_csv(out/'distribucion_pasos.csv',index=False)
    with plt.rc_context({'font.size':12,'axes.labelsize':13,'axes.titlesize':15,'pdf.fonttype':42}):
        fig,axes=plt.subplots(2,3,figsize=(16,10),sharex='col',sharey='row')
        for col,r in enumerate([1,2,3]):
            s=summary[summary.r.eq(r)].sort_values('L')
            x=np.arange(len(s))
            bottom=np.zeros(len(s))
            for label,color in [('disminuye','#2166ac'),('igual','#cccccc'),('aumenta','#b2182b')]:
                v=s['porcentaje_'+label].to_numpy()
                axes[0,col].bar(x,v,bottom=bottom,color=color,label=label.capitalize())
                bottom+=v
            axes[0,col].set_title(f'Radio {r}')
            axes[0,col].set_ylim(0,109)
            for i,n in enumerate(s.n_interiores):
                axes[0,col].text(i,102,f'n={n}',ha='center',fontsize=9)
            axes[1,col].plot(x,s.delta_media,'o-',label='Media de Δ',color='#b2182b')
            axes[1,col].plot(x,s.delta_mediana,'s--',label='Mediana de Δ',color='#444444')
            axes[1,col].plot(x,s.delta_absoluta_media,'^-',label='Media de |Δ|',color='#009E73')
            axes[1,col].axhline(0,color='black',lw=.8)
            axes[1,col].set_xticks(x,s.L)
            axes[1,col].set_xlabel('L')
            axes[1,col].grid(alpha=.2)
        axes[0,0].set_ylabel('Porcentaje de reglas interiores en ambas condiciones')
        axes[1,0].set_ylabel('Cambio de densidad inicial')
        axes[0,1].legend(loc='lower center',ncol=3,fontsize=10)
        axes[1,1].legend(fontsize=10)
        fig.suptitle('Efecto de fragmentación sobre el umbral izquierdo\nΔ = umbral con fragmentación − umbral sin fragmentación',fontsize=19)
        fig.tight_layout(rect=(0,.03,1,.93))
        for ext in ['png','pdf']:
            fig.savefig(out/f'efecto_por_L_radio.{ext}',dpi=200)
        plt.close(fig)
        fig,axes=plt.subplots(1,3,figsize=(16,5.5),sharey=True,layout='constrained')
        for ax,r in zip(axes,[1,2,3]):
            sub=transitions[transitions.r.eq(r)].groupby(['estado_sin','estado_con']).n_reglas.sum().unstack().reindex(index=states,columns=states)
            ax.imshow(sub,cmap='Blues')
            for i in range(3):
                for j in range(3):
                    value=int(sub.iloc[i,j]);ax.text(j,i,str(value),ha='center',va='center',color='white' if value>sub.to_numpy().max()*.55 else 'black')
            labels=['Interior','Límite 0,01','Sin umbral']
            ax.set_xticks(range(3),labels,rotation=20)
            ax.set_yticks(range(3),labels)
            ax.set_xlabel('Con fragmentación');ax.set_title(f'Radio {r}')
        axes[0].set_ylabel('Sin fragmentación')
        fig.suptitle('Transiciones de estado · Suma de los siete L\nCada casilla cuenta pares regla–L, no reglas únicas',fontsize=17)
        for ext in ['png','pdf']:
            fig.savefig(out/f'transiciones_estados.{ext}',dpi=200)
        plt.close(fig)
    notes=dict(definicion='Primera densidad ensayada con al menos una réplica persistente; no la densidad anterior con P=0.',
        delta='Con fragmentación menos sin fragmentación, para la misma regla/L/r; paso rho=0.02.',
        muestra_principal='Umbral izquierdo >0.01 en ambas condiciones. Porcentajes de aumento/disminución/igualdad relativos a esta muestra.',
        transiciones='Nueve estados de transición, incluyen límites y ausencias; suman 1620 por L/r. Ausencia no equivale a umbral 0 ni a 1.',
        datos='delta_observado conserva diferencias numéricas cuando ambos extremos son observables, incluidos límites. delta_interior solo contiene la muestra principal.',
        alcance='Descripción empírica; sin bootstrap, intervalos o pruebas de significancia. No se modela incertidumbre debida a las 50 réplicas. Igual significa mismo valor en la grilla ensayada.',
        limites='Umbral 0.01 no localizado por debajo del rango. Sin umbral: no se observó persistencia en ninguna densidad.',
        conteos='Una regla puede aparecer en varios L y radios; no sumar esos casos como reglas distintas.',fuente=source)
    (out/'metodologia.json').write_text(json.dumps(notes,ensure_ascii=False,indent=2))
    print(summary.to_string(index=False))


if __name__=='__main__':
    main()
