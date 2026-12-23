"""Verificación matemática y de la comparación de umbrales."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import sympy as sp

from allee_sturm import (X, x, aislar_raices, analizar_regla, campo_medio,
                         umbral_inferior, sturm_normalizado, variaciones_signo)
from ca_model import BSRule, mean_field_map
from compare_mean_field_ac import bounds, category, tables, simulations


class SturmTests(unittest.TestCase):
    def test_normalized_sturm_preserves_variations(self):
        for p in [campo_medio(3,3,2,3)-X,
                  sp.Poly(-7*x**7+3*x**4-5*x+sp.Rational(2,7),x)]:
            q=p.sqf_part()
            original=q.sturm()
            normalized=sturm_normalizado(q)
            for t in [sp.S.Zero,sp.Rational(1,5),sp.Rational(1,2),sp.S.One]:
                self.assertEqual(variaciones_signo(original,t),variaciones_signo(normalized,t))

    def test_roots_multiplicity_endpoints(self):
        p = sp.Poly(x*(x-1)*(x-sp.Rational(1,3))**2*(x-sp.Rational(2,3)),x)
        roots = aislar_raices(p,sp.Rational(1,10**14))
        self.assertEqual(len(roots),2)
        for interval,expected in zip(roots,[sp.Rational(1,3),sp.Rational(2,3)]):
            self.assertLess(interval[0],expected)
            self.assertGreater(interval[1],expected)
            self.assertLessEqual(interval[1]-interval[0],sp.Rational(1,10**14))

    def test_identity_and_tangency(self):
        self.assertEqual(umbral_inferior(X,sp.Rational(1,10**10)),(None,'Identidad'))
        p = X-sp.Poly(x*(x-sp.Rational(1,2))**2,x)
        self.assertEqual(umbral_inferior(p,sp.Rational(1,10**10)),(None,'Contacto tangencial'))

    def test_life_thresholds(self):
        result = analizar_regla(3,3,2,3)
        a=float(result['umbral_inferior']); u=float(result['umbral_superior'])
        f=campo_medio(3,3,2,3)
        self.assertAlmostEqual(a,.192468887447,places=11)
        self.assertAlmostEqual(u,.564261178731,places=11)
        self.assertAlmostEqual(float(f.eval(a)),a,places=10)
        self.assertAlmostEqual(float(f.eval(u)),a,places=10)
        self.assertTrue(result['J_invariante'])

    def test_polynomial_matches_existing_model(self):
        for a,b,c,d,r in [(3,3,2,3,1),(9,10,6,10,2),(17,19,12,19,3)]:
            f=campo_medio(a,b,c,d,r)
            rule=BSRule.from_iterables(range(a,b+1),range(c,d+1))
            for rho in [sp.Rational(1,10),sp.Rational(1,3),sp.Rational(4,5)]:
                actual=float(f.eval(rho))
                expected=mean_field_map(float(rho),rule,(2*r+1)**2-1)
                self.assertAlmostEqual(actual,expected,places=12)

    def test_noninvariant_retained(self):
        result=analizar_regla(17,19,12,19,3)
        self.assertFalse(result['J_invariante'])
        self.assertIn('preimágenes sucesivas',result['clasificacion'])


class ComparisonTests(unittest.TestCase):
    def test_simulation_boundaries_and_absence(self):
        rows=[]
        for index,(n,low,high,expected) in enumerate([
                (10,False,False,'ambos'),(10,True,False,'solo_derecho'),
                (10,False,True,'solo_izquierdo'),(50,True,True,'ninguno'),
                (0,False,False,'ninguno')]):
            rows.append(dict(reference_rule=str(index),L=10,r=1,condicion='sin_fragmentacion',
                n_densidades_positivas=n,n_bloques_positivos=int(n>0),
                toca_limite_inferior=low,toca_limite_superior=high,
                umbral_izquierdo=.01 if low else .2,
                umbral_derecho=.99 if high else .8,expected=expected))
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'positive.csv'
            pd.DataFrame(rows).to_csv(path,index=False)
            result=simulations(path,[])
        self.assertEqual(result.categoria_ac.tolist(),[r['expected'] for r in rows])
        self.assertTrue(result.iloc[-1][['A_ac','U_ac']].isna().all())
        self.assertTrue(result.iloc[-2][['A_ac','U_ac']].isna().all())

    def test_categories_and_intervals(self):
        self.assertEqual([category(a,b) for a,b in [(True,False),(False,True),(True,True),(False,False)]],
                         ['solo_izquierdo','solo_derecho','ambos','ninguno'])
        self.assertEqual(bounds('12,13,14'),(12,14))
        with self.assertRaises(ValueError): bounds('1,3')

    def test_paired_differences_and_exclusions(self):
        common=dict(criterio='P_positivo',condicion='sin_fragmentacion',L=10,r=1,multiple=False)
        frame=pd.DataFrame([
            dict(common,categoria_mf='ambos',categoria_ac='ambos',comparable_certificado=True,
                 izquierdo_mf=True,derecho_mf=True,A_mf=.2,U_mf=.8,A_ac=.3,U_ac=.7),
            dict(common,categoria_mf='ambos',categoria_ac='solo_izquierdo',comparable_certificado=False,
                 izquierdo_mf=True,derecho_mf=True,A_mf=.3,U_mf=.9,A_ac=.5,U_ac=np.nan),
            dict(common,categoria_mf='no_resuelto',categoria_ac='ninguno',comparable_certificado=False,
                 izquierdo_mf=False,derecho_mf=False,A_mf=np.nan,U_mf=np.nan,A_ac=np.nan,U_ac=np.nan)])
        with tempfile.TemporaryDirectory() as tmp:
            counts,diffs=tables(frame,Path(tmp))
        ds=diffs[diffs.seleccion.eq('todos_segun_codigo')].set_index('lado')
        self.assertEqual(ds.loc['izquierdo','n_pares'],2)
        self.assertAlmostEqual(ds.loc['izquierdo','media_diferencia'],.15)
        self.assertEqual(ds.loc['derecho','n_pares'],1)
        self.assertAlmostEqual(ds.loc['derecho','media_diferencia'],-.1)
        self.assertTrue(counts[counts.seleccion.eq('invariancia_verificada')].n_excluidos.eq(2).all())


if __name__=='__main__':
    unittest.main()
