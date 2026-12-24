import unittest,numpy as np,pandas as pd
from intel import rows,FEATURES
from planner import solve,price
from language import amount
class Contracts(unittest.TestCase):
    def test_amounts(self):
        self.assertEqual(amount('cut to ₹6,00,000'),600000);self.assertEqual(amount('2.5 lakh'),250000)
    def test_boundaries(self):
        self.assertEqual([price(x) for x in [9999,10000,49999,50000,249999,250000,999999,1000000]],[5000,12000,12000,40000,40000,120000,120000,300000])
    def test_asof(self):
        d=pd.DataFrame(dict(creator='a',date=pd.date_range('2019-01-01',periods=21),views=np.arange(21),post=[str(i) for i in range(21)]))
        before=rows(d).iloc[-1];self.assertEqual(before.usual,8.5);d.loc[18:,'views']=9000
        np.testing.assert_allclose(before[FEATURES].to_numpy(float),rows(d).iloc[-1][FEATURES].to_numpy(float))
    def options(self):
        return [dict(creator=str(i),followers=n,price=price(n),low=10,point=100,high=200,base_low=8,base_high=220,usual=85,momentum=1,risk=.2) for i,n in enumerate([1000000]*4+[60000]*8)]
    def test_limits(self):
        for budget in [1000000,600000]:
            p=solve(self.options(),budget);s=p['selected'];self.assertGreaterEqual(len(s),4);self.assertLessEqual(sum(r['followers']>=1000000 for r in s),2)
            self.assertTrue(all(r['posts']<=3 and 100*r['spend']<=35*budget for r in s));self.assertLessEqual(p['spend'],budget)
        with self.assertRaises(ValueError):solve(self.options(),5000)
    def test_uncertainty(self):
        o=self.options();o[5]['low']=90;p=solve(o,600000);vals={r['creator']:r['value_per_rupee'] for r in p['selected']+p['rejected']}
        self.assertGreater(vals['5'],vals['6'])
if __name__=='__main__':unittest.main()
