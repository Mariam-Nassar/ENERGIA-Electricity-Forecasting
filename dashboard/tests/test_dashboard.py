import io
import json
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from inference import FrozenModel, forecast, forecast_features, prepare_history
from streamlit.testing.v1 import AppTest

class InferenceTests(unittest.TestCase):
    def setUp(self):
        self.sample=pd.read_csv(ROOT/'assets/sample_hourly.csv')
        self.model=FrozenModel()
    def test_saved_predictions(self):
        features=pd.read_csv(ROOT/'tests/feature_fixture.csv')
        expected=pd.read_csv(ROOT/'tests/expected_predictions.csv').expected_kwh
        np.testing.assert_allclose(self.model.predict(features),expected,atol=2e-6,rtol=1e-6)
    def test_demo(self):
        date,pred,_=forecast(self.sample,self.model)
        self.assertEqual(date,pd.Timestamp('2010-04-24 17:00'))
        self.assertAlmostEqual(pred,.7070325,places=5)
    def test_second_historical_demo(self):
        demo=pd.read_csv(ROOT/'assets/demo_upload_hourly.csv')
        date,pred,_=forecast(demo,self.model)
        self.assertEqual(date,pd.Timestamp('2009-03-13 00:00'))
        self.assertAlmostEqual(pred,.34709734,places=5)
        self.assertNotAlmostEqual(pred,forecast(self.sample,self.model)[1],places=4)

    def test_order(self):
        _,base,_=forecast(self.sample,self.model)
        _,reverse,_=forecast(self.sample.iloc[::-1],self.model)
        self.assertEqual(base,reverse)
    def test_bad_inputs(self):
        bad=[self.sample.iloc[:-1], self.sample.rename(columns={'timestamp':'date'}),
             self.sample.assign(consumption_kwh=-1),
             self.sample.assign(consumption_kwh=float('nan'))]
        duplicate=self.sample.copy(); duplicate.loc[1,'timestamp']=duplicate.loc[0,'timestamp']; bad.append(duplicate)
        gap=self.sample.copy(); gap.loc[0,'timestamp']='2010-04-23 15:00:00'; bad.append(gap)
        off_hour=self.sample.copy(); off_hour.loc[0,'timestamp']='2010-04-23 17:30:00'; bad.append(off_hour)
        for item in bad:
            with self.subTest(item=item.shape), self.assertRaises(ValueError):
                prepare_history(item)
    def test_csv_and_excel(self):
        csv=pd.read_csv(io.StringIO(self.sample.to_csv(index=False)))
        buf=io.BytesIO(); self.sample.to_excel(buf,index=False,engine='openpyxl'); buf.seek(0)
        excel=pd.read_excel(buf,engine='openpyxl')
        self.assertEqual(forecast(csv,self.model)[1],forecast(excel,self.model)[1])
    def test_features(self):
        target,features,history=forecast_features(self.sample)
        self.assertEqual(features.shape,(1,34))
        self.assertEqual(features.lag_1.iloc[0],history.consumption_kwh.iloc[-1])
        self.assertEqual(features.lag_24.iloc[0],history.consumption_kwh.iloc[0])
        self.assertEqual(target,history.timestamp.iloc[-1]+pd.Timedelta(hours=1))

class PageTests(unittest.TestCase):
    def test_all_pages(self):
        app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=60).run()
        self.assertFalse(app.exception)
        for page in ['Consumption','Performance','Forecast','Model lab']:
            app.sidebar.radio[0].set_value(page).run()
            self.assertFalse(app.exception, page)
            if page=='Forecast':
                next(b for b in app.button if b.label=='Predict next hour').click().run()
                self.assertFalse(app.exception)
                self.assertEqual(app.metric[0].value,'0.7070 kWh')
                next(r for r in app.radio if r.label=='Input source').set_value('Enter 24 readings').run()
                self.assertFalse(app.exception)
                next(b for b in app.button if b.label=='Predict next hour').click().run()
                self.assertFalse(app.exception)
                self.assertEqual(app.metric[0].value,'0.7070 kWh')

    def test_upload_and_validation(self):
        app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=60).run()
        app.sidebar.radio[0].set_value('Forecast').run()
        next(r for r in app.radio if r.label=='Input source').set_value('Upload CSV / Excel').run()
        demo=ROOT/'assets/demo_upload_hourly.csv'
        app.get('file_uploader')[0].upload(demo.name,demo.read_bytes(),'text/csv').run()
        self.assertFalse(app.exception)
        self.assertTrue(app.success)
        next(b for b in app.button if b.label=='Predict next hour').click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value,'0.3471 kWh')
        buf=io.BytesIO(); pd.read_csv(demo).to_excel(buf,index=False,engine='openpyxl')
        app.get('file_uploader')[0].upload('demo.xlsx',buf.getvalue(),'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet').run()
        self.assertTrue(app.success)
        next(b for b in app.button if b.label=='Predict next hour').click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].value,'0.3471 kWh')
        app.get('file_uploader')[0].upload('invalid.csv',b'timestamp,consumption_kwh\n2009-03-12 00:00:00,-1\n','text/csv').run()
        self.assertFalse(app.exception)
        self.assertTrue(app.error)
        self.assertFalse(any(b.label=='Predict next hour' for b in app.button))

    def test_charts_do_not_require_webgl(self):
        app=AppTest.from_file(str(ROOT/'app.py'),default_timeout=60).run()
        for page in ['Overview','Consumption','Performance','Model lab']:
            app.sidebar.radio[0].set_value(page).run()
            self.assertFalse(app.exception,page)
            self.assertTrue(app.get('plotly_chart'),page)
            for chart in app.get('plotly_chart'):
                for trace in json.loads(chart.proto.spec)['data']:
                    self.assertNotIn(trace['type'],['scattergl','scatter3d','scatterpolargl','splom'],page)

if __name__=='__main__': unittest.main()
