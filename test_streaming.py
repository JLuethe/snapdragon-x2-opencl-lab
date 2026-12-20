import unittest
from streaming import CASES,LABELS,stats


class StreamingTests(unittest.TestCase):
    def setUp(self):
        self.data=dict(model='llama',prompt_sha256=CASES['llama'][1],
                       samples={name:[dict(round=i,ready_ms=50,first_ms=10,decode_ms=320,tg=200,
                                           start_c=44,peak_c=61,response_sha256='a'*64,
                                           prefix_cpu=65,prefix_repeat=65) for i in 'abc']
                                for name in LABELS})

    def test_valid(self):
        rows=list(stats(self.data,'llama'))
        self.assertEqual(len(rows),5)
        self.assertEqual(rows[0][1:],(50,10,200,200,200))

    def test_invalid(self):
        row=self.data['samples']['htp'][2]
        for key,value in [('round','b'),('tg',199),('peak_c',80),('start_c',58),('ready_ms',float('nan')),
                          ('prefix_cpu',64),('prefix_repeat',63),('response_sha256','b'*64)]:
            with self.subTest(key=key):
                original=row[key]
                row[key]=value
                with self.assertRaises(ValueError):
                    list(stats(self.data,'llama'))
                row[key]=original

    def test_identity(self):
        self.data['prompt_sha256']=CASES['q25'][1]
        with self.assertRaises(ValueError):
            list(stats(self.data,'llama'))


if __name__=='__main__':
    unittest.main()
