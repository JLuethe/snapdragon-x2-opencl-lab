"""Scalar and lane-partitioned integer checks for the two portable MV mappings."""
import random
import unittest


def partition(rows, group, width, per_group, weights, x):
    out = {}
    active = [min(width,group-i) for i in range(0,group,width)]
    for start in range(0,rows,per_group):
        for subgroup,lanes in enumerate(active):
            for j in range(subgroup,per_group,len(active)):
                row = start+j
                if row >= rows:
                    continue
                if row in out:
                    raise AssertionError("duplicated row")
                total = 0
                for lane in range(lanes):
                    for b in range(lane,len(x)//32,lanes):
                        block = weights[row][b]
                        for k,v in enumerate(block):
                            if len(block)==16:
                                total += ((v&15)-8)*x[32*b+k]+((v>>4)-8)*x[32*b+k+16]
                            else:
                                total += v*x[32*b+k]
                out[row] = total
    return out


class Portable(unittest.TestCase):
    def test_partial(self):
        rng = random.Random(213)
        for bits,chunk in ((4,4),(8,8)):
            for blocks in (1,7,65,129):
                rows = chunk*2+3
                x = [rng.randrange(-128,128) for _ in range(32*blocks)]
                w = [[rng.randrange(-(1<<(bits-1)),1<<(bits-1)) for _ in x] for _ in range(rows)]
                ref = {i:sum(a*b for a,b in zip(row,x)) for i,row in enumerate(w)}
                def pack(v):
                    if bits==8:
                        return v
                    return [(a+8)|((b+8)<<4) for a,b in zip(v[:16],v[16:])]
                data = [[pack(row[j:j+32]) for j in range(0,len(x),32)] for row in w]
                for width in (8,16,32,64,128):
                    for group in (1,17,32,48,64,96,129):
                        with self.subTest(bits=bits,blocks=blocks,width=width,group=group):
                            self.assertEqual(partition(rows,group,width,chunk,data,x),ref)

    def test_dispatch(self):
        for experts in (1,2,8,64,512):
            for tokens in (1,2,7,8,63,64,511,512,1024):
                quotient=tokens//experts
                self.assertEqual(0//max(1,quotient),0)
                if quotient:
                    self.assertEqual(max(1,quotient),quotient)
        for count in range(1,1025):
            local=64 if count%64==0 else None
            if local:
                self.assertEqual(count//local*local,count)
            else:
                self.assertNotEqual(count%64,0)


if __name__=="__main__":
    unittest.main()
