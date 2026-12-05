"""Differential collision checks across held/ignored/margin/pose transitions."""
import importlib.util,os,sys,unittest
from pathlib import Path
import numpy as np
ROOT=Path.cwd() if os.environ.get('ASTRA_STAGED_FINAL') else Path(__file__).resolve().parents[1]
FINAL=Path(os.environ.get('ASTRA_STAGED_FINAL',str(ROOT/'final')))
sys.path[:0]=[str(FINAL),str(ROOT/'final'),str(ROOT/'runtime/course/sim')]
import collide,robot as RB,layout


def reference_model():
    spec=importlib.util.spec_from_file_location('collision_reference_model',FINAL/'collide.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    source=(ROOT/'tests/fixtures/collision_reference.py').read_text()
    exec(compile(source,'<uncached collision reference>','exec'),module.__dict__)
    return module


def scenarios(count=240):
    rng=np.random.default_rng(38052)
    names=list(collide.OBST)
    for i in range(count):
        q={**RB.WORK,**RB.SCAN}
        for n in q:
            if '_arm_' in n:q[n]+=rng.uniform(-.65,.65)
        scene={}
        for name,(p,R) in layout.layout(rng).items():
            T=np.eye(4);T[:3,:3]=R;T[:3,3]=p;scene[name]=T
        # Same active set, new geometry: place a box at a moving finger in
        # some cases, then remove it again without changing inventory.
        if i%3==0:
            scene['round_socket'][:3,3]=(.37,.27,.89)
        if i%17==0:scene={}
        held={}
        phase=(i//6)%5
        for side in ('left','right'):
            if phase==0 or (phase==1 and side=='right') or (phase==2 and side=='left'):continue
            T=np.eye(4);T[:3,3]=[rng.uniform(-.01,.01),0.,-.12]
            size=(.072,.054,.051) if phase==4 else (.084,.066,.039)
            held[side]=(T,size)
        yield q,scene,held,names[:(i//6)%4],bool((i//12)%2),bool(i%2)


class CollisionPairCache(unittest.TestCase):
    def test_matches_reference_through_inventory_and_geometry_changes(self):
        old=reference_model()
        try:
            for i,(q,scene,held,ignored,tight,first) in enumerate(scenarios(1200)):
                for module in (old,collide):
                    module.set_obstacles(scene);module.set_tight(tight)
                    # A geometry disabled after a first-hit query may retain a
                    # previous result; it must not be reported in the next query.
                    module.GEOM.geometryObjects[module.OBST['round_socket']].disableCollision=bool(i%7==0)
                    module.GEOM.geometryObjects[module.OBST_T['round_socket']].disableCollision=bool(i%11==0)
                self.assertEqual(collide.hits(q,held,first,ignored),old.hits(q,held,first,ignored),f'case {i}')
        finally:
            collide.set_obstacles({});collide.set_tight(False)
            for mod in (old,collide):
                for g in mod.GEOM.geometryObjects:g.disableCollision=False

if __name__=='__main__':unittest.main()
