"""Regression checks for evaluation matching and geometry-only prompt sampling."""
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'final'),str(ROOT/'tools')]


def test_instance_assignment_penalises_merged_mask():
    from compare_masks import metrics
    a=np.zeros((40,60),bool);a[5:25,5:25]=1
    b=np.zeros_like(a);b[5:25,30:50]=1
    m=metrics([dict(kind='peg',mask=a|b)],[a,b],['round_peg','square_peg'])
    assert m['tp']==1 and m['fn']==1
    assert np.isclose(m['mean_iou'],.25)


def test_prompt_points_stay_inside_concave_hsv_instances():
    from mask_backends import interior_points
    a=np.zeros((60,80),bool);a[8:45,8:25]=1;a[32:45,8:50]=1
    b=np.zeros_like(a);b[5:23,50:75]=1
    coords,labels=interior_points([dict(mask=a),dict(mask=b)])
    for i,m in enumerate([a,b]):
        p=coords[i][labels[i]==1].astype(int)
        assert m[p[:,1],p[:,0]].all()
        n=coords[i][labels[i]==0].astype(int)
        assert not m[n[:,1],n[:,0]].any()


def test_small_empty_prediction_scores_as_miss():
    from compare_masks import metrics
    m=metrics([], [np.ones((10,10),bool)], ['round_socket'])
    assert m['fn']==1 and m['tp']==0 and m['mean_iou']==0
