"""Keep sparse-mask alignment when background CNN crop validation is reused."""
import ast,os,sys,time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

def test_background_keeps_valid_mask_and_prediction_together():
    root=Path(os.environ.get('ASTRA_STAGED_FINAL',Path(__file__).resolve().parents[1]/'final'))
    tree=ast.parse((root/'head_observer.py').read_text())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='infer')
    ns={'np':np,'time':time}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),'<actual head infer>','exec'),ns)
    instances=[{'kind':'socket','mask':np.ones((4,4),bool),'test_id':n} for n in range(3)]
    predictions=[{'id':0},None,{'id':2}];calls=[]
    def predict(*args,**kwargs):calls.append(('predict',args[4]));return predictions
    def fit(*args,**kwargs):
        calls.append(('fit',args[4],args[5]))
        return [('socket',np.eye(4),'up',[1.,0.,0.,0.,0.])], [{}]
    def forbidden(*args,**kwargs):raise AssertionError('Repeated depth crop projection')
    modules={
        'sam_client':SimpleNamespace(parts=lambda *a,**kw:instances),
        'stereo_client':SimpleNamespace(depth=lambda *a,**kw:np.ones((4,4))),
        'mv_client':SimpleNamespace(predict_masks=predict,mask_items=forbidden),
        'fp_bridge':SimpleNamespace(refine=object()),
        'stereo_pose':SimpleNamespace(fit_instances=fit),
        'observation_quality':SimpleNamespace(socket_occlusion=lambda *a:None),
    }
    frame={'left':np.zeros((4,4,3),np.uint8),'right':np.zeros((4,4,3),np.uint8),
           'K':np.eye(3),'T_camera':np.eye(4),'baseline':.1}
    with patch.dict(sys.modules,modules):result=ns['infer'](frame)
    assert len(result)==1
    assert [x['test_id'] for x in calls[1][1]]==[0,2]
    assert calls[1][2]==[predictions[0],predictions[2]]
    assert [call[0] for call in calls]==['predict','fit']
