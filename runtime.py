"""Build an inference-only copy from OpenDriveLab/DetAny3D, leaving the checkout intact."""
import ast,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
UP=HERE/'upstream'
RT=HERE/'.runtime'
sys.path[:0]=[str(HERE/'.deps'),str(RT)]
REV='10e484be0837d80aa33cff6ed95a9be834a3f794'

def definitions(file,names):
    src=(UP/file).read_text(encoding='utf8')
    tree=ast.parse(src)
    return '\n'.join(ast.get_source_segment(src,n) for n in tree.body
                     if isinstance(n,ast.FunctionDef) and n.name in names)+'\n'

def build():
    import subprocess
    if subprocess.check_output(['git','-C',str(UP),'rev-parse','HEAD'],text=True).strip()!=REV:
        raise ValueError("Checkout the pinned upstream commit first")
    for p in (UP/'detect_anything').rglob('*.py'):
        name=p.relative_to(UP).as_posix()
        if not (name.startswith('detect_anything/modeling/') or name in
                ('detect_anything/__init__.py','detect_anything/utils/transforms.py','detect_anything/datasets/utils.py')):
            continue
        s=p.read_text(encoding='utf8')
        if name.endswith('ops/functions.py'):
            s="""import torch
import torch.nn.functional as F
class MSDeformAttnFunction:
    @staticmethod
    def apply(value, shapes, start_indices, locations, weights, step):
        return ms_deform_attn_core_pytorch(value, shapes.tolist(), locations, weights)
""" + definitions(name,{'ms_deform_attn_core_pytorch'})
        elif name.endswith('datasets/utils.py'):
            s="""import numpy as np, torch, math
import torch.nn.functional as F
""" + definitions(name,{'box3d_iou','angle2class','class2angle','points_img2cam','draw_bbox_2d',
                         'compute_3d_bbox_vertices_batch','rotation_6d_to_matrix','compute_3d_bbox_vertices'})
        elif name.endswith('unidepth_utils.py'):
            s=s.replace("from xformers.components.attention import NystromAttention",
                        "class NystromAttention(nn.Module):\n    def __init__(self,**kw): super().__init__()\n    def forward(self,*a,**kw): raise RuntimeError('dense depth disabled')")
        elif name.endswith('/unidepth.py'):
            # Preserve both latent features, but omit the separate dense map head.
            s=s.replace('logdepth, confidence = self.decode_depth(latents_16, rays_embeddings, shapes)',
                        'logdepth, confidence = None, None')
            s=s[:s.index('        logdepth = logdepth.to(')]+s[s.index('        outputs = {',s.index('        logdepth = logdepth.to(')):]
            s=s.replace('"depth_maps": depth,','').replace('"confidence": confidence,','')
        dst=RT/name
        dst.parent.mkdir(exist_ok=True,parents=True)
        dst.write_text(s,encoding='utf8')
    s=(UP/'wrap_model.py').read_text(encoding='utf8')
    s=s.replace("ret_dict['depth_maps'] = ret_dict['depth_maps'][:, 0, ...]","")
    (RT/'wrap_model.py').write_text(s,encoding='utf8')
    (RT/'demo_ops.py').write_text("""import torch,numpy as np
import torch.nn.functional as F
from detect_anything.datasets.utils import *
""" +definitions('deploy.py',{'preprocess','preprocess_dino','crop_hw'})+
        definitions('train_utils.py',{'decode_bboxes'}),encoding='utf8')

def model_setup(load=True):
    build()
    import importlib
    importlib.invalidate_caches()
    import torch,yaml
    from box import Box
    from wrap_model import WrapModel
    from fetch import verify,DEST
    cfg=Box(yaml.safe_load((UP/'detect_anything/configs/demo.yaml').read_text(encoding='utf8')))
    cfg.dino_path=None
    cfg.model.checkpoint=None
    torch.set_num_threads(6)
    if load:
        verify(DEST)
    model=WrapModel(cfg)
    if load:
        ck=torch.load(DEST,map_location='cpu',weights_only=True,mmap=True)
        state=ck['state_dict']
        print('checkpoint',len(state),'model',len(model.state_dict()),flush=True)
        model.load_state_dict(state,strict=True,assign=True)
    return model.eval().to('cuda'),cfg

if __name__=='__main__':
    m,c=model_setup(load=False)
    print(sum(p.numel() for p in m.parameters()))
