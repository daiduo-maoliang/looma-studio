import numpy as np

from xiyuan_mvp.seam_flatfield import neutral_flatfield_lab


def test_corrects_high_key_cast_without_repainting_image():
    base = np.full((100,100,3), (97.,0.,0.), np.float32)
    g = base.copy()
    hard=np.zeros(base.shape[:2],np.uint8); hard[10:90,10:90]=1
    g[hard>0]+=[-6., -4., -5.]
    # A small fine-scale pattern in a bright, otherwise flat wall.
    g[48:53:2,40:60,0]+=.8
    corrected=neutral_flatfield_lab(base,g,hard)
    assert np.max(np.abs(corrected[30,50]-base[30,50])) < .2
    assert corrected[50,50,0] - corrected[49,50,0] > .6
    assert np.array_equal(corrected[hard==0],g[hard==0])


def test_correction_requires_both_surfaces_be_flat_and_bright():
    src=np.full((80,100,3), (94.,0.,0.), np.float32)
    g=src.copy(); g[...,:]+=[-5.,1.,-4.]
    src[:,20:24,0]=24.  # old roof
    g[:,30:34,0]=24.    # newly moved roof
    g[:,60:]=(88.,-32.,12.)
    out=neutral_flatfield_lab(src,g,np.ones(src.shape[:2],np.uint8))
    for col in [19,20,25,29,31,35,65]:
        assert np.array_equal(out[:,col],g[:,col])
