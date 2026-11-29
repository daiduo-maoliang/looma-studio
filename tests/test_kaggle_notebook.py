import ast
import json
import subprocess
import sys

from scripts.build_kaggle_notebook import ROOT, SOURCE_FILES, build_notebook


def test_notebook_is_self_contained_python_without_local_data():
    notebook, manifest = build_notebook()
    assert set(manifest) == set(SOURCE_FILES)
    for name in manifest:
        assert name.startswith(('xiyuan_mvp/', 'scripts/', 'configs/'))
        assert name.endswith(('.py', '.yaml')) or name in {
            'xiyuan_mvp/spherical_viewer.html', 'xiyuan_mvp/web_studio.html'}
        assert (ROOT / name).is_file()
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            ast.parse(''.join(cell['source']))
            assert cell['outputs'] == []
    text = json.dumps(notebook)
    assert 'kaggle.json' not in text
    assert 'KAGGLE_KEY' not in text
    assert 'D:\\' not in text
    assert 'torch.cuda.is_available()' in text
    assert notebook['nbformat'] == 4


def test_bundled_sources_run_without_repository_files(tmp_path):
    for relative in SOURCE_FILES:
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text((ROOT / relative).read_text(encoding='utf-8'), encoding='utf-8')
    code = (
        'import sys; sys.path.insert(0, sys.argv[1]); '
        'from scripts.generate_demo_pair import main; main(); '
        'import xiyuan_mvp.cli; '
        'import xiyuan_mvp.neural_alignment, xiyuan_mvp.structural_repair, xiyuan_mvp.tiled_inpainting; '
        'from xiyuan_mvp.pipeline import StitchPipeline; '
        "r=StitchPipeline().run('data/demo_a.png','data/demo_b.png'); "
        "assert r.metrics['inliers'] >= 8; "
        "from xiyuan_mvp.config import load_config; c=load_config(); "
        "c['registration']['warp_mode']='layered_parallax'; "
        "c['dynamic_ghost']['motion_aware_seam']=True; "
        "p=StitchPipeline(c); r=p.run('data/demo_a.png','data/demo_b.png'); "
        "assert r.metrics['clear_motion_aware']; "
        "import numpy as np; m=np.zeros(r.final_image.shape[:2],np.uint8); m[45:60,70:85]=1; "
        "r=p.erase_clone(r,m); assert not r.metrics['dynamic_clone']['protected_changed_pixels']; "
        # Check module origins too: a matching developer installation must not
        # silently make an incomplete source manifest appear self-contained.
        "from importlib import import_module; from pathlib import Path; "
        "assert all(Path(import_module('xiyuan_mvp.'+mod).__file__).resolve().is_relative_to(Path.cwd()) "
        "for mod in ('video_panorama','_video_keyframes','multi_stitch','multi_geometry','multi_input',"
        "'multi_photometry','auto_seam_router','hdr_exposure_fusion','spherical_pano','offline_sdxl_outpaint_v2',"
        "'pano_viewer_export','perf_engine','seam_detail_enhancer','web_server','lens_undistort',"
        "'extreme_matching','mosaic_2d','upright_geometry','smart_eraser','pano_postprocess')); "
        "c['hdr_color_harmony']=True; c['auto_router']['preview_overlay']=True; "
        "r=StitchPipeline(c).run('data/demo_a.png','data/demo_b.png'); "
        "assert r.metrics['clear_fusion_method']=='hdr_exposure_fusion' and r.metrics['clear_motion_aware']; "
        "assert r.metrics['auto_router_source_mode']=='registered_pair'; "
        "print('STANDALONE_OK')"
    )
    # Isolated mode ignores PYTHONUTF8. Use the same explicit encoding on
    # both ends of the pipe, including when the sandbox path is non-ASCII.
    result = subprocess.run([sys.executable, '-I', '-X', 'utf8', '-c', code, str(tmp_path)],
                            cwd=tmp_path, capture_output=True, encoding='utf-8', timeout=30)
    assert result.returncode == 0, result.stderr
    assert 'STANDALONE_OK' in result.stdout

    # -I prevents the working copy or its PYTHONPATH from hiding missing packaged modules.
    command = ("import runpy, sys; sys.path.insert(0, sys.argv.pop(1)); "
               "runpy.run_module('xiyuan_mvp', run_name='__main__', alter_sys=True)")
    result = subprocess.run([sys.executable, '-I', '-c', command, str(tmp_path),
                             'audit', 'data/demo_a.png', '--output-dir', 'audit-results'],
                            cwd=tmp_path, capture_output=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / 'audit-results' / 'quality_certificate.html').is_file()
