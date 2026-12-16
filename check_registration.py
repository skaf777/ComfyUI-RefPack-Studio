import sys, asyncio
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
sys.argv = ['check', '--cpu']
import nodes
async def main():
    ok = await nodes.load_custom_node(str(ROOT))
    assert ok
    cls = nodes.NODE_CLASS_MAPPINGS['MiniMaxH3ReferenceToVideoAutoCache']
    info = cls.GET_NODE_INFO_V1()
    print('registered:', cls.__name__, 'outputs:', info['output'], 'dynamic:', [x for x in info['input']['optional'] if x.startswith('ref_')], 'web:', any('RefPack-Studio' in x for x in nodes.EXTENSION_WEB_DIRS))
asyncio.run(main())
