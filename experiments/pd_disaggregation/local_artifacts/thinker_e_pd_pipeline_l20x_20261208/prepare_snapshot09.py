"""Reuse the committed-byte packager for the independent-prefetch-fence fix."""
from pathlib import Path

root=Path(__file__).resolve().parent
source=(root/'prepare_snapshot07.py').read_text()
source=source.replace('ef7dfc78d','abcd49b57').replace('snapshot07','snapshot09').replace('source_lookahead07','source_lookahead09')
exec(compile(source,str(root/'prepare_snapshot07.py'),'exec'))
setup=(root/'setup_snapshot07.py').read_text().replace('snapshot07','snapshot09').replace('source_lookahead07','source_lookahead09')
(root/'setup_snapshot09.py').write_text(setup,newline='\n')
