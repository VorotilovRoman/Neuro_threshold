"""Audit evidence must distinguish static references, runtime calls and assertions."""
import json
from pathlib import Path
import tempfile
import unittest
from audit_application import inventory,markdown,definitions
import ast


class AuditInventoryContracts(unittest.TestCase):
    def setUp(self):
        self.directory=tempfile.TemporaryDirectory();self.root=Path(self.directory.name)
        (self.root/'tabs').mkdir();(self.root/'tests').mkdir()
        (self.root/'main_ui.py').write_text("ALL_TABS=[('demo','Demo')]\n")
        (self.root/'tabs'/'demo.py').write_text("raise RuntimeError('never import application')\nclass Window:\n def load(self):\n  value=1\n  return value\n def setup(self):\n  self.button.clicked.connect(self.load)\nif __name__=='__main__':\n print('CLI')\n")
        (self.root/'tests'/'test_demo.py').write_text("class Case:\n def test_load(self):\n  window.load()\n")
    def tearDown(self):self.directory.cleanup()
    def test_static_inventory_does_not_import_or_claim_runtime_coverage(self):
        result=inventory(self.root)
        self.assertEqual(result['tabs'],[('demo','Demo')]);self.assertEqual(result['counts']['declared_tests'],1)
        self.assertEqual(result['counts']['signals'],1);self.assertEqual(result['counts']['entry_points'],1)
        method=next(file for file in result['files'] if file['file']=='tabs/demo.py')['functions'][0]
        self.assertEqual(method['name'],'Window.load');self.assertIsNone(method['entry_observed'])
        self.assertEqual(method['static_test_reference_candidates'],['test_demo.py'])
        self.assertIn('not assertion coverage',markdown(result))
    def test_definition_execution_is_not_a_function_call(self):
        path=self.root/'coverage.json';path.write_text(json.dumps(dict(files={'tabs/demo.py':dict(executed_lines=[1,2,3],missing_lines=[4,5,7],summary={'percent_covered':50})})))
        result=inventory(self.root,coverage=path);self.assertEqual(result['counts']['function_entries_observed'],0)
        coverage=json.loads(path.read_text());coverage['files']['tabs/demo.py']['executed_lines'].append(4);path.write_text(json.dumps(coverage))
        result=inventory(self.root,coverage=path);self.assertEqual(result['counts']['function_entries_observed'],1)
        self.assertEqual(result['files'][-1]['coverage']['percent'],50)
    def test_failed_and_skipped_checks_remain_in_the_evidence(self):
        run=self.root/'run';run.mkdir();(run/'summary.json').write_text(json.dumps(dict(status='FAIL',tests_run=3,skipped=1)))
        rows=[dict(id='pass',outcome='passed'),dict(id='missing_weights',outcome='skipped'),dict(id='broken',outcome='failure')]
        (run/'test_results.json').write_text(json.dumps(dict(tests=rows)))
        result=inventory(self.root,results=[run]);self.assertEqual(len(result['runs'][0]['issues']),2)
        self.assertEqual(result['runs'][0]['summary']['status'],'FAIL')
    def test_conditional_and_nested_definitions_keep_lexical_names(self):
        tree=ast.parse('if enabled:\n class Window:\n  if qt:\n   def load(self):\n    if flag:\n     def accept():\n      return 1\n    return accept\n')
        self.assertEqual([row['name'] for row in definitions(tree)],['Window.load','Window.load.accept'])
    def test_static_findings_distinguish_lazy_imports_and_keep_duplicate_candidates(self):
        duplicate='\n'.join(f' value += {i}' for i in range(15))
        (self.root/'tabs'/'a.py').write_text('from . import b\nfrom utils.old import helper\ndef calculate(value):\n'+duplicate+'\n return value\n')
        (self.root/'tabs'/'b.py').write_text('from . import a\ndef other(value):\n'+duplicate+'\n return value\ndef lazy():\n import tabs.demo\n')
        (self.root/'tabs'/'demo.py').write_text('import tabs.b\n')
        result=inventory(self.root)['architecture']
        self.assertEqual(result['import_cycles'],[['tabs.a','tabs.b']])
        self.assertEqual([row['module'] for row in result['legacy_utils_imports']],['utils.old'])
        self.assertEqual(len(result['duplicate_body_candidates']),1)
        self.assertIn('not proven defects',result['interpretation'])
