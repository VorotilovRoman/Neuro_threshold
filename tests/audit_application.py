"""Build a reproducible application audit inventory; never import application code.

Static test references are navigation hints, not evidence of assertions. Optional
coverage data reports executed statements, not correctness or manual acceptance.
"""
from __future__ import annotations
import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import subprocess
import sys
from runtime_test_support import project_sources,ROOT
from run_tests import catalogue


def definitions(tree):
    result=[]
    def visit(nodes,prefix=''):
        for node in nodes:
            if isinstance(node,ast.ClassDef):visit(node.body,prefix+node.name+'.')
            elif isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):
                statements=[child for child in node.body if not (isinstance(child,ast.Expr) and isinstance(child.value,ast.Constant) and isinstance(child.value.value,str))]
                result.append(dict(name=prefix+node.name,line=node.lineno,end_line=node.end_lineno,
                                   entry_line=statements[0].lineno if statements else None))
                visit(node.body,prefix+node.name+'.')
    visit(tree.body)
    return result


def inventory(root=ROOT,coverage=None,results=()):
    root=Path(root).resolve();coverage_files={}
    if coverage:
        raw=json.loads(Path(coverage).read_text(encoding='utf-8'))
        for key,value in raw.get('files',{}).items():
            path=Path(key)
            path=path if path.is_absolute() else root/path
            coverage_files[str(path.resolve())]=value
    test_references={}
    for path in (root/'tests').glob('test_*.py'):
        tree=ast.parse(path.read_text(encoding='utf-8-sig'))
        names={node.attr for node in ast.walk(tree) if isinstance(node,ast.Attribute)}
        names|={node.id for node in ast.walk(tree) if isinstance(node,ast.Name)}
        for name in names:test_references.setdefault(name,set()).add(path.name)
    files=[];domains=Counter();signals=[];cli=[]
    for path in project_sources(root,include_tests=False):
        relative=path.relative_to(root).as_posix();tree=ast.parse(path.read_text(encoding='utf-8-sig'),filename=relative)
        domain='/'.join(path.relative_to(root).parts[:2]) if relative.startswith('utils_new/') else path.relative_to(root).parts[0] if '/' in relative else 'root'
        domains[domain]+=1;functions=definitions(tree);measured=coverage_files.get(str(path.resolve()),{})
        executed=set(measured.get('executed_lines',[]));missing=set(measured.get('missing_lines',[]))
        for function in functions:
            function['static_test_reference_candidates']=sorted(test_references.get(function['name'].split('.')[-1],[]))
            function['entry_observed']=function['entry_line'] in executed if coverage else None
            function['missing_statement_lines']=[line for line in sorted(missing) if function['line']<=line<=function['end_line']]
        for node in ast.walk(tree):
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='connect':
                signals.append(dict(file=relative,line=node.lineno,signal=ast.unparse(node.func.value),handlers=[ast.unparse(arg) for arg in node.args]))
            if isinstance(node,ast.If) and any(isinstance(child,ast.Constant) and child.value=='__main__' for child in ast.walk(node.test)):
                cli.append(dict(file=relative,line=node.lineno))
        files.append(dict(file=relative,domain=domain,functions=functions,
                          coverage=dict(executed_statements=len(executed),missing_statements=len(missing),percent=measured.get('summary',{}).get('percent_covered')) if coverage else None))
    tabs=[];main=root/'main_ui.py'
    if main.exists():
        tree=ast.parse(main.read_text(encoding='utf-8-sig'))
        tabs=next((ast.literal_eval(node.value) for node in tree.body if isinstance(node,ast.Assign) and any(isinstance(target,ast.Name) and target.id=='ALL_TABS' for target in node.targets)),[])
    runs=[]
    for directory in results:
        path=Path(directory);summary=json.loads((path/'summary.json').read_text(encoding='utf-8'))
        details=json.loads((path/'test_results.json').read_text(encoding='utf-8')) if (path/'test_results.json').exists() else {}
        runs.append(dict(directory=str(path.resolve()),summary=summary,
                         issues=[row for row in details.get('tests',[]) if row.get('outcome') not in ('passed','expected_failure')]))
    declared=catalogue(root/'tests');functions=[function for file in files for function in file['functions']]
    try:commit=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.SubprocessError):commit=None
    return dict(schema='neuro.application-audit-v1',created_utc=datetime.now(timezone.utc).isoformat(),commit=commit,python=sys.version,platform=platform.platform(),
                interpretation='Static references are candidates only; line execution is not assertion coverage. Missing functions require review, not automatic deletion.',
                counts=dict(files=len(files),functions=len(functions),signals=len(signals),entry_points=len(cli),declared_tests=sum(map(len,declared.values())),test_modules=len(declared),function_entries_observed=sum(function['entry_observed'] is True for function in functions) if coverage else None),
                domains=dict(sorted(domains.items())),tabs=tabs,cli=cli,signals=signals,files=files,runs=runs)


def markdown(data):
    lines=['# Application audit inventory',f'Commit: {data["commit"]}',data['interpretation'],'',
           '| Domain | Files | Functions | Entries observed |','|---|---:|---:|---:|']
    for domain,count in data['domains'].items():
        functions=[function for file in data['files'] if file['domain']==domain for function in file['functions']]
        observed=sum(function['entry_observed'] is True for function in functions) if data['counts']['function_entries_observed'] is not None else 'not measured'
        lines.append(f'| {domain} | {count} | {len(functions)} | {observed} |')
    lines+=['','## Unobserved function entries','']
    if data['counts']['function_entries_observed'] is None:lines.append('No runtime coverage supplied.')
    else:
        for file in data['files']:
            for function in file['functions']:
                if not function['entry_observed']:lines.append(f'- {file["file"]}:{function["line"]} {function["name"]}')
    lines+=['','Full definitions, signal-to-handler bindings, entry points and test issues: audit_inventory.json.']
    return '\n'.join(lines)+'\n'


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--coverage',type=Path,help='coverage json from an instrumented test run')
    parser.add_argument('--results',action='append',type=Path,default=[],help='Existing run directory; repeat to include baseline/final')
    parser.add_argument('--output',type=Path,required=True,help='Directory for audit_inventory.json and audit_inventory.md')
    args=parser.parse_args(argv);data=inventory(coverage=args.coverage,results=args.results)
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'audit_inventory.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (args.output/'audit_inventory.md').write_text(markdown(data),encoding='utf-8')
    print(json.dumps(data['counts'],ensure_ascii=False));return 0


if __name__=='__main__':raise SystemExit(main())
