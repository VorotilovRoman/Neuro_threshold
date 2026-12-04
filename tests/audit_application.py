"""Build a reproducible application audit inventory; never import application code.

Static test references are navigation hints, not evidence of assertions. Optional
coverage data reports executed statements, not correctness or manual acceptance.
"""
from __future__ import annotations
import argparse
import ast
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import hashlib
from pathlib import Path
import platform
import subprocess
import sys
from runtime_test_support import project_sources,ROOT
from run_tests import catalogue


def definitions(tree):
    result=[]
    def visit(node,prefix=''):
        if isinstance(node,ast.ClassDef):
            for child in node.body:visit(child,prefix+node.name+'.')
        elif isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):
            statements=[child for child in node.body if not (isinstance(child,ast.Expr) and isinstance(child.value,ast.Constant) and isinstance(child.value.value,str))]
            result.append(dict(name=prefix+node.name,line=node.lineno,end_line=node.end_lineno,
                               entry_line=statements[0].lineno if statements else None))
            for child in node.body:visit(child,prefix+node.name+'.')
        else:
            for child in ast.iter_child_nodes(node):visit(child,prefix)
    visit(tree)
    return result


def architecture_findings(root,paths):
    """Conservative AST candidates; conditional imports are not runtime proof."""
    modules={'.'.join(path.relative_to(root).with_suffix('').parts).removesuffix('.__init__'):path for path in paths}
    graph={name:set() for name in modules};duplicates=defaultdict(list);legacy=[]
    for name,path in modules.items():
        tree=ast.parse(path.read_text(encoding='utf-8-sig'));package=name if path.name=='__init__.py' else name.rpartition('.')[0]
        def imports(node):
            if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef,ast.Lambda)):return
            if isinstance(node,ast.Import):targets=[alias.name for alias in node.names]
            elif isinstance(node,ast.ImportFrom):
                base=node.module or ''
                if node.level:
                    parts=package.split('.') if package else []
                    base='.'.join(parts[:len(parts)-node.level+1]+([base] if base else []))
                targets=[base,*[base+'.'+alias.name for alias in node.names]]
            else:
                for child in ast.iter_child_nodes(node):imports(child)
                return
            graph[name].update(target for target in targets if target in modules and target!=name)
        imports(tree)
        for node in ast.walk(tree):
            if isinstance(node,(ast.Import,ast.ImportFrom)):
                sources=[alias.name for alias in node.names] if isinstance(node,ast.Import) else [node.module or '']
                for source in sources:
                    if source=='utils' or source.startswith('utils.'):
                        legacy.append(dict(file=path.relative_to(root).as_posix(),line=node.lineno,module=source))
            if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):
                body=[child for child in node.body if not (isinstance(child,ast.Expr) and isinstance(child.value,ast.Constant) and isinstance(child.value.value,str))]
                if sum(1 for child in body for _ in ast.walk(child))>=40:
                    digest=hashlib.sha256(ast.dump(ast.Module(body=body,type_ignores=[]),include_attributes=False).encode()).hexdigest()
                    duplicates[digest].append(dict(file=path.relative_to(root).as_posix(),line=node.lineno,function=node.name))
    indices={};low={};stack=[];active=set();cycles=[]
    def component(vertex):
        indices[vertex]=low[vertex]=len(indices);stack.append(vertex);active.add(vertex)
        for neighbor in sorted(graph[vertex]):
            if neighbor not in indices:component(neighbor);low[vertex]=min(low[vertex],low[neighbor])
            elif neighbor in active:low[vertex]=min(low[vertex],indices[neighbor])
        if low[vertex]==indices[vertex]:
            group=[]
            while True:
                neighbor=stack.pop();active.remove(neighbor);group.append(neighbor)
                if neighbor==vertex:break
            if len(group)>1:cycles.append(sorted(group))
    for name in sorted(graph):
        if name not in indices:component(name)
    return dict(interpretation='Conservative static import cycles and identical bodies are review candidates, not proven defects. Dynamic imports are not resolved.',
                import_cycles=cycles,legacy_utils_imports=legacy,
                duplicate_body_candidates=[group for group in duplicates.values() if len({row['file'] for row in group})>1])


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
    paths=list(project_sources(root,include_tests=False))
    for path in paths:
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
    try:
        commit=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True,stderr=subprocess.DEVNULL).strip()
        dirty=bool(subprocess.check_output(['git','-C',str(root),'status','--porcelain'],text=True,stderr=subprocess.DEVNULL).strip())
    except (OSError,subprocess.SubprocessError):commit=None;dirty=None
    return dict(schema='neuro.application-audit-v1',created_utc=datetime.now(timezone.utc).isoformat(),commit=commit,dirty=dirty,python=sys.version,platform=platform.platform(),
                interpretation='Static references are candidates only; line execution is not assertion coverage. Missing functions require review, not automatic deletion.',
                counts=dict(files=len(files),functions=len(functions),signals=len(signals),entry_points=len(cli),declared_tests=sum(map(len,declared.values())),test_modules=len(declared),function_entries_observed=sum(function['entry_observed'] is True for function in functions) if coverage else None),
                architecture=architecture_findings(root,paths),domains=dict(sorted(domains.items())),tabs=tabs,cli=cli,signals=signals,files=files,runs=runs)


def markdown(data):
    lines=['# Application audit inventory',f'Commit: {data["commit"]}; working tree dirty: {data["dirty"]}',data['interpretation'],'',
           '| Domain | Files | Functions | Entries observed |','|---|---:|---:|---:|']
    for domain,count in data['domains'].items():
        functions=[function for file in data['files'] if file['domain']==domain for function in file['functions']]
        observed=sum(function['entry_observed'] is True for function in functions) if data['counts']['function_entries_observed'] is not None else 'not measured'
        lines.append(f'| {domain} | {count} | {len(functions)} | {observed} |')
    findings=data['architecture']
    lines+=['',f'Import cycle candidates: {len(findings["import_cycles"])}; legacy utils imports: {len(findings["legacy_utils_imports"])}; identical body groups: {len(findings["duplicate_body_candidates"])}.',findings['interpretation']]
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
