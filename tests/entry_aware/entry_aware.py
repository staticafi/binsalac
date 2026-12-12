"""Check entry-aware LLVM pruning and the references it must preserve."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile


FIXTURE = Path(__file__).resolve().parent / 'fixture'
INITIALIZER = '__sala_static_initializer__'


def compile_fixture(compiler, name, entry=None, error=None, status=None):
    with tempfile.TemporaryDirectory() as work:
        output = Path(work) / 'program.json'
        command = [compiler, '--input', FIXTURE / name, '--output', output]
        if entry is not None:
            command += ['--entry', entry]
        result = subprocess.run(command, cwd=work, capture_output=True, text=True,
                                timeout=30)
        diagnostic = result.stdout + result.stderr
        context = f'{name}, entry={entry}: exit {result.returncode}\n{diagnostic}'
        if error is not None:
            assert result.returncode != 0, context
            if status is not None:
                assert result.returncode == status, context
            assert error in diagnostic, context
            assert not output.exists(), context
            return None
        assert result.returncode == 0, context
        return json.loads(output.read_text())


def functions_by_name(program):
    return {function['name'][0]: function for function in program['functions']}


def instructions(function):
    return [instruction for block in function['basic_blocks']
            for instruction in block['instructions']]


def function_references(program, function):
    return {program['functions'][index]['name'][0]
            for instruction in instructions(function)
            if len(instruction) > 3
            for descriptor, index in zip(instruction[2], instruction[3:-1])
            if descriptor == 'f'}


def check_main_entry(compiler):
    for entry in (None, 'main'):
        program = compile_fixture(compiler, 'dead_assembly.ll', entry)
        functions = functions_by_name(program)
        assert set(functions) == {INITIALIZER, 'main', 'live_function'}
        assert program['functions'][program['entry_function']]['name'][0] == 'main'
        assert function_references(program, functions['main']) == {'live_function'}
        assert program['external_functions'] == []
        assert program['external_variables'] == []
        assert program['static'] == []


def check_custom_entry(compiler):
    program = compile_fixture(compiler, 'custom_entry.ll', 'start')
    functions = functions_by_name(program)
    assert set(functions) == {INITIALIZER, 'start', 'helper'}
    assert program['functions'][program['entry_function']]['name'][0] == 'start'
    assert function_references(program, functions['start']) == {'helper'}


def check_references(compiler):
    program = compile_fixture(compiler, 'references.ll')
    functions = functions_by_name(program)
    assert set(functions) == {
        INITIALIZER, 'main', 'direct_target', 'indirect_target',
        'initializer_only_target', 'callback_target', 'register_callback',
        'constructor_only', 'destructor_only', 'used_only', 'compiler_used_only',
    }
    assert function_references(program, functions[INITIALIZER]) == {
        'indirect_target', 'initializer_only_target', 'constructor_only',
        'destructor_only', 'used_only', 'compiler_used_only',
    }
    assert function_references(program, functions['main']) == {
        'register_callback', 'callback_target', 'direct_target',
    }
    assert any(instruction[0] == 'CALL' and instruction[2][0] == 'l'
               for instruction in instructions(functions['main']))
    assert [program['functions'][index]['name'][0]
            for index in program['external_functions']] == ['register_callback']
    assert [name for index, name in program['external_variables']] == ['external_state']
    assert 'd2040000' in program['constants']  # @initial_value = 1234


def check_errors(compiler):
    assembly_error = 'Cannot lower inline assembly call'
    compile_fixture(compiler, 'custom_entry.ll', error=assembly_error)
    for entry in (None, 'callback_entry', 'indirect_entry'):
        compile_fixture(compiler, 'reachable_assembly.ll', entry, error=assembly_error)

    # Missing entries must be diagnosed before lowering unsupported definitions.
    for entry in ('missing', 'external_entry'):
        compile_fixture(compiler, 'dead_assembly.ll', entry,
                        error=f"Could not find the entry function '{entry}'.", status=4)


if __name__ == '__main__':
    compiler, = sys.argv[1:]
    check_main_entry(compiler)
    check_custom_entry(compiler)
    check_references(compiler)
    check_errors(compiler)
