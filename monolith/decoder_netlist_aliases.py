"""Verify a structural correspondence between Yosys Verilog and JSON names.

Emission order only proposes cell correspondences. Every cell type, port,
constant, signal-bit incidence, public net alias and top port is then checked
under a bijection. No RTL/source causal attribution is inferred.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re


TOKEN = re.compile(r"\s+|/\*.*?\*/|//[^\n]*|\\[^\s]+|\d+'[sS]?[bBoOdDhH][0-9a-fA-F_xXzZ?]+|[A-Za-z_$][A-Za-z0-9_$]*|\d+|[][{}(),;:=.]", re.S)
CONSTANT = re.compile(r"(\d+)'([sS]?)([bBoOdDhH])([0-9a-fA-F_xXzZ?]+)")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _name(token):
    return token[1:] if token.startswith('\\') else token


class _Parser:
    def __init__(self, text):
        self.tokens, position = [], 0
        while position < len(text):
            match = TOKEN.match(text, position)
            if match is None:
                raise ValueError(f'Unsupported structural Verilog near {text[position:position+50]!r}')
            token = match.group()
            if not token.isspace() and not token.startswith(('/*', '//')):
                self.tokens.append(token)
            position = match.end()
        self.index, self.declarations, self.port_directions = 0, {}, {}
        self.cells, self.assignments = [], []

    def pop(self, expected=None):
        if self.index >= len(self.tokens):
            raise ValueError('Unexpected end of mapped Verilog')
        value = self.tokens[self.index]
        self.index += 1
        if expected is not None and value != expected:
            raise ValueError(f'Expected {expected!r}, found {value!r}')
        return value

    def peek(self):
        return self.tokens[self.index] if self.index < len(self.tokens) else None

    def expression(self):
        token = self.pop()
        if token == '{':
            # Optional replication; ordinary concatenations list MSB first.
            if self.peek() and self.peek().isdecimal() and self.tokens[self.index + 1] == '{':
                count = int(self.pop())
                value = self.expression()
                self.pop('}')
                return value * count
            values = [self.expression()]
            while self.peek() == ',':
                self.pop(','); values.append(self.expression())
            self.pop('}')
            return [bit for value in reversed(values) for bit in value]
        constant = CONSTANT.fullmatch(token)
        if constant:
            width, _, base, digits = constant.groups()
            width, base, digits = int(width), base.lower(), digits.replace('_', '').lower()
            if base == 'd':
                if any(value in digits for value in 'xz?'):
                    values = ['x' if 'x' in digits else 'z'] * width
                else:
                    values = list(f'{int(digits):0{width}b}'[-width:])
            else:
                stride = {'b': 1, 'o': 3, 'h': 4}[base]
                values = []
                for digit in digits:
                    values.extend([('z' if digit == '?' else digit)] * stride if digit in 'xz?' else
                                  list(f'{int(digit, {"b": 2, "o": 8, "h": 16}[base]):0{stride}b}'))
                fill = values[0] if values and values[0] in ('x', 'z') else '0'
                values = ([fill] * max(0, width-len(values)) + values)[-width:]
            return [('constant', value) for value in reversed(values)]
        name = _name(token)
        if name not in self.declarations:
            raise ValueError(f'Unknown Verilog wire {name!r}')
        indices = self.declarations[name]
        if self.peek() == '[':
            self.pop('['); left = int(self.pop())
            if self.peek() == ':':
                self.pop(':'); right = int(self.pop())
                selected = list(range(right, left + (1 if left >= right else -1), 1 if left >= right else -1))
            else:
                selected = [left]
            self.pop(']')
            if any(index not in indices for index in selected):
                raise ValueError(f'Out-of-range Verilog reference {name}')
            indices = selected
        return [('wire', name, index) for index in indices]

    def parse(self):
        self.pop('module'); top = _name(self.pop()); self.pop('(')
        ports = []
        while self.peek() != ')':
            ports.append(_name(self.pop()))
            if self.peek() != ')':
                self.pop(',')
        self.pop(')'); self.pop(';')
        while self.peek() != 'endmodule':
            kind = self.pop()
            if kind in ('wire', 'input', 'output', 'inout'):
                if self.peek() == 'signed':
                    self.pop()
                indices = [0]
                if self.peek() == '[':
                    self.pop('['); left = int(self.pop()); self.pop(':'); right = int(self.pop()); self.pop(']')
                    indices = list(range(right, left + (1 if left >= right else -1), 1 if left >= right else -1))
                name = _name(self.pop()); self.pop(';')
                if name in self.declarations and self.declarations[name] != indices:
                    raise ValueError(f'Conflicting declaration for {name}')
                self.declarations[name] = indices
                if kind != 'wire':
                    self.port_directions[name] = kind
            elif kind == 'assign':
                lhs = self.expression(); self.pop('='); rhs = self.expression(); self.pop(';')
                if len(lhs) != len(rhs):
                    raise ValueError('Assignment width differs; implicit casts are unsupported')
                self.assignments.extend(zip(lhs, rhs))
            else:
                instance = _name(self.pop()); self.pop('(')
                connections = {}
                while self.peek() != ')':
                    self.pop('.'); pin = _name(self.pop()); self.pop('(')
                    if pin in connections:
                        raise ValueError(f'Duplicate cell port {instance}/{pin}')
                    connections[pin] = [] if self.peek() == ')' else self.expression()
                    self.pop(')')
                    if self.peek() != ')':
                        self.pop(',')
                self.pop(')'); self.pop(';')
                self.cells.append((instance, _name(kind), connections))
        self.pop('endmodule')
        if self.peek() is not None:
            raise ValueError('Multiple modules or trailing unsupported syntax')
        if set(ports) != set(self.port_directions) or len(ports) != len(set(ports)):
            raise ValueError('Header/declaration port identities differ')
        return top


class _Union:
    def __init__(self):
        self.parent = {}

    def find(self, value):
        self.parent.setdefault(value, value)
        current = value
        while self.parent[current] != current:
            current = self.parent[current]
        while self.parent[value] != value:
            previous = value
            value = self.parent[value]
            self.parent[previous] = current
        return current

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a == b:
            return
        if a[0] == b[0] == 'constant' and a != b:
            raise ValueError('Distinct Verilog constants are shorted')
        if b[0] == 'constant':
            a, b = b, a
        self.parent[b] = a


def _json_indices(net):
    offset, width = net.get('offset', 0), len(net['bits'])
    return [offset + (width-1-position if net.get('upto') else position) for position in range(width)]


def map_netlist_aliases(verilog_path, json_path, top):
    """Return names only after verifying one complete structural bijection."""
    parser = _Parser(Path(verilog_path).read_text())
    if parser.parse() != top:
        raise ValueError('Mapped Verilog top differs')
    value = json.loads(Path(json_path).read_text())
    if set(value['modules']) != {top}:
        raise ValueError('Expected one flattened mapped JSON module')
    module = value['modules'][top]
    if module.get('processes') or module.get('memories'):
        raise ValueError('Expected a cell-only mapped JSON module')
    if set(module['ports']) != set(parser.port_directions):
        raise ValueError('Mapped top port sets differ')
    cells = module['cells']
    if len(parser.cells) != len(cells) or len({item[0] for item in parser.cells}) != len(cells):
        raise ValueError('Mapped cell count or emitted instance uniqueness differs')
    union = _Union()
    for a,b in parser.assignments:
        union.union(a,b)
    bits, reverse = {}, {}
    incidence_count = 0

    def bind(reference, bit):
        nonlocal incidence_count
        incidence_count += 1
        reference = union.find(reference)
        if (reference[0] == 'constant' and reference[1] != bit) or (isinstance(bit, str) and reference != ('constant', bit)):
            raise ValueError('Mapped constant value differs')
        if reference in bits and bits[reference] != bit:
            raise ValueError('One emitted wire maps to conflicting JSON bits')
        # JSON constants may have many separate constant-tied wires. All are
        # already unified through explicit assignments; no bit incidence is lost.
        if isinstance(bit, int) and bit in reverse and reverse[bit] != reference:
            raise ValueError('Two unconnected emitted wires map to one JSON bit')
        bits[reference] = bit
        if isinstance(bit, int):
            reverse[bit] = reference

    public_aliases = 0
    for name, net in module['netnames'].items():
        if not net.get('hide_name'):
            if name not in parser.declarations or parser.declarations[name] != _json_indices(net):
                raise ValueError(f'Public mapped alias declaration differs: {name}')
            for index, bit in zip(parser.declarations[name], net['bits']):
                bind(('wire', name, index), bit)
            public_aliases += 1
    for name, port in module['ports'].items():
        if parser.port_directions[name] != port['direction'] or len(parser.declarations[name]) != len(port['bits']):
            raise ValueError(f'Top port shape/direction differs: {name}')
        for index, bit in zip(parser.declarations[name], port['bits']):
            bind(('wire', name, index), bit)
    direct = all(name in cells for name,_,_ in parser.cells)
    proposed = [name for name,_,_ in parser.cells] if direct else sorted(cells)
    result = {}
    for (name, kind, connections), json_name in zip(parser.cells, proposed):
        cell = cells[json_name]
        if kind != cell['type'] or set(connections) != set(cell['connections']):
            raise ValueError(f'Proposed cell type/port correspondence differs: {name}')
        for pin, refs in connections.items():
            expected = cell['connections'][pin]
            if len(refs) != len(expected):
                raise ValueError(f'Cell port width differs: {name}/{pin}')
            for ref, bit in zip(refs, expected):
                bind(ref, bit)
        result[name] = {'json_cell': json_name, 'cell_type': kind,
                        'port_bits': cell['connections'],
                        'port_directions': cell.get('port_directions', {}),
                        'verilog_connections': {pin: [list(ref) for ref in refs] for pin,refs in connections.items()}}
    expected_active = {bit for cell in cells.values() for values in cell['connections'].values() for bit in values if isinstance(bit, int)}
    expected_active.update(bit for port in module['ports'].values() for bit in port['bits'] if isinstance(bit, int))
    if not expected_active.issubset(reverse):
        raise ValueError('Some connected JSON bits lack a verified emitted reference')
    aliases = defaultdict(list)
    for name, net in module['netnames'].items():
        for index, bit in zip(_json_indices(net), net['bits']):
            aliases[str(bit)].append({'name': name, 'bit_index': index, 'hide_name': bool(net.get('hide_name', False))})
    return {'cells': result, 'bit_aliases': dict(aliases), 'verification': {
        'status': 'verified', 'cell_count': len(cells), 'top_port_count': len(module['ports']),
        'public_alias_count': public_aliases, 'verified_bit_incidences': incidence_count,
        'verified_connected_json_bits': len(expected_active), 'assignment_bit_pairs': len(parser.assignments),
        'proposal': 'direct original instance names' if direct else 'emitted order paired with sorted JSON cell names',
        'checked': 'Complete cell type/port/width/bit-incidence bijection, constants, public net aliases and top port direction/bindings; correspondence is exposed only after every check passes.',
        'scope': 'One verified structural name correspondence, not causal source attribution or a hardware equivalence proof.',
        'verilog_sha256': _sha(verilog_path), 'json_sha256': _sha(json_path)}}
