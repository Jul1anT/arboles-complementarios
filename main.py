#!/usr/bin/env python3
"""
Programa: árboles complementarios (pruning)

Descripción (español):
Dos árboles binarios de enteros (sin datos repetidos dentro de cada árbol) se
dicen complementarios si sus hojas, leídas de izquierda a derecha, forman la
mima secuencia. Se permite "podar" cualquier rama: es decir, quitar la
referencia a un hijo (izquierdo o derecho) de un nodo, lo que convierte a
ese nodo en hoja. Queremos podar ambos árboles para que las secuencias de
hojas coincidan y el número de hojas (longitud de la secuencia) sea máximo.

Enfoque:
- Para cada nodo de un árbol calculamos el intervalo [l,r] de posiciones de
  hojas (lectura izquierda->derecha) que están contenidas en el subárbol
  de ese nodo.
- Una poda que deja como hojas un conjunto de nodos equivale a elegir un
  particionado contiguo de la lista de hojas originales en bloques, donde
  cada bloque corresponde exactamente al intervalo de hojas de un nodo
  seleccionado (ese nodo será la nueva hoja que representa ese bloque).
- Por tanto, para cada etiqueta (valor) que aparece en ambos árboles, obtenemos
  su intervalo en el árbol A: [lA,rA] y en el árbol B: [lB,rB]. Si elegimos
  una secuencia de etiquetas x1..xk, ésta es realizable simultáneamente si y
  sólo si, en cada árbol, los intervalos correspondientes forman un partición
  contigua que cubre todas las hojas, es decir los bloques encajan en orden.
- Hacemos DP sobre prefijos: dp[i][j] = máximo número de bloques que podemos
  cubrir exactamente las primeras i hojas de A y las primeras j hojas de B.
  Transiciones: si existe una etiqueta x cuya 
    intervalo en A es [i+1, rA] y en B es [j+1, rB], entonces
    dp[rA][rB] = max(dp[rA][rB], dp[i][j] + 1).

Complejidad: si mA y mB son #hojas en A y B, usamos una tabla (mA+1)*(mB+1).
Las transiciones se limitan al número de nodos comunes entre árboles. En la
práctica es O(mA*mB + n) donde n es #nodos.

Formato de entrada (stdin):
Primero el árbol A, luego el árbol B. Cada árbol se especifica así:
 n
 v1 l1 r1
 v2 l2 r2
 ...
 vn ln rn

Donde n = número de nodos. Los nodos van indexados 1..n. Para cada i:
 vi = valor entero del nodo i
 li, ri = índice del hijo izquierdo/derecho (0 si nulo)
 Se asumirá que la raíz está en el índice 1 (si la entrada tiene otra convención
 adapte fácilmente).

Salida (stdout):
Imprime en la primera línea el número máximo k de hojas comunes. En la segunda
línea imprime la secuencia de k valores (separados por espacios) que serán
las hojas, de izquierda a derecha, tras la poda óptima. Si hay varias, se
imprime una cualquiera.

Ejemplo simple (puede pegarse en stdin):
 3
 1 2 3
 2 0 0
 3 0 0
 3
 1 2 3
 2 0 0
 3 0 0

Salida: 3\n1 2 3 (ambos árboles ya tienen las mismas hojas)

Autor: solución explicada para práctica de clase.
"""

import sys
from collections import defaultdict, deque


class Node:
    __slots__ = ("val", "left", "right")
    def __init__(self, val, left=0, right=0):
        self.val = val
        self.left = left
        self.right = right


def read_tree(lines_iter):
    try:
        n = int(next(lines_iter))
    except StopIteration:
        return None
    nodes = [None] * (n + 1)
    for i in range(1, n + 1):
        parts = next(lines_iter).strip().split()
        if len(parts) < 3:
            raise ValueError("Cada línea debe tener 3 campos: val left right")
        v, l, r = int(parts[0]), int(parts[1]), int(parts[2])
        nodes[i] = Node(v, l, r)
    return nodes


def compute_leaf_intervals(nodes):
    """
    nodes: list indexed from 1, Node objects with left/right indices or 0.
    Returns:
      leaf_count, dict label->(l,r), root index assumed 1
    """
    if nodes is None:
        return 0, {}
    n = len(nodes) - 1

    sys.setrecursionlimit(max(10000, n * 5 + 100))

    # find leaves order by left-to-right DFS
    leaf_pos = {}
    pos = 0

    def dfs_assign_leaves(u):
        nonlocal pos
        if u == 0:
            return None
        left = nodes[u].left
        right = nodes[u].right
        if left == 0 and right == 0:
            pos += 1
            leaf_pos[u] = pos
            return (pos, pos)
        L = None
        R = None
        if left:
            intrvl = dfs_assign_leaves(left)
            if intrvl:
                L = intrvl[0]
                R = intrvl[1]
        if right:
            intrvl = dfs_assign_leaves(right)
            if intrvl:
                if L is None:
                    L = intrvl[0]
                R = intrvl[1]
        # If node has no leaf descendant (degenerate), return None
        if L is None:
            return None
        return (L, R)

    # compute intervals for all nodes via post-order
    intervals = {}

    def dfs(u):
        nonlocal pos
        if u == 0:
            return None
        left = nodes[u].left
        right = nodes[u].right
        if left == 0 and right == 0:
            pos += 1
            intervals[nodes[u].val] = (pos, pos)
            return (pos, pos)
        L = None
        R = None
        if left:
            li = dfs(left)
            if li:
                L = li[0]
                R = li[1]
        if right:
            ri = dfs(right)
            if ri:
                if L is None:
                    L = ri[0]
                R = ri[1]
        if L is not None:
            intervals[nodes[u].val] = (L, R)
            return (L, R)
        # no leaves under this node (shouldn't happen in valid tree)
        return None

    dfs(1)
    leaf_count = pos
    return leaf_count, intervals


def solve_from_input(lines):
    lines_iter = iter([ln for ln in lines if ln.strip() != ""])
    treeA = read_tree(lines_iter)
    treeB = read_tree(lines_iter)
    if treeA is None or treeB is None:
        print("Input incomplete. Se esperaban dos árboles.")
        return

    mA, interA = compute_leaf_intervals(treeA)
    mB, interB = compute_leaf_intervals(treeB)

    # Map labels common to both trees to their intervals
    common_labels = set(interA.keys()) & set(interB.keys())
    # start_map[(lA,lB)] -> list of (rA,rB,label)
    start_map = defaultdict(list)
    for label in common_labels:
        lA, rA = interA[label]
        lB, rB = interB[label]
        start_map[(lA, lB)].append((rA, rB, label))

    # DP table
    # dp[i][j] = max blocks to cover first i leaves of A and first j leaves of B
    dp = [[-10**9] * (mB + 1) for _ in range(mA + 1)]
    parent = [[None] * (mB + 1) for _ in range(mA + 1)]
    dp[0][0] = 0

    for i in range(0, mA + 1):
        for j in range(0, mB + 1):
            if dp[i][j] < 0:
                continue
            key = (i + 1, j + 1)
            if key not in start_map:
                continue
            for rA, rB, label in start_map[key]:
                if dp[rA][rB] < dp[i][j] + 1:
                    dp[rA][rB] = dp[i][j] + 1
                    parent[rA][rB] = (i, j, label)

    best = dp[mA][mB]
    if best < 0:
        best = 0
        print(0)
        print()
        return

    # reconstruct
    seq = deque()
    i = mA
    j = mB
    while i != 0 or j != 0:
        p = parent[i][j]
        if p is None:
            # no predecessor: impossible (shouldn't happen if dp[mA][mB]>=0)
            break
        pi, pj, label = p
        seq.appendleft(label)
        i, j = pi, pj

    print(len(seq))
    if len(seq) > 0:
        print(" ".join(str(x) for x in seq))


def main():
    data = sys.stdin.read().strip().splitlines()
    if not data:
        print("Proporcione la entrada por stdin según el formato descrito en el encabezado.")
        return
    try:
        solve_from_input(data)
    except Exception as e:
        print("Error al procesar la entrada:", e, file=sys.stderr)


if __name__ == "__main__":
    main()
