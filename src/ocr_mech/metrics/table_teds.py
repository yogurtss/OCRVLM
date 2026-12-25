"""Exact PubTabNet / OmniDocBench TEDS and TEDS-S (Structure-only) table metrics.

Supports HTML ``<table>`` outputs, PaddleOCR-VL OTSL markup
(``<fcel>``, ``<ecel>``, ``<lcel>``, ``<ucel>``, ``<xcel>``, ``<nl>``),
and Markdown pipe tables via deterministic conversion to standard HTML DOM trees,
followed by exact Zhang-Shasha tree edit distance.
"""

from __future__ import annotations

from html.parser import HTMLParser
import re


class TableNode:
    """Ordered DOM tree node for table structure and cell text."""

    __slots__ = ("tag", "colspan", "rowspan", "text", "children")

    def __init__(self, tag: str, colspan: int = 1, rowspan: int = 1, text: str = ""):
        self.tag = tag
        self.colspan = colspan
        self.rowspan = rowspan
        self.text = text
        self.children: list[TableNode] = []


def otsl_to_html(text: str) -> str:
    """Convert OTSL or Markdown pipe tables to HTML ``<table>``; pass existing HTML through."""
    if "<table" in text.lower() and "<tr" in text.lower():
        return text

    if not any(tok in text for tok in ("<fcel>", "<ecel>", "<nl>")):
        lines = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("|") and ln.strip().endswith("|")]
        rows_html: list[str] = []
        for ln in lines:
            if re.match(r"^\|[\s\-:|]+\|$", ln):
                continue
            cells = [p.strip() for p in ln.strip("|").split("|")]
            rows_html.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
        return "<table>" + "".join(rows_html) + "</table>" if rows_html else ""

    grid: list[list[tuple[str, str]]] = []
    for raw_row in text.split("<nl>"):
        tokens = re.split(r"(<fcel>|<ecel>|<lcel>|<ucel>|<xcel>)", raw_row)
        row: list[tuple[str, str]] = []
        i = 1
        while i < len(tokens):
            tag = tokens[i]
            val = tokens[i + 1].strip() if i + 1 < len(tokens) else ""
            row.append((tag, val))
            i += 2
        if row:
            grid.append(row)

    if not grid:
        return ""

    nrows = len(grid)
    ncols = max(len(r) for r in grid)
    for row in grid:
        while len(row) < ncols:
            row.append(("<ecel>", ""))

    used = [[False] * ncols for _ in range(nrows)]
    html = ["<table>"]
    for r in range(nrows):
        html.append("<tr>")
        for c in range(ncols):
            if used[r][c]:
                continue
            tag, val = grid[r][c]
            if tag in ("<lcel>", "<ucel>", "<xcel>"):
                continue
            colspan = 1
            while c + colspan < ncols and grid[r][c + colspan][0] == "<lcel>":
                colspan += 1
            rowspan = 1
            while r + rowspan < nrows and grid[r + rowspan][c][0] == "<ucel>":
                rowspan += 1
            for dr in range(rowspan):
                for dc in range(colspan):
                    used[r + dr][c + dc] = True
            attrs = ""
            if colspan > 1:
                attrs += f' colspan="{colspan}"'
            if rowspan > 1:
                attrs += f' rowspan="{rowspan}"'
            html.append(f"<td{attrs}>{val}</td>")
        html.append("</tr>")
    html.append("</table>")
    return "".join(html)


class _TableHTMLParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.root = TableNode("table")
        self._cur_tr: TableNode | None = None
        self._cur_td: TableNode | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]):
        t = tag.lower()
        ad = dict(attrs)
        if t == "tr":
            self._cur_tr = TableNode("tr")
            self.root.children.append(self._cur_tr)
        elif t in ("td", "th"):
            if self._cur_tr is None:
                self._cur_tr = TableNode("tr")
                self.root.children.append(self._cur_tr)
            try:
                cs = max(1, int(str(ad.get("colspan") or 1).strip()))
            except ValueError:
                cs = 1
            try:
                rs = max(1, int(str(ad.get("rowspan") or 1).strip()))
            except ValueError:
                rs = 1
            self._cur_td = TableNode("td", colspan=cs, rowspan=rs, text="")
            self._cur_tr.children.append(self._cur_td)

    def handle_endtag(self, tag: str):
        t = tag.lower()
        if t in ("td", "th"):
            self._cur_td = None
        elif t == "tr":
            self._cur_tr = None

    def handle_data(self, data: str):
        if self._cur_td is not None:
            self._cur_td.text += data


def parse_table_tree(text: str) -> TableNode:
    """Parse HTML / OTSL / Markdown table string into a normalized ``TableNode`` tree."""
    parser = _TableHTMLParser()
    parser.feed(otsl_to_html(text))
    for tr in parser.root.children:
        for td in tr.children:
            td.text = re.sub(r"\s+", " ", td.text).strip()
    return parser.root


def _norm_levenshtein(a: str, b: str) -> float:
    if a == b:
        return 0.0
    m = max(len(a), len(b))
    if m == 0:
        return 0.0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for ca in a:
        cur = [prev[0] + 1]
        for j, cb in enumerate(b, 1):
            cur.append(min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + (0 if ca == cb else 1)))
        prev = cur
    return prev[-1] / m


def _rename_cost(n1: TableNode, n2: TableNode, structure_only: bool) -> float:
    if n1.tag != n2.tag:
        return 1.0
    if n1.tag == "td":
        if n1.colspan != n2.colspan or n1.rowspan != n2.rowspan:
            return 1.0
        if structure_only:
            return 0.0
        return _norm_levenshtein(n1.text, n2.text)
    return 0.0


def _count_nodes(node: TableNode) -> int:
    return 1 + sum(_count_nodes(c) for c in node.children)


def _zhang_shasha_ted(t1: TableNode, t2: TableNode, structure_only: bool) -> float:
    def postorder(root: TableNode):
        nodes: list[TableNode] = []
        lmd: list[int] = []

        def dfs(n: TableNode):
            first = len(nodes)
            for c in n.children:
                dfs(c)
            idx = len(nodes)
            nodes.append(n)
            lmd.append(first if n.children else idx)

        dfs(root)
        seen: dict[int, int] = {}
        for i, l in enumerate(lmd):
            seen[l] = i
        return nodes, lmd, sorted(seen.values())

    n1, l1, kr1 = postorder(t1)
    n2, l2, kr2 = postorder(t2)
    n_len, m_len = len(n1), len(n2)
    td = [[0.0] * m_len for _ in range(n_len)]

    for i in kr1:
        for j in kr2:
            li, lj = l1[i], l2[j]
            rows = i - li + 2
            cols = j - lj + 2
            fd = [[0.0] * cols for _ in range(rows)]
            for r in range(1, rows):
                fd[r][0] = fd[r - 1][0] + 1.0
            for c in range(1, cols):
                fd[0][c] = fd[0][c - 1] + 1.0
            for r in range(1, rows):
                ni = li + r - 1
                for c in range(1, cols):
                    nj = lj + c - 1
                    if l1[ni] == li and l2[nj] == lj:
                        cost = _rename_cost(n1[ni], n2[nj], structure_only)
                        val = min(fd[r - 1][c] + 1.0, fd[r][c - 1] + 1.0, fd[r - 1][c - 1] + cost)
                        fd[r][c] = val
                        td[ni][nj] = val
                    else:
                        r0 = l1[ni] - li
                        c0 = l2[nj] - lj
                        fd[r][c] = min(
                            fd[r - 1][c] + 1.0,
                            fd[r][c - 1] + 1.0,
                            fd[r0][c0] + td[ni][nj],
                        )
    return td[n_len - 1][m_len - 1]


def compute_teds(gt: str, pred: str) -> tuple[float, float]:
    """Compute exact ``(TEDS, TEDS_S)`` in ``[0.0, 1.0]`` for a ground-truth and predicted table."""
    t_gt = parse_table_tree(gt)
    t_pr = parse_table_tree(pred)
    denom = max(_count_nodes(t_gt), _count_nodes(t_pr))
    if denom <= 1:
        if _count_nodes(t_gt) == _count_nodes(t_pr) == 1:
            return 1.0, 1.0
        return 0.0, 0.0
    d_full = _zhang_shasha_ted(t_gt, t_pr, structure_only=False)
    d_struct = _zhang_shasha_ted(t_gt, t_pr, structure_only=True)
    return max(0.0, 1.0 - d_full / denom), max(0.0, 1.0 - d_struct / denom)
