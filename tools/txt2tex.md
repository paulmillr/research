# Writing the theta manuscript in txt2tex v2

Edit `2026-12-single-exp-theta/main.txt`. Run `make paper-lint` for source diagnostics without
writing any files. Run `make paper-pdf` to regenerate `2026-12-single-exp-theta/main.tex` and the
PDF. Review the rendered pages after changing notation or layout.

## Authoring rules

1. **Mark every formula**, including single variables. Write `rank-$s$`,
   `$x in RR^s$` and `the unique zero of $g$ in ${|h| < R_1}$`. English
   words such as "in" and "theta" stay in prose. Keep sentence punctuation
   outside inline math. Use `$$...$$` for a display in its own paragraph.
2. **Choose the symbol explicitly.** `R^2` and `R^s` both use an ordinary
   variable. `RR^2` and `RR^s` use blackboard bold. Use `ZZ QQ RR CC NN TT HH FF`
   for blackboard bold and `calF calR` for calligraphic letters. Write
   `HH_s`, `calF_{2m}`, `FF_p`, `QQ^{s times s}` and `GL_s(ZZ)` inside math.
   A variable `x` stays a variable. Use `times` for a cross and ` * ` for a
   centered dot. Use `A^top` or `transpose(A)` for transpose. `A^t` is a power.
3. **Use stable citations.** Write `[@ek25]`, `[@ek25, @mv13]` or
   `[@ek25, Eq. (1.3)]`. Keys begin with a lowercase ASCII letter and
   contain lowercase letters, digits and hyphens. The bibliography determines
   numbering. Every key must be defined exactly once and cited. Delimit
   intervals and matrices as math, e.g. `$[1, 2]$` or `$[[2, 1], [1, 2]]$`.
4. **Use explicit blocks.** Keep a block marker on its own line at column
   zero. Separate paragraphs with blank lines. Wrap prose and formulas at
   spaces within a paragraph. Indentation has no layout meaning. A blank
   line inside a theorem starts another paragraph in the same theorem.
5. **Use backticks for literal code**, including file paths, flags, Lean
   names and machine identifiers, e.g. `` `x86_64` `` and `` `--all-chars` ``.
   Write `lambda`, `poly(L, B)` and `...` in formulas. Use braces for
   compound scripts such as `x_{i+1}` and `2^{-B}`. Simple `x_i`, `W_unit`
   and `2^s` are fine. Put primes before superscripts (`t'^top`, `(x^2)'`).
   Use `sqrt(...)`, `conj(...)`, `|x|`, `||v||`, `langle u, v rangle`,
   `lor`, `land`, `setminus`, `infty`, `O~(...)`, `O*(...)`, and scientific
   notation such as `2.18e-13`. Use `~P`
   for negation and `x ~ y` for similarity. Put spaces on both sides of the
   parallel relation in `P || Q`. Write `$Pr(A mid B)$` for conditional
   probability. Write ASCII throughout. No raw TeX.
6. **Keep one table row per line.** Use a pipe between cells and three or
   more hyphens per cell for a rule. Padding and optional outer pipes are
   ignored. Pipes inside math or code are protected. Write `\|` for a
   literal pipe in prose. The separator row determines the number of cells
   in every row, including the header. In a three-column table, `| data |`
   leaves both edge cells empty. Use both outer pipes to make a one-sided
   empty cell explicit, as in `| data | |` for a two-column table.

## File structure

The first five lines are `[txt2tex v2]`, title, author, email and date.
Use the capitalization you want to print. The body can look like this.

```text
[Abstract]

We evaluate Riemann theta functions in rank $s$.

[/Abstract]

[Section: A bound on $calF_s$]

[Theorem 1.1: Quadratic form]

Let $Y in RR^{s times s}$. For $v in ZZ^s$ define

$$
Q_Y(v) := v^top Y v.
$$

[Proof] See [@mv13].

[/Theorem]

[Table 1: Costs]
Method | Quantity | Time
--- | --- | ---
`sum_all` | $||v||$ | 12 ms
[/Table]

[References]

[@mv13] D. Micciancio and P. Voulgaris, "A deterministic single exponential time
algorithm for most lattice problems based on Voronoi cell computations,"
SIAM J. Comput. 42(3), 1364-1391, 2013.

[/References]
```

- Use `[Summary: ...]` for the unnumbered summary, `[Section: ...]` for
  numbered sections and `[Subsection: B.1 ...]` for manually labeled
  subsections. `[Appendix]` switches section numbering to letters.
- Pair `[Theorem 1.1: ...]`, `[Obstruction 1.2: ...]` and `[Algorithm A.1: ...]`
  with `[/Theorem]`, `[/Obstruction]` and `[/Algorithm]`. Blocks cannot nest.
  Use `[Item] `, `[Subitem] `, `[Indent] ` and `[Proof] ` as paragraph
  prefixes. Wrap bold labels in `**...**`.
- To split a wide display, put `;;` between complete parts, e.g.
  `$$f(x) = a + b ;; + c + d.$$`. A regular line wrap has no effect.
- A table may have `[Group: ...]` rows and a final `[Note]` followed by
  wrapped text. `[Table]` omits the caption. Number captioned tables in order.
- `[Figure 1: ...]` and `[Figure 2: ...]` select the paper's existing TikZ
  drawings. Between the caption and `[/Figure]` only `// ` sketch comments
  are allowed. The drawing data lives in `2026-12-single-exp-theta/scripts/build_theta_tex.py`.

## Validation

Diagnostics use one-based `file:line:column` positions. The linter checks
markup, block boundaries, table widths, citations, grouping, script syntax
and common notation mistakes. Authors still need to review mathematical
meaning, missed delimiters around ordinary words or variables, and typography.

Run the converter tests from the repository root with
`PYTHONPATH="$PWD/python" python3 -B -m unittest discover -s tests -p test_paper_txt2tex.py`.
The tests compare generated TeX with the checked-in file. Rebuild before
running them after editing the paper. `make paper-audit` checks the standalone
bundle and `make paper-witness` includes manuscript and PDF parity checks.
