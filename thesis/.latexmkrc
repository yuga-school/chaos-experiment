#!/usr/bin/env perl
# upLaTeX + dvipdfmx でビルド:  latexmk main.tex
# LuaLaTeX を使う場合は  latexmk -lualatex main.tex
$latex     = 'uplatex -synctex=1 -halt-on-error -interaction=nonstopmode %O %S';
$bibtex    = 'upbibtex %O %B';
$dvipdf    = 'dvipdfmx %O -o %D %S';
$makeindex = 'upmendex %O -o %D %S';
$pdf_mode  = 3;
$max_repeat = 5;
