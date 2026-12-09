#!/usr/bin/env perl
# LuaLaTeX でビルド:  latexmk -r latexmkrc.lua main-lualatex.tex
$lualatex  = 'lualatex -synctex=1 -halt-on-error -interaction=nonstopmode %O %S';
$bibtex    = 'bibtex %O %B';
$makeindex = 'upmendex %O -o %D %S';
$pdf_mode  = 4;
$max_repeat = 5;
